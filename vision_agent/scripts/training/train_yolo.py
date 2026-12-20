"""Entraînement du modèle YOLO26-Pose sur les images synthétiques d'Isaac Sim.

Ce script lance l'apprentissage du détecteur de points clés (YOLO) utilisé ensuite par
l'estimation de pose (PnP) puis ICP.

Par rapport à Ultralytics standard, il ajoute deux adaptations propres au projet :
la gestion de la symétrie du Pin (on compare la prédiction à la plus proche des
4 rotations équivalentes de 90° pour ne pas pénaliser une orientation visuellement identique)
et une simulation du capteur RealSense D435i appliquée à chaque image pendant l'entraînement
sans toucher aux images stockées sur le disque.
"""

import argparse
from copy import copy
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.build import InfiniteDataLoader, seed_worker
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.pose import PoseTrainer, PoseValidator
from ultralytics.nn.modules import Pose26
from ultralytics.utils import ops
from ultralytics.utils.loss import E2ELoss, PoseLoss26
from ultralytics.utils.metrics import kpt_iou
from ultralytics.utils.tal import PoseTaskAlignedAssigner
from ultralytics.utils.torch_utils import unwrap_model

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import YOLO_IMAGE_SIZE_PX
from configs.paths import DEFAULT_DATASET_YAML_PATH, RUNS_DIR
from configs.pieces import REGISTERED_PIECES

# Nombre maximal d'époques finales sans augmentation mosaic pour affiner la précision.
DEFAULT_CLOSE_MOSAIC_EPOCHS = 25

# Les images synthétiques d'Isaac Sim sont trop propres par rapport à une vraie RealSense D435i.
# On ajoute donc du flou, des variations de contraste/luminosité et du grain à chaque image pendant
# l'entraînement, sans les modifier sur le disque.
SENSOR_NOISE_PROB = 0.60                  # Probabilité d'ajouter du bruit CMOS YCrCb sur une image.
SENSOR_LUM_SIGMA_RANGE = (1.5, 5.0)       # Écart type du bruit de luminance (0-255).
SENSOR_CHROMA_SIGMA_RANGE = (2.0, 7.5)    # Écart type du bruit de chrominance Cr/Cb (0-255).
SENSOR_CHROMA_BLOCK_PX = 3                # Taille des blocs de bruit coloré en pixels.
SENSOR_BLUR_PROB = 0.30                   # Probabilité d'appliquer un flou optique ou de mouvement.
SENSOR_GAUSSIAN_BLUR_SHARE = 0.70         # Part de flou gaussien parmi les images floutées (sinon flou de mouvement).
SENSOR_GAUSSIAN_SIGMA_RANGE = (0.5, 1.3)  # Écart type du flou gaussien en pixels.
SENSOR_MOTION_BLUR_KERNELS = (3, 5)       # Longueurs possibles (en pixels) du noyau de flou de mouvement.
SENSOR_CONTRAST_GAMMA_PROB = 0.40         # Probabilité de modifier le contraste et le gamma.
SENSOR_CONTRAST_RANGE = (0.60, 1.15)      # Facteur multiplicatif appliqué au contraste.
SENSOR_GAMMA_RANGE = (0.85, 1.35)         # Exposant gamma appliqué à la luminosité normalisée.

# Permutations équivalentes des 9 points clés pour les pièces à symétrie (Pin : 4 rotations de 90 degrés).
KEYPOINT_PERMS_BY_CLASS: dict[int, tuple[tuple[int, ...], ...]] = {
    piece.class_id: piece.keypoint_permutations
    for piece in REGISTERED_PIECES
    if piece.keypoint_permutations
}


def align_symmetric_gt_keypoints(
    pred_xy: torch.Tensor,
    gt_kpt: torch.Tensor,
    gt_cls: torch.Tensor,
    area: torch.Tensor,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """Choisit pour chaque pièce symétrique la permutation de points clés la plus proche de la prédiction.

    Une pièce comme le Pin a une tête carrée identique tous les 90° autour de son axe.
    Plutôt que de forcer le réseau à deviner une orientation arbitraire parmi 4 vues
    indiscernables, on sélectionne la permutation de référence qui maximise la proximité
    (score OKS) avec les points prédits.
    """
    aligned = gt_kpt.clone()
    gt_cls_long = gt_cls.long()
    for cls_id, perms in KEYPOINT_PERMS_BY_CLASS.items():
        cls_mask = gt_cls_long == cls_id
        if not cls_mask.any():
            continue
        perm_idx = torch.as_tensor(perms, device=gt_kpt.device, dtype=torch.long)
        cand_gt = gt_kpt[cls_mask][:, perm_idx]
        cand_vis = cand_gt[..., 2] > 0
        sq_err = (pred_xy[cls_mask, None].float() - cand_gt[..., :2].float()).pow(2).sum(dim=-1)
        denom = (2.0 * sigmas.float()).pow(2) * (area[cls_mask, None].float() + 1e-9) * 2.0
        best = ((-sq_err / denom).exp() * cand_vis).sum(dim=-1).argmax(dim=1)
        aligned[cls_mask] = cand_gt[torch.arange(cand_gt.shape[0], device=gt_kpt.device), best]
    return aligned


class RealSenseSensorAugment:
    """Simule les défauts d'image de la RealSense D435i sur `labels['img']` pendant l'entraînement."""

    def __init__(self) -> None:
        self._rng: np.random.Generator | None = None

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        """Applique flou, dérive de contraste/gamma et grain capteur sur l'image BGR."""
        if self._rng is None:
            self._rng = np.random.default_rng()
        rng = self._rng
        out = labels["img"]

        # Léger flou optique (gaussien) ou léger flou de mouvement directionnel avant d'ajouter le bruit.
        if rng.uniform(0.0, 1.0) < SENSOR_BLUR_PROB:
            if rng.uniform(0.0, 1.0) < SENSOR_GAUSSIAN_BLUR_SHARE:
                sigma = rng.uniform(*SENSOR_GAUSSIAN_SIGMA_RANGE)
                out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma, sigmaY=sigma)
            else:
                k = SENSOR_MOTION_BLUR_KERNELS[int(rng.integers(0, len(SENSOR_MOTION_BLUR_KERNELS)))]
                angle = rng.uniform(0.0, 180.0)
                kernel = np.zeros((k, k), dtype=np.float32)
                kernel[k // 2, :] = 1.0
                rot_mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle, 1.0)
                kernel = cv2.warpAffine(kernel, rot_mat, (k, k))
                kernel /= float(kernel.sum())
                out = cv2.filter2D(out, -1, kernel)

        # Variation de contraste et de luminosité (gamma) pour simuler un éclairage intérieur plus doux ou plus sombre.
        if rng.uniform(0.0, 1.0) < SENSOR_CONTRAST_GAMMA_PROB:
            contrast = rng.uniform(*SENSOR_CONTRAST_RANGE)
            gamma = rng.uniform(*SENSOR_GAMMA_RANGE)
            img_f = np.power(np.clip(out.astype(np.float32) / 255.0, 0.0, 1.0), gamma)
            mean_val = float(img_f.mean())
            img_f = mean_val + contrast * (img_f - mean_val)
            out = np.clip(img_f * 255.0, 0.0, 255.0).astype(np.uint8)

        # Bruit du capteur en espace YCrCb : grain fin sur la luminosité (Y) et bruit coloré par blocs (Cr, Cb).
        if rng.uniform(0.0, 1.0) < SENSOR_NOISE_PROB:
            lum_sigma = rng.uniform(*SENSOR_LUM_SIGMA_RANGE)
            chroma_sigma = rng.uniform(*SENSOR_CHROMA_SIGMA_RANGE)
            ycrcb = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb).astype(np.float32)
            h, w, _ = ycrcb.shape
            ycrcb[:, :, 0] += rng.normal(0.0, lum_sigma, (h, w)).astype(np.float32)
            ch_h = max(1, h // SENSOR_CHROMA_BLOCK_PX)
            ch_w = max(1, w // SENSOR_CHROMA_BLOCK_PX)
            chroma_noise = rng.normal(0.0, chroma_sigma, (ch_h, ch_w, 2)).astype(np.float32)
            ycrcb[:, :, 1:] += cv2.resize(chroma_noise, (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.cvtColor(np.clip(ycrcb, 0.0, 255.0).astype(np.uint8), cv2.COLOR_YCrCb2BGR)

        labels["img"] = out
        return labels


def _worker_init_fn(worker_id: int) -> None:
    """Initialise chaque processus de chargement (graine aléatoire + désactivation des threads OpenCV)."""
    cv2.setNumThreads(0)
    seed_worker(worker_id)


class SensorPoseDataset(YOLODataset):
    """Dataset YOLO-Pose qui ajoute la simulation capteur RealSense pendant l'entraînement."""

    def build_transforms(self, hyp: Any = None):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.transforms.insert(-1, RealSenseSensorAugment())
        return transforms


# Choix des prédictions associées à chaque pièce (on évalue la meilleure des 4 rotations du Pin).
class SymmetryPoseAssigner(PoseTaskAlignedAssigner):
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, anc_strides, **extra):
        self._gt_labels = gt_labels.squeeze(-1).long()
        return super().forward(pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt, anc_strides, **extra)

    def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, pd_kpts, gt_kpts):
        b, g, a = indices
        iou = super(PoseTaskAlignedAssigner, self).pair_overlaps(indices, gt_bboxes, pd_bboxes)
        area = (gt_bboxes[b, g, 2:] - gt_bboxes[b, g, :2]).prod(-1, keepdim=True) * 0.53
        pair_gt = align_symmetric_gt_keypoints(pd_kpts[b, a], gt_kpts[b, g], self._gt_labels[b, g], area, self.sigmas)
        vis = pair_gt[..., 2] > 0
        d = (pd_kpts[b, a].float() - pair_gt[..., :2]).pow(2).sum(-1)
        oks = ((-d / ((2 * self.sigmas).pow(2) * (area + self.eps) * 2)).exp() * vis).sum(-1) / vis.sum(-1).clamp(min=1)
        return torch.where(vis.any(-1), oks.to(iou.dtype), iou)


# Calcul de l'erreur sur les points clés (on compare à la plus proche des 4 rotations du Pin).
class SymmetryPoseLoss26(PoseLoss26):
    def __init__(self, model: torch.nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        super().__init__(model, tal_topk, tal_topk2)
        args = {k: getattr(self.assigner, k) for k in ("topk", "topk2", "num_classes", "alpha", "beta", "stride")}
        self.assigner = SymmetryPoseAssigner(self.keypoint_loss.sigmas, **args)

    def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, stride_tensor, target_bboxes, pred_kpts):
        kpts_loss, kpts_obj_loss, rle_loss = 0, 0, 0
        if masks.any():
            target_bboxes /= stride_tensor
            batch_idx = masks.nonzero(as_tuple=True)[0]
            gt_idx = target_gt_idx[masks]
            gt_kpt = keypoints[batch_idx, gt_idx].clone()
            gt_kpt[..., :2] /= stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None]
            area = ops.xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)
            pred_kpt = pred_kpts[masks]
            gt_kpt = align_symmetric_gt_keypoints(
                pred_kpt[..., :2].detach(), gt_kpt, self.assigner._gt_labels[batch_idx, gt_idx], area, self.keypoint_loss.sigmas
            )
            kpt_mask = gt_kpt[..., 2] != 0
            kpts_loss = self.keypoint_loss(pred_kpt, gt_kpt, kpt_mask, area)
            if self.rle_loss is not None and pred_kpt.shape[-1] in (4, 5):
                rle_loss = self.calculate_rle_loss(pred_kpt, gt_kpt, kpt_mask).clamp(min=0)
            if pred_kpt.shape[-1] in (3, 5):
                kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], kpt_mask.float())
        return kpts_loss, kpts_obj_loss, rle_loss


# Calcul du score mAP en validation (on garde le meilleur score parmi les 4 rotations du Pin).
class SymmetryPoseValidator(PoseValidator):
    def _process_batch(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, np.ndarray]:
        tp = super(PoseValidator, self)._process_batch(preds, batch)
        gt_cls = batch["cls"]
        if gt_cls.shape[0] == 0 or preds["cls"].shape[0] == 0:
            tp["tp_p"] = np.zeros((preds["cls"].shape[0], self.niou), dtype=bool)
            return tp
        area = ops.xyxy2xywh(batch["bboxes"])[:, 2:].prod(1) * 0.53
        iou = kpt_iou(batch["keypoints"], preds["keypoints"], sigma=self.sigma, area=area)
        for cls_id, perms in KEYPOINT_PERMS_BY_CLASS.items():
            cls_mask = gt_cls.long() == cls_id
            if cls_mask.any():
                for perm in perms[1:]:
                    perm_iou = kpt_iou(batch["keypoints"][cls_mask][:, list(perm)], preds["keypoints"], sigma=self.sigma, area=area[cls_mask])
                    iou[cls_mask] = torch.maximum(iou[cls_mask], perm_iou)
        tp["tp_p"] = self.match_predictions(preds["cls"], gt_cls, iou).cpu().numpy()
        return tp


def _attach_criterion(model: torch.nn.Module) -> None:
    head = model.model[-1]
    if isinstance(head, Pose26):
        model.criterion = E2ELoss(model, SymmetryPoseLoss26) if getattr(head, "one2one_cv2", None) is not None else SymmetryPoseLoss26(model)
    else:
        raise RuntimeError(f"Tête YOLO inattendue ({type(head).__name__}) : perte symétrique du Pin non attachée.")


class SymmetryPoseTrainer(PoseTrainer):
    """
    Trainer Ultralytics intégrant la perte symétrique du Pin et la simulation capteur RealSense.
    Les différentes class sont basés sur les class d'Ultralytics.
    """

    def _setup_train(self) -> None:
        super()._setup_train()
        _attach_criterion(unwrap_model(self.model))
        if getattr(self, "ema", None) is not None:
            _attach_criterion(self.ema.ema)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return SensorPoseDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=mode == "val",
            cache=None,
            single_cls=False,
            stride=int(gs),
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=None,
            data=self.data,
            fraction=1.0,
        )

    def get_dataloader(self, dataset_path: str, batch_size: int = 16, rank: int = 0, mode: str = "train"):
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        shuffle = mode == "train"
        nw = self.args.workers if mode == "train" else 0
        return InfiniteDataLoader(
            dataset=dataset,
            batch_size=min(batch_size, len(dataset)),
            shuffle=shuffle,
            num_workers=nw,
            prefetch_factor=1 if nw > 0 else None,
            multiprocessing_context="spawn" if nw > 0 else None,
            pin_memory=False,
            collate_fn=getattr(dataset, "collate_fn", None),
            worker_init_fn=_worker_init_fn if nw > 0 else None,
            drop_last=False,
        )

    def get_validator(self):
        return SymmetryPoseValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_YAML_PATH)
    parser.add_argument("--model", type=str, default="yolo26s-pose.pt", choices=("yolo26s-pose.pt", "yolo26m-pose.pt"))
    parser.add_argument("--epochs", type=int, default=120, help="Nombre d'époques.")
    parser.add_argument("--batch", type=int, default=16, help="Nombre d'images par lot.")
    parser.add_argument("--workers", type=int, default=3, help="Nombre de coeurs CPU utilisés pour le chargement des images.")
    parser.add_argument("--name", type=str, default="run", help="Nom du dossier de sortie dans data/training/runs/.")
    parser.add_argument("--resume", type=Path, default=None, help="Chemin vers `last.pt` pour reprendre un entraînement.")
    parser.add_argument("--device", type=str, default="0", help="GPU ('0') ou 'cpu'.")
    return parser.parse_args()


def main() -> None:
    """Lance l'entraînement YOLO26-Pose (ou reprend depuis un checkpoint) et affiche le chemin vers `best.pt`.

    Les retournements miroir horizontaux et verticaux (`fliplr`, `flipud`) restent désactivés
    car ils inverseraient l'orientation 3D gauche/droite des pièces et l'ordre des sommets.
    """
    args = parse_arguments()
    cv2.setNumThreads(0)

    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Checkpoint introuvable : {args.resume}")
        model = YOLO(str(args.resume))
        model.train(trainer=SymmetryPoseTrainer, resume=True)
    else:
        if not args.data.is_file():
            raise FileNotFoundError(f"Fichier dataset.yaml introuvable : {args.data}")
        close_mosaic = min(DEFAULT_CLOSE_MOSAIC_EPOCHS, max(10, args.epochs // 8))
        model = YOLO(args.model)
        model.train(
            trainer=SymmetryPoseTrainer,
            data=str(args.data),
            epochs=args.epochs,
            imgsz=YOLO_IMAGE_SIZE_PX[1],
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(RUNS_DIR),
            name=args.name,
            fliplr=0.0,
            flipud=0.0,
            close_mosaic=close_mosaic,
            cos_lr=True,
        )

    print(f"Entraînement terminé : {Path(model.trainer.best)}")


if __name__ == "__main__":
    main()
