"""Vérification visuelle et géométrique des données synthétiques avant l'entraînement YOLO26-Pose.

Ce script sert à vérifier visuellement le dataset généré par `generate_dataset.py` : il lit un échantillon
d'images et de fichiers d'étiquettes `.txt`, vérifie que toutes les coordonnées normalisées
restent bien dans `[0, 1]`, génère des aperçus annotés dans `preview/` (boîtes 2D, arêtes 3D
et 9 points clés numérotés) et recalcule la pose 3D de chaque pièce par SQPnP pour vérifier
que la reprojection soit correcte.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX, color_intrinsic_matrix
from configs.paths import DEFAULT_DATASET_DIR
from configs.pieces import (KEYPOINT_COUNT, PIECE_BOX_EDGES, PIECES_BY_ID, YOLO_KEYPOINT_VALUES)
from perception.pose_estimator import solve_initial_pose_sqpnp

# Couleurs BGR utilisées pour tracer chaque classe et le centre des pièces dans `preview/`.
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 220, 50),
    1: (40, 180, 255),
    2: (100, 255, 80),
    3: (180, 90, 255),
}
CENTROID_COLOR_BGR = (40, 40, 255)
# En données synthétiques (projection exacte Replicator), SQPnP doit avoir une erreur très proche de 0px.
MAX_ACCEPTABLE_REPROJ_PX = 1.0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", choices=("train", "val"), default="train", help="Sous-ensemble à inspecter.")
    parser.add_argument("--max-images", type=int, default=20, help="Nombre d'images à vérifier.")
    return parser.parse_args()


def _evaluate_sqpnp_reprojection_error(cls_id: int, kpts_norm: np.ndarray) -> float | None:
    """Calcule l'erreur moyenne de reprojection (en pixels) entre les points 2D et la pose 3D SQPnP."""
    kpts_px = np.column_stack((kpts_norm[:, 0] * CAMERA_WIDTH_PX, kpts_norm[:, 1] * CAMERA_HEIGHT_PX))
    kpts_conf = np.where(kpts_norm[:, 2] > 0.0, 1.0, 0.0)

    cam_matrix = color_intrinsic_matrix()
    # Contrairement à la vraie RealSense, le rendu Isaac Sim (Replicator) a son centre optique au milieu de l'image.
    cam_matrix[0, 2] = 0.5 * CAMERA_WIDTH_PX
    cam_matrix[1, 2] = 0.5 * CAMERA_HEIGHT_PX

    result = solve_initial_pose_sqpnp(kpts_px, kpts_conf, PIECES_BY_ID[cls_id], cam_matrix)
    return None if result is None else result[1]


def draw_and_check_sample(
    image_path: Path,
    label_path: Path,
    output_path: Path,
) -> tuple[int, list[float], list[str]]:
    """Vérifie le fichier `.txt` d'une image et trace les annotations sur les images dans `output_path`.

    Returns:
        Tuple `(drawn_count, reproj_errors_px, issues)` : nombre d'objets tracés, erreurs de
        reprojection en pixels et liste d'anomalies détectées.
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    img_h, img_w = img.shape[:2]

    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected_tokens = 5 + KEYPOINT_COUNT * YOLO_KEYPOINT_VALUES
    reproj_errors_px: list[float] = []
    issues: list[str] = []
    if (img_w, img_h) != (CAMERA_WIDTH_PX, CAMERA_HEIGHT_PX):
        issues.append(f"Résolution image {img_w}x{img_h} différente de {CAMERA_WIDTH_PX}x{CAMERA_HEIGHT_PX}.")
    drawn_count = 0

    for line_idx, line in enumerate(lines):
        tokens = line.split()
        line_label = f"Objet {line_idx + 1}"
        if len(tokens) != expected_tokens:
            issues.append(f"{line_label} : {len(tokens)} valeurs au lieu de {expected_tokens}.")
            continue

        cls_id = int(tokens[0])
        cx_n, cy_n, w_n, h_n = (float(tokens[1]), float(tokens[2]), float(tokens[3]), float(tokens[4]))
        kpts = np.asarray([float(x) for x in tokens[5:]], dtype=np.float64).reshape(KEYPOINT_COUNT, YOLO_KEYPOINT_VALUES)

        if cls_id not in PIECES_BY_ID:
            issues.append(f"{line_label} : classe inconnue ({cls_id}).")
            continue
        if not (0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0 and 0.0 < w_n <= 1.0 and 0.0 < h_n <= 1.0):
            issues.append(f"{line_label} : boîte 2D hors de [0, 1].")
            continue

        visible = kpts[:, 2] > 0.0
        if np.any((kpts[visible, :2] < 0.0) | (kpts[visible, :2] > 1.0)):
            issues.append(f"{line_label} : points clés hors de [0, 1].")
            continue

        color = CLASS_COLORS_BGR[cls_id]
        pt1 = (int(round((cx_n - 0.5 * w_n) * img_w)), int(round((cy_n - 0.5 * h_n) * img_h)))
        pt2 = (int(round((cx_n + 0.5 * w_n) * img_w)), int(round((cy_n + 0.5 * h_n) * img_h)))
        cv2.rectangle(img, pt1, pt2, color, 1, cv2.LINE_AA)

        for idx_a, idx_b in PIECE_BOX_EDGES:
            if visible[idx_a] and visible[idx_b]:
                pt_a = (int(round(kpts[idx_a, 0] * img_w)), int(round(kpts[idx_a, 1] * img_h)))
                pt_b = (int(round(kpts[idx_b, 0] * img_w)), int(round(kpts[idx_b, 1] * img_h)))
                cv2.line(img, pt_a, pt_b, color, 2, cv2.LINE_AA)

        # Centre en rouge plus gros, sommets dans la couleur de la classe, texte blanc ombré pour rester lisible.
        for k_idx in np.flatnonzero(visible):
            px, py = int(round(kpts[k_idx, 0] * img_w)), int(round(kpts[k_idx, 1] * img_h))
            r = 4 if k_idx == 0 else 3
            cv2.circle(img, (px, py), r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), r, CENTROID_COLOR_BGR if k_idx == 0 else color, -1, cv2.LINE_AA)
            cv2.putText(img, str(k_idx), (px + 5, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, str(k_idx), (px + 5, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

        drawn_count += 1
        err_px = _evaluate_sqpnp_reprojection_error(cls_id, kpts)
        if err_px is not None:
            reproj_errors_px.append(err_px)
            if err_px > MAX_ACCEPTABLE_REPROJ_PX:
                issues.append(f"{line_label} : erreur de reprojection élevée ({err_px:.1f} px).")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), img)
    return drawn_count, reproj_errors_px, issues


def main() -> None:
    """Parcourt l'échantillon demandé, contrôle les étiquettes et génère les aperçus annotés."""
    args = parse_arguments()
    images_dir = args.dataset_dir / "images" / args.split
    labels_dir = args.dataset_dir / "labels" / args.split
    preview_dir = args.dataset_dir / "preview"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(f"Dossiers introuvables : {images_dir} ou {labels_dir}.")

    image_paths = sorted(images_dir.glob("*.png"))[: max(1, args.max_images)]
    if not image_paths:
        raise RuntimeError(f"Aucune image dans {images_dir}.")

    total_objects = 0
    all_reproj_errors: list[float] = []

    for img_path in image_paths:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            print(f"{img_path.name} : étiquette manquante ({lbl_path.name}).")
            continue
        obj_count, errs, issues = draw_and_check_sample(
            img_path, lbl_path, preview_dir / f"{args.split}_{img_path.name}"
        )
        for issue in issues:
            print(f"{img_path.name} : {issue}")
        total_objects += obj_count
        all_reproj_errors.extend(errs)

    print(f"{len(image_paths)} images vérifiées ({total_objects} objets). Aperçus dans : {preview_dir}")
    if all_reproj_errors:
        print(f"Erreur PnP moyenne : {np.mean(all_reproj_errors):.4f} px (max : {np.max(all_reproj_errors):.4f} px).")


if __name__ == "__main__":
    main()
