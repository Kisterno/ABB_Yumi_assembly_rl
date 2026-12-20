"""Détection 2D des pièces et de leurs 9 points clés avec YOLO26-Pose.

A partir d'une image RGB de la caméra, YOLO repère chaque pièce visible et renvoie sa classe,
son rectangle 2D et ses 9 points clés (centre + 8 sommets de sa boîte 3D) qui serviront 
ensuite à reconstruire sa pose 3D.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from configs.camera import CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX, YOLO_IMAGE_SIZE_PX

# Réglages par défaut de YOLO : score minimal pour garder une pièce et seuil de chevauchement pour éliminer les doublons.
DEFAULT_DETECTION_CONFIDENCE = 0.50
DEFAULT_IOU_THRESHOLD = 0.45


@dataclass(frozen=True)
class DetectedPiece2D:
    """Pièce détectée dans l'image couleur : classe, rectangle 2D, 9 points clés et score YOLO."""

    class_id: int
    box_xyxy_px: np.ndarray
    keypoints_uv_px: np.ndarray
    keypoints_confidence: np.ndarray
    confidence: float = 1.0


class PieceKeypointDetector:
    """Charge le modèle YOLO26-Pose (`.pt` ou moteur TensorRT `.engine`) et détecte les pièces sur chaque image."""

    def __init__(self, weights_path: str | Path, device: int | str = 0) -> None:
        """Charge le modèle YOLO et effectue une détection à vide pour initialiser le GPU.

        Args:
            weights_path: Chemin vers le fichier de poids `.pt` ou le moteur TensorRT `.engine`.
            device: Périphérique d'inférence (`0` pour le premier GPU CUDA, `"cpu"`, etc.).

        Raises:
            FileNotFoundError: Si `weights_path` n'existe pas sur le disque.
        """
        resolved_path = Path(weights_path)
        if not resolved_path.is_file():
            raise FileNotFoundError(f"Modèle YOLO-Pose introuvable : {resolved_path}. ")

        from ultralytics import YOLO

        self._model = YOLO(str(resolved_path), task="pose")
        self._device = device

        # Passe une image vide au démarrage pour initialiser le GPU et éviter un ralentissement sur la première image.
        self._model.predict(
            source=np.zeros((CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX, 3), dtype=np.uint8),
            conf=DEFAULT_DETECTION_CONFIDENCE,
            iou=DEFAULT_IOU_THRESHOLD,
            nms=True,
            imgsz=YOLO_IMAGE_SIZE_PX,
            device=device,
            verbose=False,
        )

    def detect_pieces(self, color_image: np.ndarray) -> list[DetectedPiece2D]:
        """Détecte toutes les pièces visibles dans une image couleur.

        Args:
            color_image: Image BGR de forme `(H, W, 3)` en `uint8`.

        Returns:
            Liste des pièces détectées avec leur classe, leur rectangle `[x1, y1, x2, y2]`
            et leurs 9 points clés `(u, v)` en pixels (liste vide si rien n'est détecté).
        """
        result = self._model.predict(
            source=color_image,
            conf=DEFAULT_DETECTION_CONFIDENCE,
            iou=DEFAULT_IOU_THRESHOLD,
            nms=True,
            imgsz=YOLO_IMAGE_SIZE_PX,
            device=self._device,
            verbose=False,
        )[0]
        if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
            return []

        boxes_xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float64)
        classes = result.boxes.cls.cpu().numpy().astype(np.int64)
        scores = result.boxes.conf.cpu().numpy().astype(np.float64)
        keypoints_xy = result.keypoints.xy.cpu().numpy().astype(np.float64)
        keypoints_conf = result.keypoints.conf.cpu().numpy().astype(np.float64)

        return [
            DetectedPiece2D(
                class_id=int(classes[i]),
                box_xyxy_px=boxes_xyxy[i],
                keypoints_uv_px=keypoints_xy[i],
                keypoints_confidence=keypoints_conf[i],
                confidence=float(scores[i]),
            )
            for i in range(len(boxes_xyxy))
        ]
