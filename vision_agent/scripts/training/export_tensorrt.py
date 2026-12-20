"""Export du modèle YOLO26-Pose en TensorRT FP16.

Ce script convertit le fichier PyTorch `best.pt` (issu de `train_yolo.py`)
en un moteur `.engine` optimisé en demi-précision FP16 pour l'inférence temps réel
sur la Jetson AGX Xavier.

Doit être exécuté directement sur l'appareil qui fera l'inférence,
car un `.engine` est lié au GPU qui l'a compilé.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import YOLO_IMAGE_SIZE_PX
from configs.paths import DEFAULT_WEIGHTS_PATH
from perception.detector import DEFAULT_DETECTION_CONFIDENCE, DEFAULT_IOU_THRESHOLD


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH)
    parser.add_argument("--workspace", type=int, default=4, help="Mémoire TensorRT en Go.")
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    if not args.weights.is_file():
        raise FileNotFoundError(f"Fichier introuvable : {args.weights}")

    from ultralytics import YOLO

    export_kwargs = dict(
        format="engine",
        imgsz=YOLO_IMAGE_SIZE_PX,
        half=True,
        nms=True,
        conf=DEFAULT_DETECTION_CONFIDENCE,
        iou=DEFAULT_IOU_THRESHOLD,
        dynamic=False,
        workspace=args.workspace,
        device=0,
    )

    model = YOLO(str(args.weights.resolve()), task="pose")
    try:
        exported_path = model.export(simplify=True, **export_kwargs)
    except Exception as exc:
        print(f"Avertissement : échec de simplify=True ({exc}), nouvelle tentative avec simplify=False.")
        exported_path = model.export(simplify=False, **export_kwargs)
    print(f"Compilation terminée : {Path(exported_path)}")


if __name__ == "__main__":
    main()
