from __future__ import annotations

from pathlib import Path

VISION_ROOT_DIR = Path(__file__).resolve().parents[1]

# Assets (fichiers CAO, USD et modèle du robot).
ASSETS_DIR = VISION_ROOT_DIR / "assets"
CAD_ASSETS_DIR = ASSETS_DIR / "cad"
USD_ASSETS_DIR = ASSETS_DIR / "usd"
ROBOT_USD_PATH = VISION_ROOT_DIR.parent / "robot_agent" / "assets" / "usd" / "yumi" / "yumi.usda"

# Dossier regroupant toutes les données générées ou entraînées.
DATA_DIR = VISION_ROOT_DIR / "data"

# Calibration de la caméra et captures de mire ChArUco.
CALIBRATION_DIR = DATA_DIR / "calibration"
DEFAULT_EXTRINSIC_PATH = CALIBRATION_DIR / "camera_to_robot_extrinsics.npy"

# Données liées à la génération synthétique et à l'entraînement YOLO26-Pose.
TRAINING_DIR = DATA_DIR / "training"
DATASETS_DIR = TRAINING_DIR / "datasets"
DEFAULT_DATASET_DIR = DATASETS_DIR / "synthetic_yolo_pose"
DEFAULT_DATASET_YAML_PATH = DEFAULT_DATASET_DIR / "dataset.yaml"
RUNS_DIR = TRAINING_DIR / "runs"
DEFAULT_WEIGHTS_PATH = RUNS_DIR / "yolo26m_10kdata" / "weights" / "best.pt"
TABLE_TEXTURES_DIR = TRAINING_DIR / "table_textures"
