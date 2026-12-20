"""Calibration extrinsèque de la caméra RealSense D435i avec une mire ChArUco.

Ce script mesure la position et l'orientation de la caméra dans la base du robot (ou par rapport
au plan de la table) et enregistre la matrice de passage 4x4 correspondante au format `.npy`. 
Cette matrice sert ensuite à toute la chaîne de perception pour exprimer les poses des pièces 
et les nuages de points 3D dans le repère du YuMi.

Le script capture une image couleur, repère les coins de la feuille ChArUco posée à plat 
et estime sa pose devant la caméra. 

Lorsqu'il y a le robot (`--board-pos-in-base`), il en déduit `T_robot_cam` dans la base
du YuMi à partir de la pose mesurée du centre de la mire.
Sans le robot (`--table-only`), il aligne simplement le plan `Z = 0` sur la feuille, 
ce qui suffit pour tester la perception seule.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX
from configs.paths import DEFAULT_EXTRINSIC_PATH
from perception.calibration import (
    detect_charuco_pose_in_camera,
    table_from_camera_using_board_plane,
)
from perception.pipeline import RealSenseAlignedStream


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--table-only", action="store_true", help="Calibre uniquement le plan table Z=0 sans robot.")
    mode.add_argument(
        "--board-pos-in-base",
        type=float,
        nargs=3,
        default=None,
        metavar=("X_M", "Y_M", "Z_M"),
        help="Position (x, y, z) en mètres du centre de la mire dans la base du robot.",
    )
    parser.add_argument(
        "--board-quat-in-base",
        type=float,
        nargs=4,
        default=(0.0, 0.0, 0.0, 1.0),
        metavar=("QX", "QY", "QZ", "QW"),
        help="Quaternion (x, y, z, w) de la mire dans la base du robot (identité par défaut).",
    )
    parser.add_argument("--image", type=Path, default=None, help="Photo enregistrée à utiliser (sinon capture directe).")
    parser.add_argument("--output", type=Path, default=DEFAULT_EXTRINSIC_PATH, help="Fichier .npy de sortie.")
    return parser.parse_args()


def capture_single_color_frame() -> np.ndarray:
    """Capture une image couleur de la RealSense D435i."""
    stream = RealSenseAlignedStream()
    stream.start()
    try:
        color_image, _ = stream.read_aligned_frames()
        return color_image
    finally:
        stream.stop()


def main() -> None:
    """Acquiert l'image, calcule la matrice caméra vers robot (ou table) et l'enregistre sur disque."""
    args = parse_arguments()

    color_image = (
        cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if args.image is not None
        else capture_single_color_frame()
    )
    if color_image is None:
        raise FileNotFoundError(f"Impossible de lire l'image : {args.image}.")
    if color_image.shape[:2] != (CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX):
        raise ValueError(
            f"Résolution d'image {color_image.shape[1]}x{color_image.shape[0]} incompatible "
            f"(attendu : {CAMERA_WIDTH_PX}x{CAMERA_HEIGHT_PX})."
        )

    cam_from_board_tf, corner_count, reproj_px = detect_charuco_pose_in_camera(color_image)
    print(f"ChArUco détecté : {corner_count} coins, erreur de reprojection = {reproj_px:.3f} px")

    if args.table_only:
        robot_from_cam_tf = table_from_camera_using_board_plane(cam_from_board_tf)
    else:
        robot_from_board_tf = np.eye(4, dtype=np.float64)
        robot_from_board_tf[:3, :3] = Rotation.from_quat(args.board_quat_in_base).as_matrix()
        robot_from_board_tf[:3, 3] = args.board_pos_in_base
        # Passe du repère caméra au repère mire (inverse de T_cam_board), puis au repère robot.
        robot_from_cam_tf = robot_from_board_tf @ np.linalg.inv(cam_from_board_tf)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(args.output), robot_from_cam_tf)

    pos = robot_from_cam_tf[:3, 3]
    print(f"Matrice enregistrée dans : {args.output}")
    print(f"Position de la caméra mesurée : ({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}) m")


if __name__ == "__main__":
    main()
