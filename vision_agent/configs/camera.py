"""Paramètres optiques et position de la caméra RealSense D435i.

Ce fichier regroupe la position de la caméra sous le torse du robot, le profil nominal
`848x480` à 60 Hz, ainsi que les dimensions du capteur couleur pour le rendu dans Isaac Sim.

Il sert de référence unique pour tous les programmes de vision, aussi bien pour la caméra
virtuelle lors de la génération de données (`Replicator`) que pour le calcul `PnP` et la
projection 3D de la profondeur sur la vraie caméra.
Comme la RealSense renvoie des images déjà redressées, il n'y a aucune distorsion optique à corriger.
"""

from __future__ import annotations

import numpy as np

# Caméra Intel RealSense D435i.
CAMERA_SERIAL_NUMBER = "841612070341"
# Distance minimale valide du capteur de profondeur D435i, en mètres (en dessous de 10 cm, les mesures sont nulles ou invalides).
MIN_VALID_DEPTH_M = 0.10

# Position nominale dans la base du robot, en mètres.
# La caméra est sous le torse à 35 cm de haut et regarde le centre de la table à 30 degrés de la verticale.
CAMERA_POSITION_IN_BASE_M = (0.10, 0.0, 0.35)
CAMERA_LOOK_AT_IN_BASE_M = (0.30, 0.0, 0.0)
TABLE_HEIGHT_IN_BASE_M = 0.0

# Profil nominal d'usine de la caméra 841612070341 (848x480, 60 Hz) :
# focales et centre optique en pixels, et taille d'entrée YOLO `(hauteur, largeur)` multiple de 32.
CAMERA_WIDTH_PX = 848
CAMERA_HEIGHT_PX = 480
CAMERA_FPS = 60
COLOR_FX_PX = 616.8828
COLOR_FY_PX = 617.0322
COLOR_CX_PX = 430.3853
COLOR_CY_PX = 240.2424
YOLO_IMAGE_SIZE_PX = (480, 864)

# Capteur RGB modélisé dans Isaac Sim : focale et dimensions du capteur en mm,
# distances minimale et maximale visibles par la caméra virtuelle en m.
VIRTUAL_FOCAL_LENGTH_MM = 1.93
HORIZONTAL_APERTURE_MM = 2.6531
VERTICAL_APERTURE_MM = 1.5014
VIRTUAL_CLIPPING_RANGE_M = (0.02, 5.0)


def color_intrinsic_matrix() -> np.ndarray:
    """Construit la matrice intrinsèque 3x3 de la caméra couleur.

    Comme la carte de profondeur est alignée sur l'image couleur et déjà redressée par la caméra,
    cette matrice sert à la fois au PnP et à l'ICP.

    Returns:
        Matrice 3x3 en pixels au format float64.
    """
    return np.array(
        [
            [COLOR_FX_PX, 0.0, COLOR_CX_PX],
            [0.0, COLOR_FY_PX, COLOR_CY_PX],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
