"""Référentiel des quatre pièces d'assemblage (`Support`, `Bracket`, `Pin`, `Washer`) et de leurs symétries.

Ce fichier centralise : 
- Les cotes CAO
- Les masses
- Les réglages de collision
- Les formats de sortie pour l'IA PPO 

Pendant la génération des images synthétiques, il sert à charger les modèles USD/STL dans la scène, 
à placer les 9 points clés 2D attendus par YOLO et à régler les ambiguïtés de symétrie dans les étiquettes. 
À l'inférence, il permet de retrouver la pose 6D par PnP, de garder une orientation continue d'une frame à 
l'autre et de dimensionner les tableaux envoyés à l'agent PPO.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from configs.paths import CAD_ASSETS_DIR, USD_ASSETS_DIR

# YOLO26-Pose prédit 9 points par pièce : le centre de la boîte 3D suivi de ses 8 sommets.
# Dans les fichiers d'étiquettes YOLO, chaque point comporte 3 valeurs : u, v et visibilité.
KEYPOINT_COUNT = 9
YOLO_KEYPOINT_VALUES = 3

# Dimensions des valeurs envoyées à l'agent : 2 cases fixes par classe de 9 valeurs
# [présence, x, y, z, qx, qy, qz, qw, fiabilité], et 2 cases obstacle de 5 valeurs.
PIECE_SLOTS_PER_CLASS = 2
PIECE_SLOT_DIM = 9
OBSTACLE_SLOT_COUNT = 2
OBSTACLE_SLOT_DIM = 5

# Les 12 arêtes relient les 8 sommets (indices 1 à 8) de `piece_keypoints_local`.
PIECE_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (1, 2), (3, 4), (5, 6), (7, 8),
    (1, 3), (2, 4), (5, 7), (6, 8),
    (1, 5), (2, 6), (3, 7), (4, 8),
)

# Modes de symétrie autour de l'axe Z local de chaque pièce.
SYMMETRY_NONE = "none"
SYMMETRY_DISCRETE_Z90 = "discrete_z90"  # Pin : tête carrée identique tous les 90 degrés autour de Z.
SYMMETRY_AXIAL_Z_FLIP = "axial_z_flip"  # Washer : octogone identique tous les 45 degrés autour de Z et dessus/dessous.

# Le Pin ayant une tête carrée, une rotation de 0°, 90°, 180° ou 270° autour de son axe Z local
# donne exactement la même pièce visuellement. Ces 4 matrices servent à choisir une orientation de
# référence (ou la plus proche de la frame précédente) sans changer l'aspect du modèle.
PIN_Z90_ROTATIONS_LOCAL = np.array(
    [
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    ],
    dtype=np.float64,
)

# Ordre équivalent des 9 points clés du Pin après chacune de ces 4 rotations (le centre 0 ne bouge pas).
# Pendant l'entraînement YOLO, la fonction de perte compare la prédiction à ces 4 permutations et garde
# la plus proche : le réseau n'est donc pas pénalisé s'il prédit les sommets tournés de 90°.
PIN_KEYPOINT_PERMUTATIONS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8),
    (0, 5, 6, 1, 2, 7, 8, 3, 4),
    (0, 7, 8, 5, 6, 3, 4, 1, 2),
    (0, 3, 4, 7, 8, 1, 2, 5, 6),
)


@dataclass(frozen=True)
class PieceSpec:
    """Caractéristiques géométriques et physiques d'une pièce."""

    class_id: int
    name: str
    usd_filename: str
    cad_filename: str
    bounds_min_m: tuple[float, float, float]
    bounds_max_m: tuple[float, float, float]
    mass_kg: float
    collision_approximation: str
    max_instances_on_table: int
    default_color_rgb: tuple[float, float, float]
    symmetry: str = SYMMETRY_NONE
    keypoint_permutations: tuple[tuple[int, ...], ...] = ()

    @property
    def usd_path(self) -> Path:
        """Chemin du fichier USD de la pièce dans `assets/usd`."""
        return USD_ASSETS_DIR / self.usd_filename

    @property
    def cad_path(self) -> Path:
        """Chemin du fichier STL de la pièce dans `assets/cad`."""
        return CAD_ASSETS_DIR / self.cad_filename


def piece_centroid_local(piece: PieceSpec) -> np.ndarray:
    """Centre de la pièce dans son repère CAO.

    Args:
        piece: Pièce concernée.

    Returns:
        Coordonnées (x, y, z) du centre en mètres, forme (3,).
    """
    return _KEYPOINTS_BY_ID[piece.class_id][0]


def piece_keypoints_local(piece: PieceSpec) -> np.ndarray:
    """Coordonnées locales des 9 points clés de la pièce : le centre (indice 0) puis les 8 sommets (indices 1 à 8).

    Cet ordre sert à la fois à générer les étiquettes des images synthétiques et à calculer la pose avec PnP.

    Args:
        piece: Pièce concernée.

    Returns:
        Points 3D locaux en mètres, forme (9, 3), float64.
    """
    return _KEYPOINTS_BY_ID[piece.class_id]


def canonicalize_piece_pose(
    position_m: np.ndarray,
    rotation_matrix: np.ndarray,
    piece: PieceSpec,
    reference_rotation: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Résout les symétries d'une pièce pour obtenir une orientation unique ou continue entre frames.

    Pour les pièces symétriques (`Pin` tous les 90° autour de Z, `Washer` symétrique autour de Z et
    retournable dessus/dessous), plusieurs rotations décrivent la même géométrie. Sans référence, on
    choisit une convention fixe (axe Z vers le haut pour la `Washer`, axe X le plus haut possible pour
    le `Pin`). Avec `reference_rotation` (la pose de la frame précédente), on retient la symétrie la
    plus proche afin d'éviter des sauts brusques de 90° ou 180° pendant le suivi.

    Args:
        position_m: Position de l'origine de la pièce en mètres, forme (3,).
        rotation_matrix: Matrice de rotation 3x3 de la pièce, forme (3, 3).
        piece: Définition de la pièce concernée.
        reference_rotation: Matrice de rotation 3x3 de la frame précédente dans le même repère, si disponible.

    Returns:
        Couple `(position_corrigée, rotation_canonique)` de formes (3,) et (3, 3), avec `position_corrigée`
        ajustée pour que le centre physique de la pièce reste immobile en cas de retournement.
    """
    if piece.symmetry == SYMMETRY_NONE:
        return position_m.copy(), rotation_matrix.copy()

    if piece.symmetry == SYMMETRY_AXIAL_Z_FLIP:
        z_axis = rotation_matrix[:, 2] / np.linalg.norm(rotation_matrix[:, 2])
        x_axis = None
        if reference_rotation is not None:
            # Garde l'axe Z orienté dans le même sens qu'à la frame précédente, puis projette l'ancien X
            # orthogonalement à Z pour ne pas faire tourner la rondelle autour de son axe.
            if float(np.dot(z_axis, reference_rotation[:, 2])) < 0.0:
                z_axis = -z_axis
            ref_x = reference_rotation[:, 0]
            x_proj = ref_x - float(np.dot(ref_x, z_axis)) * z_axis
            x_norm = float(np.linalg.norm(x_proj))
            if x_norm > 1e-3:
                x_axis = x_proj / x_norm
        elif z_axis[2] < 0.0:
            # Sans référence, impose Z vers +Z du repère cible pour que le dessus reste toujours du même côté.
            z_axis = -z_axis

        if x_axis is None:
            # Si Z est presque confondu avec X, bascule sur Y pour construire un repère valide.
            fallback = np.array([1.0, 0.0, 0.0] if abs(float(z_axis[0])) < 0.999 else [0.0, 1.0, 0.0])
            x_axis = fallback - float(np.dot(fallback, z_axis)) * z_axis
            x_axis /= np.linalg.norm(x_axis)
        best_rotation = np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))
    else:
        # SYMMETRY_DISCRETE_Z90 (Pin)
        candidates = rotation_matrix @ PIN_Z90_ROTATIONS_LOCAL
        if reference_rotation is not None:
            # Choisit parmi les 4 rotations de 90° celle dont les axes s'alignent le mieux avec la frame précédente.
            scores = np.einsum("nij,ij->n", candidates, reference_rotation)
        else:
            # Sans référence, choisit la face dont l'axe X local monte le plus haut (départage sur +X si horizontale).
            x_axes = candidates[:, :, 0]
            scores = x_axes[:, 2] + 1e-3 * x_axes[:, 0]
        best_rotation = candidates[int(np.argmax(scores))]

    # L'origine CAO est posée sous la pièce (z = 0) et non en son centre : un retournement la déplace d'une face à l'autre.
    # On compense ce décalage pour garder le centre géométrique exactement au même endroit dans l'espace.
    corrected_position = position_m + (rotation_matrix - best_rotation) @ piece_centroid_local(piece)
    return corrected_position, best_rotation


# Les quatre pièces du projet : dimensions STL en mètres et masses en kg (PLA avec remplissage à 45 %, soit 550 kg/m3).
# `max_instances_on_table` (jusqu'à 4) sert à densifier les scènes d'entraînement YOLO ; en RL, l'observation reste bornée à `PIECE_SLOTS_PER_CLASS` (2) par classe.
REGISTERED_PIECES: tuple[PieceSpec, ...] = (
    PieceSpec(
        class_id=0,
        name="support",
        usd_filename="Support.usd",
        cad_filename="Support.stl",
        bounds_min_m=(-0.08000, -0.06500, 0.00000),
        bounds_max_m=(0.08000, 0.06500, 0.13500),
        mass_kg=0.454,
        collision_approximation="convexDecomposition",
        max_instances_on_table=2,
        default_color_rgb=(0.65, 0.66, 0.68),
    ),
    PieceSpec(
        class_id=1,
        name="bracket",
        usd_filename="Bracket.usd",
        cad_filename="Bracket.stl",
        bounds_min_m=(-0.03750, -0.02250, 0.00000),
        bounds_max_m=(0.03750, 0.02250, 0.05800),
        mass_kg=0.029,
        collision_approximation="convexDecomposition",
        max_instances_on_table=4,
        default_color_rgb=(0.18, 0.45, 0.82),
    ),
    PieceSpec(
        class_id=2,
        name="pin",
        usd_filename="Pin.usd",
        cad_filename="Pin.stl",
        bounds_min_m=(-0.01750, -0.01750, 0.00000),
        bounds_max_m=(0.01750, 0.01750, 0.07500),
        mass_kg=0.019,
        collision_approximation="convexHull",
        max_instances_on_table=4,
        default_color_rgb=(0.22, 0.72, 0.30),
        symmetry=SYMMETRY_DISCRETE_Z90,
        keypoint_permutations=PIN_KEYPOINT_PERMUTATIONS,
    ),
    PieceSpec(
        class_id=3,
        name="washer",
        usd_filename="Washer.usd",
        cad_filename="Washer.stl",
        bounds_min_m=(-0.01600, -0.01600, 0.00000),
        bounds_max_m=(0.01600, 0.01600, 0.00800),
        mass_kg=0.0014,
        collision_approximation="convexDecomposition",
        max_instances_on_table=4,
        default_color_rgb=(0.90, 0.68, 0.14),
        symmetry=SYMMETRY_AXIAL_Z_FLIP,
    ),
)

PIECE_SLOT_COUNT = len(REGISTERED_PIECES) * PIECE_SLOTS_PER_CLASS
PIECES_BY_ID: dict[int, PieceSpec] = {piece.class_id: piece for piece in REGISTERED_PIECES}
PIECES_BY_NAME: dict[str, PieceSpec] = {piece.name: piece for piece in REGISTERED_PIECES}

# Points clés 3D locaux pré-calculés par pièce : centre (indice 0) puis les 8 sommets (indices 1 à 8).
_KEYPOINTS_BY_ID: dict[int, np.ndarray] = {
    piece.class_id: np.vstack(
        (
            0.5 * (np.asarray(piece.bounds_min_m, dtype=np.float64) + np.asarray(piece.bounds_max_m, dtype=np.float64)),
            np.asarray(list(product(*zip(piece.bounds_min_m, piece.bounds_max_m))), dtype=np.float64),
        )
    )
    for piece in REGISTERED_PIECES
}
