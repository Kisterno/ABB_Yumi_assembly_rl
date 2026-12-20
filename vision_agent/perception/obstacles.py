"""Détection d'obstacles dans le champ de vision de la caméra à partir de la carte de profondeur.

La carte de profondeur est d'abord sous-échantillonnée puis projetée dans la base du robot, 
puis on retire tout ce qui est connu : la table, la zone hors de portée, les deux bras et 
les pièces déjà localisées. Les points restants sont regroupés par proximité pour remplir les
2 cases obstacle `[présence, x, y, z, rayon]` fournies à l'agent.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from configs.camera import (
    COLOR_CX_PX,
    COLOR_CY_PX,
    COLOR_FX_PX,
    COLOR_FY_PX,
    MIN_VALID_DEPTH_M,
    TABLE_HEIGHT_IN_BASE_M,
)
from configs.pieces import (
    OBSTACLE_SLOT_COUNT,
    OBSTACLE_SLOT_DIM,
    PIECES_BY_ID,
)
from perception.pose_estimator import LocalizedPieceInBase

# Sous-échantillonnage de la profondeur (848x480 -> 85x48 points).
DEPTH_DOWNSAMPLE_STRIDE = 10

# Seuils de filtrage dans la base du robot, en mètres.
TABLE_CLEARANCE_THRESHOLD_M = 0.012  # Ignore tout ce qui est sous 12 mm au-dessus de la table.
MAX_WORKSPACE_REACH_M = 0.560        # Ignore ce qui est hors de portée des bras.
ARM_JOINT_MASK_RADIUS_M = 0.080      # Rayon retiré autour de chaque articulation/pince des bras.
KNOWN_PIECE_BOX_MARGIN_M = 0.015     # Marge autour des boîtes 3D des pièces déjà reconnues.

# Regroupement des points d'obstacles : au moins 15 points reliés à moins de 6 cm les uns des autres.
MIN_OBSTACLE_CLUSTER_POINTS = 15
MAX_OBSTACLE_CLUSTER_POINTS = 500
CLUSTER_NEIGHBOR_RADIUS_M = 0.060


def downsample_depth_to_base_cloud(
    depth_image_m: np.ndarray,
    robot_from_cam_tf: np.ndarray,
) -> np.ndarray:
    """Sous-échantillonne la carte de profondeur et projette les points valides dans la base du robot.

    Args:
        depth_image_m: Carte de profondeur alignée sur la couleur, en mètres, forme `(H, W)`.
        robot_from_cam_tf: Matrice de passage homogène 4x4 du repère caméra vers la base du robot.

    Returns:
        Nuage de points 3D en mètres dans la base du robot, forme `(N, 3)`.
    """
    sub_depth = depth_image_m[::DEPTH_DOWNSAMPLE_STRIDE, ::DEPTH_DOWNSAMPLE_STRIDE]
    row_idx, col_idx = np.nonzero((sub_depth > MIN_VALID_DEPTH_M) & np.isfinite(sub_depth))
    if row_idx.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    z_cam = sub_depth[row_idx, col_idx].astype(np.float64)
    # Remultiplie par le pas d'échantillonage pour retrouver les coordonnées pixels dans l'image d'origine.
    u_px = col_idx.astype(np.float64) * DEPTH_DOWNSAMPLE_STRIDE
    v_px = row_idx.astype(np.float64) * DEPTH_DOWNSAMPLE_STRIDE
    x_cam = (u_px - COLOR_CX_PX) * z_cam / COLOR_FX_PX
    y_cam = (v_px - COLOR_CY_PX) * z_cam / COLOR_FY_PX

    points_cam = np.column_stack((x_cam, y_cam, z_cam))
    return points_cam @ robot_from_cam_tf[:3, :3].T + robot_from_cam_tf[:3, 3]


def filter_obstacle_points_in_base(
    points_base_m: np.ndarray,
    arm_joint_positions_base_m: np.ndarray | None = None,
    known_pieces_base: list[LocalizedPieceInBase] | None = None,
) -> np.ndarray:
    """Retire la table, les bras du robot, les points trop loin et les pièces connues pour ne garder que les obstacles.

    Args:
        points_base_m: Nuage de points 3D en mètres dans la base du robot, forme `(N, 3)`.
        arm_joint_positions_base_m: Positions 3D en mètres des articulations et pinces des deux bras,
            forme `(M, 3)`, à masquer autour d'un rayon fixe.
        known_pieces_base: Pièces déjà détectées dont la boîte 3D est exclue du nuage.

    Returns:
        Points filtrés susceptibles d'appartenir à des obstacles, forme `(K, 3)` en mètres.
    """
    if points_base_m.shape[0] == 0:
        return points_base_m

    # Ne garde que ce qui dépasse de la table tout en restant à portée des bras.
    above_table = points_base_m[:, 2] > (TABLE_HEIGHT_IN_BASE_M + TABLE_CLEARANCE_THRESHOLD_M)
    within_reach = np.linalg.norm(points_base_m, axis=1) <= MAX_WORKSPACE_REACH_M
    points = points_base_m[above_table & within_reach]
    if points.shape[0] == 0:
        return points

    # Retire une sphère autour de chaque articulation ou pince pour ne pas confondre le robot avec un obstacle.
    if arm_joint_positions_base_m is not None:
        joints = np.asarray(arm_joint_positions_base_m, dtype=np.float64).reshape(-1, 3)
        if joints.shape[0] > 0:
            dist_to_arm, _ = cKDTree(joints).query(points)
            points = points[dist_to_arm >= ARM_JOINT_MASK_RADIUS_M]
            if points.shape[0] == 0:
                return points

    if known_pieces_base:
        keep_mask = np.ones(points.shape[0], dtype=bool)
        for item in known_pieces_base:
            piece = PIECES_BY_ID[item.class_id]
            # Passe les points dans le repère local de la pièce : R^T appliqué à droite revient à @ R.
            rot_base_from_piece = Rotation.from_quat(item.quat_xyzw_base).as_matrix()
            local_pts = (points - item.position_base_m) @ rot_base_from_piece
            low = np.asarray(piece.bounds_min_m, dtype=np.float64) - KNOWN_PIECE_BOX_MARGIN_M
            high = np.asarray(piece.bounds_max_m, dtype=np.float64) + KNOWN_PIECE_BOX_MARGIN_M
            keep_mask &= ~np.all((local_pts >= low) & (local_pts <= high), axis=1)
        points = points[keep_mask]

    return points


def detect_obstacle_slots(
    depth_image_m: np.ndarray,
    robot_from_cam_tf: np.ndarray,
    arm_joint_positions_base_m: np.ndarray | None = None,
    known_pieces_base: list[LocalizedPieceInBase] | None = None,
) -> np.ndarray:
    """Regroupe les points d'obstacles par proximité et remplit les cases obstacle de l'agent RL.

    Les points restants après filtrage sont reliés en paquets, triés du plus peuplé au moins peuplé, 
    puis stockés dans les `OBSTACLE_SLOT_COUNT` cases sous la forme `[présence, x, y, z, rayon]`.

    Args:
        depth_image_m: Carte de profondeur en mètres, forme `(H, W)`.
        robot_from_cam_tf: Matrice de passage 4x4 du repère caméra vers la base du robot.
        arm_joint_positions_base_m: Positions 3D en mètres des articulations/pinces des bras à masquer.
        known_pieces_base: Liste des pièces déjà localisées à exclure.

    Returns:
        Tableau `(OBSTACLE_SLOT_COUNT, OBSTACLE_SLOT_DIM)` (soit `(2, 5)`) en mètres
        dans la base du robot.
    """
    slots = np.zeros((OBSTACLE_SLOT_COUNT, OBSTACLE_SLOT_DIM), dtype=np.float64)

    cloud_base = downsample_depth_to_base_cloud(depth_image_m, robot_from_cam_tf)
    obstacle_points = filter_obstacle_points_in_base(
        cloud_base,
        arm_joint_positions_base_m=arm_joint_positions_base_m,
        known_pieces_base=known_pieces_base,
    )
    if obstacle_points.shape[0] < MIN_OBSTACLE_CLUSTER_POINTS:
        return slots

    # Sous-échantillonnage si un gros obstacle proche produit trop de points pour le regroupement.
    if obstacle_points.shape[0] > MAX_OBSTACLE_CLUSTER_POINTS:
        step = (obstacle_points.shape[0] + MAX_OBSTACLE_CLUSTER_POINTS - 1) // MAX_OBSTACLE_CLUSTER_POINTS
        obstacle_points = obstacle_points[::step]

    # Regroupe les points voisins en paquets et ne garde que les plus gros.
    tree = cKDTree(obstacle_points)
    adjacency = tree.sparse_distance_matrix(tree, CLUSTER_NEIGHBOR_RADIUS_M, output_type="coo_matrix")
    _, labels = connected_components(adjacency, directed=False)
    counts = np.bincount(labels)

    valid_labels = np.flatnonzero(counts >= MIN_OBSTACLE_CLUSTER_POINTS)
    sorted_labels = valid_labels[np.argsort(-counts[valid_labels])]

    for slot_idx, label in enumerate(sorted_labels[:OBSTACLE_SLOT_COUNT]):
        cluster_pts = obstacle_points[labels == label]
        # La médiane évite qu'un point aberrant de profondeur ne décale le centre de l'obstacle.
        median_pos = np.median(cluster_pts, axis=0)
        radius = float(np.max(np.linalg.norm(cluster_pts - median_pos, axis=1)))
        slots[slot_idx, 0] = 1.0
        slots[slot_idx, 1:4] = median_pos
        slots[slot_idx, 4] = radius

    return slots

