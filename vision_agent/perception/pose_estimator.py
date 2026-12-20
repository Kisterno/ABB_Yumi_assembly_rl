"""Estimation de la pose 6D (position et orientation 3D) de chaque pièce détectée.

À partir des détections 2D et des 9 points clés prédits par YOLO sur l'image couleur,
ce module calcule la position et l'orientation de chaque pièce dans le repère de la caméra.
Une méthode PnP (SQPnP) calcule d'abord une première pose 3D en mettant en correspondance les
points clés 2D et leurs coordonnées connues sur le modèle CAO. À partir de la carte de profondeur
de la RealSense, la distance le long du rayon optique est pré-calculé, puis un recalage 
ICP point-to-plane ajuste la pose sur les faces CAO visibles par la caméra. 

Chaque pose est accompagnée d'un score de fiabilité entre 0 et 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from configs.camera import (
    COLOR_CX_PX,
    COLOR_CY_PX,
    COLOR_FX_PX,
    COLOR_FY_PX,
    MIN_VALID_DEPTH_M,
    TABLE_HEIGHT_IN_BASE_M,
    color_intrinsic_matrix,
)
from configs.pieces import PIECES_BY_ID, PieceSpec, piece_keypoints_local
from perception.detector import DetectedPiece2D

# Filtrage des points de profondeur pour l'ICP : au moins 5 mm au-dessus de la table
# (au-dessus du bruit du sol) et à moins de 5 mm de la surface CAO.
ICP_SURFACE_DISTANCE_THRESHOLD_M = 0.005
TABLE_CLEARANCE_FOR_ICP_M = 0.005

# Paramètres du pré-calage de la profondeur et de l'ICP (Tukey).
FRONT_FACE_COS_THRESHOLD = -0.15
MAX_RAY_DEPTH_SHIFT_M = 0.080
MAX_RAY_ALIGN_REPROJ_INCREASE_PX = 5.0  # Rejette le pré-calage s'il dégrade trop la projection 2D (ex. occlusion devant la pièce).
MIN_ICP_POINTS_COUNT = 25
MAX_ICP_CANDIDATE_POINTS = 1500
ICP_MAX_ITERATIONS = 20
ICP_TUKEY_SCALE_M = 0.003
ICP_MAX_TRANSLATION_DELTA_M = 0.015
ICP_MAX_ROTATION_DELTA_DEG = 15.0
ICP_MAX_REPROJ_INCREASE_PX = 1.2
ICP_MAX_CENTER_SHIFT_PX = 1.2
CAD_SAMPLED_POINT_COUNT = 2000

# Seuils SQPnP et calcul du score de fiabilité.
MIN_KEYPOINT_CONFIDENCE = 0.25
MIN_SQPNP_KEYPOINTS = 4
REPROJ_ERROR_SCALE_PX = 10.0
NO_DEPTH_RELIABILITY_FACTOR = 0.75


@dataclass(frozen=True)
class EstimatedPiecePose6D:
    """Pose 6D estimée d'une pièce dans le repère de la caméra, avec son score de fiabilité."""

    class_id: int
    position_cam_m: np.ndarray
    rotation_cam: np.ndarray
    reliability: float = 1.0


@dataclass(frozen=True)
class LocalizedPieceInBase:
    """Pièce localisée dans la base du robot avec son score de fiabilité entre 0 et 1."""

    class_id: int
    position_base_m: np.ndarray
    quat_xyzw_base: np.ndarray
    reliability: float


def _load_cad_clouds() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Charge chaque fichier STL et échantillonne ses points et normales CAO."""
    clouds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for class_id, piece in PIECES_BY_ID.items():
        mesh = o3d.io.read_triangle_mesh(str(piece.cad_path))
        mesh.compute_triangle_normals()
        cloud = mesh.sample_points_uniformly(number_of_points=CAD_SAMPLED_POINT_COUNT)
        cloud.normalize_normals()
        clouds[class_id] = (
            np.asarray(cloud.points, dtype=np.float64),
            np.asarray(cloud.normals, dtype=np.float64),
        )
    return clouds


def _valid_keypoint_correspondences(
    keypoints_uv_px: np.ndarray,
    keypoints_confidence: np.ndarray,
    piece: PieceSpec,
) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Extrait les paires de points clés 3D/2D valides et indique si le centre (indice 0) est présent."""
    object_points = piece_keypoints_local(piece)
    image_points = np.asarray(keypoints_uv_px, dtype=np.float64)

    # Un point clé hors de l'image est mis à (0, 0) : on l'ignore.
    valid_mask = (
        ((np.abs(image_points[:, 0]) > 1e-6) | (np.abs(image_points[:, 1]) > 1e-6))
        & (keypoints_confidence >= MIN_KEYPOINT_CONFIDENCE)
    )
    if int(np.sum(valid_mask)) < MIN_SQPNP_KEYPOINTS:
        return None
    return object_points[valid_mask], image_points[valid_mask], bool(valid_mask[0])


def _reprojection_errors_px(
    pose_cam: np.ndarray,
    object_points: np.ndarray,
    image_points: np.ndarray,
    camera_matrix: np.ndarray,
) -> np.ndarray:
    """Calcule l'erreur de reprojection 2D (en pixels) de chaque point clé pour une pose caméra donnée."""
    rvec, _ = cv2.Rodrigues(pose_cam[:3, :3])
    projected, _ = cv2.projectPoints(object_points, rvec, pose_cam[:3, 3], camera_matrix, None)
    return np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)


def _solve_sqpnp(
    valid_obj: np.ndarray,
    valid_img: np.ndarray,
    camera_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Calcule la pose 4x4 SQPnP dans le repère caméra et l'erreur de reprojection par point clé."""
    try:
        success, rvec, tvec = cv2.solvePnP(
            valid_obj,
            valid_img,
            camera_matrix,
            None,
            flags=cv2.SOLVEPNP_SQPNP,
        )
    except cv2.error:
        return None

    translation = np.asarray(tvec, dtype=np.float64).reshape(3)
    if not success or translation[2] <= MIN_VALID_DEPTH_M:
        return None

    pose_cam = np.eye(4, dtype=np.float64)
    pose_cam[:3, :3], _ = cv2.Rodrigues(rvec)
    pose_cam[:3, 3] = translation
    return pose_cam, _reprojection_errors_px(pose_cam, valid_obj, valid_img, camera_matrix)


def solve_initial_pose_sqpnp(
    keypoints_uv_px: np.ndarray,
    keypoints_confidence: np.ndarray,
    piece: PieceSpec,
    camera_matrix: np.ndarray,
) -> tuple[np.ndarray, float] | None:
    """Calcule une première pose 3D dans le repère caméra par SQPnP et son erreur de reprojection.

    Met en correspondance les 9 points clés 2D avec les 9 points clés locaux du modèle CAO.
    Renvoie `None` s'il y a moins de 4 points valides.

    Args:
        keypoints_uv_px: Coordonnées `(9, 2)` en pixels des points clés.
        keypoints_confidence: Confiances `(9,)` associées aux points clés.
        piece: Caractéristiques géométriques de la pièce.
        camera_matrix: Matrice intrinsèque `(3, 3)` de la caméra couleur, en pixels.

    Returns:
        Tuple `(pose_4x4, erreur_reproj_px)` ou `None` en cas d'échec.
    """
    correspondences = _valid_keypoint_correspondences(keypoints_uv_px, keypoints_confidence, piece)
    if correspondences is None:
        return None
    result = _solve_sqpnp(correspondences[0], correspondences[1], camera_matrix)
    if result is None:
        return None
    pose_cam, reproj_errors = result
    return pose_cam, float(np.mean(reproj_errors))


def align_pose_depth_along_ray(
    pnp_pose_cam: np.ndarray,
    front_cad_points_cam: np.ndarray,
    depth_image_m: np.ndarray,
    robot_from_cam_tf: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Réestime la distance SQPnP le long du rayon caméra avec la carte de profondeur.

    Sur les petites pièces (`Pin`, `Washer`), 1 pixel de variation sur les points clés YOLO
    décale la distance SQPnP de 10 à 20 mm et la fait sortir de la marge de l'ICP (5 mm).
    Il est donc important de faire un pré-alignement grossier de la profondeur.

    Args:
        pnp_pose_cam: Pose `4x4` issue de SQPnP dans le repère caméra.
        front_cad_points_cam: Points CAO `(M, 3)` des faces tournées vers la caméra, en mètres.
        depth_image_m: Carte de profondeur `(H, W)` alignée sur l'image couleur, en mètres.
        robot_from_cam_tf: Matrice `4x4` de passage du repère caméra vers la base du robot.

    Returns:
        Tuple `(pose_4x4, decalage_applique)` dans le repère caméra.
    """
    height, width = depth_image_m.shape[:2]
    z_raw = front_cad_points_cam[:, 2]
    valid_z = z_raw > MIN_VALID_DEPTH_M
    if not np.any(valid_z):
        return pnp_pose_cam, False

    z_cad = z_raw[valid_z]
    pts_valid = front_cad_points_cam[valid_z]
    u_px = np.rint(pts_valid[:, 0] * COLOR_FX_PX / z_cad + COLOR_CX_PX).astype(np.int32)
    v_px = np.rint(pts_valid[:, 1] * COLOR_FY_PX / z_cad + COLOR_CY_PX).astype(np.int32)
    in_bounds = (u_px >= 0) & (u_px < width) & (v_px >= 0) & (v_px < height)
    if not np.any(in_bounds):
        return pnp_pose_cam, False

    # Ne garde que le point CAO le plus proche de la caméra pour chaque pixel.
    u_px, v_px, z_cad = u_px[in_bounds], v_px[in_bounds], z_cad[in_bounds]
    order_z = np.argsort(z_cad)
    u_px, v_px, z_cad = u_px[order_z], v_px[order_z], z_cad[order_z]
    _, first_per_pixel = np.unique(v_px * width + u_px, return_index=True)
    u_px, v_px, z_cad = u_px[first_per_pixel], v_px[first_per_pixel], z_cad[first_per_pixel]

    z_meas = depth_image_m[v_px, u_px]
    valid_depth = (z_meas > MIN_VALID_DEPTH_M) & np.isfinite(z_meas)
    if not np.any(valid_depth):
        return pnp_pose_cam, False

    u_v, v_v, z_mv, z_cv = u_px[valid_depth], v_px[valid_depth], z_meas[valid_depth], z_cad[valid_depth]
    x_m = (u_v - COLOR_CX_PX) * z_mv / COLOR_FX_PX
    y_m = (v_v - COLOR_CY_PX) * z_mv / COLOR_FY_PX
    pts_m = np.column_stack((x_m, y_m, z_mv))
    z_robot = pts_m @ robot_from_cam_tf[2, :3] + robot_from_cam_tf[2, 3]
    above_table = z_robot > (TABLE_HEIGHT_IN_BASE_M + TABLE_CLEARANCE_FOR_ICP_M)
    if int(np.sum(above_table)) < MIN_ICP_POINTS_COUNT:
        return pnp_pose_cam, False

    delta_z = float(np.median(z_mv[above_table] - z_cv[above_table]))
    if abs(delta_z) >= MAX_RAY_DEPTH_SHIFT_M or (pnp_pose_cam[2, 3] + delta_z) <= MIN_VALID_DEPTH_M:
        return pnp_pose_cam, False

    shifted = pnp_pose_cam.copy()
    shifted[:3, 3] = pnp_pose_cam[:3, 3] * ((pnp_pose_cam[2, 3] + delta_z) / pnp_pose_cam[2, 3])
    return shifted, True


def extract_piece_depth_points(
    depth_image_m: np.ndarray,
    box_xyxy_px: np.ndarray,
    cad_points_cam: np.ndarray,
    robot_from_cam_tf: np.ndarray,
) -> np.ndarray:
    """Extrait les points 3D de la pièce depuis la carte de profondeur.

    Les pixels valides dans la boîte 2D sont reprojetés en 3D dans le repère caméra, puis filtrés
    pour ne garder que les points situés au-dessus de la table et proches de la face avant CAO
    (ce qui élimine l'arrière-plan, le sol et les pièces voisines).

    Args:
        depth_image_m: Carte de profondeur `(H, W)` alignée sur l'image couleur, en mètres.
        box_xyxy_px: Boîte 2D `[x_min, y_min, x_max, y_max]` en pixels.
        cad_points_cam: Nuage CAO avant `(M, 3)` placé à la pose initiale dans le repère caméra, en mètres.
        robot_from_cam_tf: Matrice `4x4` de passage du repère caméra vers la base du robot.

    Returns:
        Nuage de points `(N, 3)` en mètres dans le repère caméra.
    """
    height, width = depth_image_m.shape[:2]
    x_min = max(0, int(np.floor(box_xyxy_px[0])))
    y_min = max(0, int(np.floor(box_xyxy_px[1])))
    x_max = min(width, int(np.ceil(box_xyxy_px[2])))
    y_max = min(height, int(np.ceil(box_xyxy_px[3])))

    if x_max <= x_min or y_max <= y_min:
        return np.empty((0, 3), dtype=np.float64)

    roi_depth = depth_image_m[y_min:y_max, x_min:x_max]
    valid_v, valid_u = np.nonzero((roi_depth > MIN_VALID_DEPTH_M) & np.isfinite(roi_depth))
    if valid_u.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Reprojection des pixels valides en points 3D dans le repère de la caméra.
    z_cam = roi_depth[valid_v, valid_u].astype(np.float64)
    u_px = valid_u.astype(np.float64) + x_min
    v_px = valid_v.astype(np.float64) + y_min
    x_cam = (u_px - COLOR_CX_PX) * z_cam / COLOR_FX_PX
    y_cam = (v_px - COLOR_CY_PX) * z_cam / COLOR_FY_PX
    points_cam = np.column_stack((x_cam, y_cam, z_cam))

    # Retire les points appartenant à la table en regardant leur hauteur Z dans le repère du robot.
    z_in_robot = points_cam @ robot_from_cam_tf[2, :3] + robot_from_cam_tf[2, 3]
    points_cam = points_cam[z_in_robot > (TABLE_HEIGHT_IN_BASE_M + TABLE_CLEARANCE_FOR_ICP_M)]
    if points_cam.shape[0] == 0:
        return points_cam

    # Sous-échantillonnage si la boîte contient trop de points, avant le filtrage fin par distance.
    if points_cam.shape[0] > MAX_ICP_CANDIDATE_POINTS:
        step = (points_cam.shape[0] + MAX_ICP_CANDIDATE_POINTS - 1) // MAX_ICP_CANDIDATE_POINTS
        points_cam = points_cam[::step]

    distances, _ = cKDTree(cad_points_cam).query(points_cam)
    return points_cam[distances <= ICP_SURFACE_DISTANCE_THRESHOLD_M]


def refine_pose_point_to_plane_icp(
    measured_points_cam: np.ndarray,
    initial_pose_cam: np.ndarray,
    target_points_cam: np.ndarray,
    target_normals_cam: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Ajuste la pose initiale par ICP point-to-plane.

    On utilise l'ICP sur les seules faces CAO orientées vers la caméra, et on
    rejette tout saut incohérent (> 15 mm ou > 15°) afin d'éviter les décrochages 
    sur les pièces plates (`Washer`) ou étroites (`Pin`).

    Args:
        measured_points_cam: Points de profondeur `(N, 3)` filtrés pour cette pièce, en mètres.
        initial_pose_cam: Pose `4x4` initiale dans le repère caméra.
        target_points_cam: Points CAO visibles `(M, 3)` placés à `initial_pose_cam`, en mètres.
        target_normals_cam: Normales unitaires `(M, 3)` correspondantes dans le repère caméra.

    Returns:
        Tuple `(pose_4x4, icp_reussi)` dans le repère caméra.
    """
    if measured_points_cam.shape[0] < MIN_ICP_POINTS_COUNT:
        return initial_pose_cam, False

    source_cloud = o3d.geometry.PointCloud()
    source_cloud.points = o3d.utility.Vector3dVector(measured_points_cam)

    target_cloud = o3d.geometry.PointCloud()
    target_cloud.points = o3d.utility.Vector3dVector(target_points_cam)
    target_cloud.normals = o3d.utility.Vector3dVector(target_normals_cam)

    robust_loss = o3d.pipelines.registration.TukeyLoss(k=ICP_TUKEY_SCALE_M)
    registration = o3d.pipelines.registration.registration_icp(
        source_cloud,
        target_cloud,
        ICP_SURFACE_DISTANCE_THRESHOLD_M,
        np.eye(4, dtype=np.float64),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(robust_loss),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=ICP_MAX_ITERATIONS),
    )
    if registration.fitness <= 0.0:
        return initial_pose_cam, False

    delta_tf = np.linalg.inv(np.asarray(registration.transformation, dtype=np.float64))
    refined_pose = delta_tf @ initial_pose_cam

    # Vérifie que le déplacement réel de la pièce n'est pas trop important.
    translation_delta_m = float(np.linalg.norm(refined_pose[:3, 3] - initial_pose_cam[:3, 3]))
    rotation_delta_deg = float(np.rad2deg(Rotation.from_matrix(delta_tf[:3, :3]).magnitude()))
    if translation_delta_m > ICP_MAX_TRANSLATION_DELTA_M or rotation_delta_deg > ICP_MAX_ROTATION_DELTA_DEG:
        return initial_pose_cam, False

    return refined_pose, True


def compute_pose_reliability(
    detection_confidence: float,
    reproj_error_px: float,
    depth_confirmed: bool,
) -> float:
    """Calcule un score de fiabilité entre 0 et 1 combinant détection YOLO, reprojection et profondeur.

    Args:
        detection_confidence: Confiance brute YOLO de la boîte 2D, entre 0 et 1.
        reproj_error_px: Erreur moyenne de reprojection 2D de la pose finale, en pixels.
        depth_confirmed: Indique si la profondeur stéréo (pré-calage ou ICP) a confirmé la distance.

    Returns:
        Score de fiabilité borné dans `[0, 1]`.
    """
    geom_score = float(np.exp(-reproj_error_px / REPROJ_ERROR_SCALE_PX))
    depth_factor = 1.0 if depth_confirmed else NO_DEPTH_RELIABILITY_FACTOR
    return float(np.clip(detection_confidence * geom_score * depth_factor, 0.0, 1.0))


class Pose6DEstimator:
    """Enchaîne SQPnP, pré-calage profondeur puis recalage ICP pour chaque pièce détectée."""

    def __init__(self) -> None:
        self._camera_matrix = color_intrinsic_matrix()
        # Pré-charge les STL dès l'initialisation pour éviter un temps mort sur la 1re image.
        self._cad_clouds = _load_cad_clouds()

    def estimate_poses(
        self,
        detections: list[DetectedPiece2D],
        depth_image_m: np.ndarray,
        robot_from_cam_tf: np.ndarray,
    ) -> list[EstimatedPiecePose6D]:
        """Estime la pose 6D et la fiabilité dans le repère caméra de chaque pièce détectée.

        Args:
            detections: Liste des détections 2D renvoyées par YOLO sur l'image couleur.
            depth_image_m: Carte de profondeur `(H, W)` en mètres.
            robot_from_cam_tf: Matrice `4x4` de passage du repère caméra vers la base du robot.

        Returns:
            Liste des poses 6D estimées (les détections inconnues ou sans assez de points valides sont ignorées).
        """
        estimated_poses: list[EstimatedPiecePose6D] = []

        for detection in detections:
            piece = PIECES_BY_ID.get(detection.class_id)
            if piece is None:
                continue

            correspondences = _valid_keypoint_correspondences(
                detection.keypoints_uv_px, detection.keypoints_confidence, piece
            )
            if correspondences is None:
                continue
            valid_obj, valid_img, has_center = correspondences

            sqpnp_result = _solve_sqpnp(valid_obj, valid_img, self._camera_matrix)
            if sqpnp_result is None:
                continue
            pose_cam, err_init = sqpnp_result
            reproj_error_px = float(np.mean(err_init))
            depth_confirmed = False

            cad_points, cad_normals = self._cad_clouds[piece.class_id]
            rot_pnp = pose_cam[:3, :3]
            cad_pts_cam = cad_points @ rot_pnp.T + pose_cam[:3, 3]
            cad_normals_cam = cad_normals @ rot_pnp.T

            # Ne garde que les points CAO orientés vers la caméra.
            norms = np.maximum(np.linalg.norm(cad_pts_cam, axis=1, keepdims=True), 1e-9)
            view_dirs = cad_pts_cam / norms
            front_mask = np.einsum("ij,ij->i", cad_normals_cam, view_dirs) < FRONT_FACE_COS_THRESHOLD
            front_points = cad_pts_cam[front_mask]
            front_normals = cad_normals_cam[front_mask]

            if front_points.shape[0] >= MIN_ICP_POINTS_COUNT:
                pose_init, depth_aligned = align_pose_depth_along_ray(
                    pnp_pose_cam=pose_cam,
                    front_cad_points_cam=front_points,
                    depth_image_m=depth_image_m,
                    robot_from_cam_tf=robot_from_cam_tf,
                )
                if depth_aligned:
                    err_aligned = _reprojection_errors_px(pose_init, valid_obj, valid_img, self._camera_matrix)
                    mean_aligned = float(np.mean(err_aligned))
                    if (mean_aligned - reproj_error_px) > MAX_RAY_ALIGN_REPROJ_INCREASE_PX:
                        pose_init = pose_cam
                        depth_aligned = False
                    else:
                        err_init = err_aligned
                        reproj_error_px = mean_aligned

                front_points_init = front_points + (pose_init[:3, 3] - pose_cam[:3, 3])
                piece_depth_points = extract_piece_depth_points(
                    depth_image_m=depth_image_m,
                    box_xyxy_px=detection.box_xyxy_px,
                    cad_points_cam=front_points_init,
                    robot_from_cam_tf=robot_from_cam_tf,
                )
                pose_icp, icp_used = refine_pose_point_to_plane_icp(
                    measured_points_cam=piece_depth_points,
                    initial_pose_cam=pose_init,
                    target_points_cam=front_points_init,
                    target_normals_cam=front_normals,
                )

                # Rejette l'ICP s'il fait sortir la pièce de ses points clés 2D.
                if icp_used:
                    err_icp = _reprojection_errors_px(pose_icp, valid_obj, valid_img, self._camera_matrix)
                    mean_icp = float(np.mean(err_icp))
                    center_jump = float(err_icp[0] - err_init[0]) if has_center else 0.0
                    if (mean_icp - reproj_error_px) > ICP_MAX_REPROJ_INCREASE_PX or center_jump > ICP_MAX_CENTER_SHIFT_PX:
                        pose_icp = pose_init
                        icp_used = False
                    else:
                        reproj_error_px = mean_icp

                pose_cam = pose_icp
                depth_confirmed = icp_used or depth_aligned

            estimated_poses.append(
                EstimatedPiecePose6D(
                    class_id=detection.class_id,
                    position_cam_m=pose_cam[:3, 3],
                    rotation_cam=pose_cam[:3, :3],
                    reliability=compute_pose_reliability(detection.confidence, reproj_error_px, depth_confirmed),
                )
            )

        return estimated_poses
