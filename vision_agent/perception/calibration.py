"""Calibration de la caméra (mire ChArUco) et passage du repère caméra au repère du robot.

La mire ChArUco (damier de mire ArUco) sert à mesurer précisément où se trouve
la caméra par rapport à la table ou à la base du robot (`T_robot_cam`, matrice 4x4).
Une fois cette matrice enregistrée, le pipeline de perception l'utilise à chaque image pour
exprimer les poses des pièces et les nuages de points 3D dans la base du YuMi.
"""

from __future__ import annotations

import cv2
import numpy as np

from configs.camera import color_intrinsic_matrix

# Mire ChArUco imprimée du projet (`assets/calibrx-charuco-150x210mm.pdf`).
CHARUCO_SQUARES = (5, 7)
CHARUCO_SQUARE_LENGTH_M = 0.030
CHARUCO_MARKER_LENGTH_M = 0.022
CHARUCO_DICT = cv2.aruco.DICT_5X5_100
MIN_CHARUCO_CORNERS = 6


def ensure_positive_scalar_quaternion(quat_xyzw: np.ndarray) -> np.ndarray:
    """Force la composante `w` du quaternion `(x, y, z, w)` à être positive.

    Un quaternion `q` et `-q` représentent exactement la même rotation : fixer `w >= 0`
    évite que l'agent RL reçoive deux écritures opposées pour une même orientation.

    Args:
        quat_xyzw: Quaternion d'entrée `(x, y, z, w)`, forme `(4,)`.

    Returns:
        Copie du quaternion de forme `(4,)` avec `w >= 0`.
    """
    return -quat_xyzw if quat_xyzw[3] < 0.0 else quat_xyzw.copy()


def camera_to_robot_frame(
    pos_cam: np.ndarray,
    rotation_cam: np.ndarray,
    robot_from_cam_tf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Passe la pose 6D d'une pièce du repère caméra vers la base du robot.

    Args:
        pos_cam: Position `(3,)` de la pièce dans le repère caméra, en mètres.
        rotation_cam: Matrice de rotation `(3, 3)` de la pièce dans le repère caméra.
        robot_from_cam_tf: Matrice de transformation homogène `(4, 4)` caméra vers robot.

    Returns:
        Tuple `(position_m, rotation_robot)` de formes `(3,)` et `(3, 3)` dans la base du robot.
    """
    rot_calib = robot_from_cam_tf[:3, :3]
    pos_robot = rot_calib @ pos_cam + robot_from_cam_tf[:3, 3]
    rot_robot = rot_calib @ rotation_cam
    return pos_robot, rot_robot


def detect_charuco_pose_in_camera(color_image: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Repère la mire ChArUco dans l'image et calcule sa pose 4x4 dans le repère caméra.

    L'origine est placée au centre du damier, avec `+X` vers la droite, `+Y` vers le haut
    de la feuille et `+Z` sortant de la feuille vers la caméra.

    Args:
        color_image: Image couleur (format OpenCV BGR ou niveaux de gris).

    Returns:
        Tuple `(T_cam_board, nombre_de_coins, erreur_reprojection_px)` avec `T_cam_board` de
        forme `(4, 4)` en mètres et l'erreur moyenne de reprojection en pixels.

    Raises:
        RuntimeError: Si trop peu de coins sont détectés ou si le calcul PnP échoue.
    """
    camera_matrix = color_intrinsic_matrix()
    dictionary = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT)
    board = cv2.aruco.CharucoBoard(CHARUCO_SQUARES, CHARUCO_SQUARE_LENGTH_M, CHARUCO_MARKER_LENGTH_M, dictionary)
    charuco_corners, charuco_ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(color_image)
    if charuco_ids is None or len(charuco_ids) < MIN_CHARUCO_CORNERS:
        found = 0 if charuco_ids is None else len(charuco_ids)
        raise RuntimeError(f"Mire ChArUco insuffisamment détectée ({found} coins trouvés, {MIN_CHARUCO_CORNERS} minimum).")

    obj_pts, img_pts = board.matchImagePoints(charuco_corners, charuco_ids)
    # OpenCV place l'origine en haut à gauche avec +Y vers le bas : on recentre au milieu du damier
    # et on retourne Y pour obtenir un repère droit dont +Z sort de la feuille vers la caméra.
    obj_centered = obj_pts.reshape(-1, 3).astype(np.float64).copy()
    obj_centered[:, 0] -= 0.5 * CHARUCO_SQUARES[0] * CHARUCO_SQUARE_LENGTH_M
    obj_centered[:, 1] = 0.5 * CHARUCO_SQUARES[1] * CHARUCO_SQUARE_LENGTH_M - obj_centered[:, 1]

    # IPPE est adapté aux cibles planes comme une feuille imprimée : on évalue ses deux
    # solutions et on garde celle qui fait face à la caméra avec la plus faible reprojection.
    num_solutions, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        obj_centered, img_pts, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE
    )
    if num_solutions <= 0:
        raise RuntimeError("Échec du calcul PnP sur la mire ChArUco.")

    best_pose: tuple[np.ndarray, np.ndarray, float] | None = None
    for rvec_cand, tvec_cand in zip(rvecs, tvecs):
        rot_cand, _ = cv2.Rodrigues(rvec_cand)
        t_cand = np.asarray(tvec_cand, dtype=np.float64).reshape(3)
        if t_cand[2] <= 0.0 or float(np.dot(rot_cand[:, 2], -t_cand)) <= 0.0:
            continue
        proj, _ = cv2.projectPoints(obj_centered, rvec_cand, tvec_cand, camera_matrix, None)
        err_px = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts.reshape(-1, 2), axis=1).mean())
        if best_pose is None or err_px < best_pose[2]:
            best_pose = (rot_cand, t_cand, err_px)

    if best_pose is None:
        raise RuntimeError("Aucune solution PnP valide orientée vers la caméra pour la mire ChArUco.")

    rot, t_cam, reproj_px = best_pose
    cam_from_board_tf = np.eye(4, dtype=np.float64)
    cam_from_board_tf[:3, :3] = rot
    cam_from_board_tf[:3, 3] = t_cam
    return cam_from_board_tf, int(len(charuco_ids)), reproj_px


def table_from_camera_using_board_plane(cam_from_board_tf: np.ndarray) -> np.ndarray:
    """Construit un repère cam to table sans robot à partir du plan de la mire.

    Utile pour tester la perception sans le robot : le plan `Z = 0` coïncide avec la table,
    l'origine `(0, 0, 0)` est posée à la verticale sous la caméra, `+Z` pointe vers le haut
    et `+X` suit la direction horizontale vers laquelle la caméra est orienté.

    Args:
        cam_from_board_tf: Pose `(4, 4)` de la mire dans le repère caméra, en mètres.

    Returns:
        Matrice `(4, 4)` `T_table_cam` permettant de passer du repère caméra au repère table.
    """
    z_up = cam_from_board_tf[:3, 2]
    z_up = z_up / np.linalg.norm(z_up)

    # Projette la direction de visée de la caméra (+Z cam) sur le plan de la table pour obtenir +X.
    cam_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_fwd = cam_fwd - float(np.dot(cam_fwd, z_up)) * z_up
    x_fwd /= np.linalg.norm(x_fwd)
    y_left = np.cross(z_up, x_fwd)
    y_left /= np.linalg.norm(y_left)

    table_from_cam_tf = np.eye(4, dtype=np.float64)
    table_from_cam_tf[:3, :3] = np.vstack((x_fwd, y_left, z_up))
    # La hauteur de la caméra au-dessus de la table est la projection sur +Z du vecteur mire -> caméra.
    table_from_cam_tf[:3, 3] = np.array([0.0, 0.0, float(np.dot(z_up, -cam_from_board_tf[:3, 3]))], dtype=np.float64)
    return table_from_cam_tf
