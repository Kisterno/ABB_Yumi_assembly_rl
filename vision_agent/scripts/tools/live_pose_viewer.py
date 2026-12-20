"""Visualisation en direct des modèles CAO 3D projetés sur le flux de la RealSense D435i.

Ce script fait tourner toute la chaîne de perception (`PerceptionPipeline` : YOLO, SQPnP,
ICP puis passage dans la base du robot) sur le flux vidéo couleur/profondeur en direct,
puis reprojette chaque fichier STL par-dessus.
Il permet de vérifier à l'oeil nu, que les modèles 3D détecte fidèlement les pièces réelles 
sans décalage ni retournement.

Raccourcis clavier dans la fenêtre :
    Espace      : mettre en pause / reprendre
    v           : afficher / masquer les modèles 3D STL
    + / -       : régler la transparence des modèles 3D
    a           : afficher / masquer les axes 3D locaux et les coordonnées (X, Y, Z) en base robot
    k           : afficher / masquer les points clés 2D prédits par YOLO
    o           : afficher / masquer les obstacles détectés (sphères rouges)
    d           : basculer entre caméra couleur (RGB) et carte de profondeur
    f           : activer / désactiver le filtre One Euro sur la pose 6D
    q ou Échap  : quitter
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import color_intrinsic_matrix
from configs.paths import DEFAULT_EXTRINSIC_PATH, DEFAULT_WEIGHTS_PATH
from configs.pieces import PIECE_BOX_EDGES, PIECES_BY_ID
from perception.detector import DetectedPiece2D
from perception.pipeline import (
    PerceptionPipeline,
    PerceptionStepOutput,
    RealSenseAlignedStream,
)
from perception.pose_estimator import LocalizedPieceInBase, MIN_KEYPOINT_CONFIDENCE

WINDOW_NAME = "Test perception"

# Couleurs d'affichage BGR distinctes par classe.
CLASS_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    0: (255, 210, 0),    # support : cyan
    1: (0, 165, 255),    # bracket : orange
    2: (255, 70, 220),   # pin     : magenta
    3: (70, 235, 90),    # washer  : vert
}
# Paramètres d'affichage : transparence initiale des STL, longueur des axes locaux (m),
# profondeur minimale projetable (m) et plage d'affichage couleur de la carte de profondeur (m).
DEFAULT_ALPHA = 0.45
AXIS_LENGTH_M = 0.04
MIN_PROJECTION_DEPTH_M = 0.05
DEPTH_VIS_MIN_M = 0.15
DEPTH_VIS_MAX_M = 1.00
OBSTACLE_COLOR_BGR = (40, 40, 255)
CENTER_KEYPOINT_COLOR_BGR = (0, 0, 255)


@dataclass(frozen=True)
class CadMesh:
    """Maillage STL prêt pour la projection rapide dans OpenCV."""

    vertices_m: np.ndarray
    triangles: np.ndarray
    triangle_normals: np.ndarray


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Poids YOLO-Pose ou moteur TensorRT.")
    parser.add_argument("--extrinsics", type=Path, default=DEFAULT_EXTRINSIC_PATH, help="Fichier .npy T_robot_cam.")
    parser.add_argument("--device", type=str, default="0", help="GPU ('0') ou 'cpu'.")
    return parser.parse_args()


def load_cad_meshes() -> dict[int, CadMesh]:
    """Charge en mémoire les 4 fichiers STL.

    Returns:
        Dictionnaire associant chaque identifiant de classe à son `CadMesh`.
    """
    meshes: dict[int, CadMesh] = {}
    for class_id, piece in PIECES_BY_ID.items():
        mesh = o3d.io.read_triangle_mesh(str(piece.cad_path))
        mesh.compute_triangle_normals()
        meshes[class_id] = CadMesh(
            vertices_m=np.asarray(mesh.vertices, dtype=np.float64),
            triangles=np.asarray(mesh.triangles, dtype=np.int32),
            triangle_normals=np.asarray(mesh.triangle_normals, dtype=np.float64),
        )
    return meshes


def base_pose_to_camera(
    piece: LocalizedPieceInBase,
    cam_from_robot_tf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convertit une pose pièce de la base robot vers le repère optique caméra.

    Passer par la pose finale en base robot puis revenir dans le repère caméra permet de
    vérifier visuellement toute la chaîne de calcul, calibration extrinsèque comprise.

    Args:
        piece: Pièce localisée en sortie de `PerceptionPipeline`.
        cam_from_robot_tf: Matrice 4x4 inverse de `T_robot_cam`.

    Returns:
        Tuple `(rotation_cam, position_cam_m)` de formes `(3, 3)` et `(3,)`.
    """
    rot_base = Rotation.from_quat(piece.quat_xyzw_base).as_matrix()
    rot_cam_robot = cam_from_robot_tf[:3, :3]
    trans_cam_robot = cam_from_robot_tf[:3, 3]
    return rot_cam_robot @ rot_base, rot_cam_robot @ piece.position_base_m + trans_cam_robot


def project_points(points_cam_m: np.ndarray, camera_matrix: np.ndarray) -> np.ndarray:
    """Projette des points 3D exprimés en repère caméra sur le plan image en pixels.

    Args:
        points_cam_m: Points 3D en mètres dans le repère caméra, forme `(N, 3)`.
        camera_matrix: Matrice intrinsèque `(3, 3)` en pixels.

    Returns:
        Coordonnées pixels `(u, v)` arrondies en `int32`, forme `(N, 2)`.
    """
    projected = points_cam_m @ camera_matrix.T
    depth = np.maximum(projected[:, 2:3], MIN_PROJECTION_DEPTH_M)
    uv = np.clip(projected[:, :2] / depth, -10000.0, 10000.0)
    return np.rint(uv).astype(np.int32)


def draw_piece_mesh(
    canvas: np.ndarray,
    mesh: CadMesh,
    rotation_cam: np.ndarray,
    position_cam_m: np.ndarray,
    camera_matrix: np.ndarray,
    color_bgr: tuple[int, int, int],
) -> None:
    """Dessine le maillage STL projeté avec un ombrage simple par face sur l'image."""
    verts_cam = mesh.vertices_m @ rotation_cam.T + position_cam_m
    tri_depths = verts_cam[mesh.triangles, 2]
    valid_mask = np.all(tri_depths > MIN_PROJECTION_DEPTH_M, axis=1)
    if not np.any(valid_mask):
        return

    uv = project_points(verts_cam, camera_matrix)
    valid_tris = mesh.triangles[valid_mask]
    tri_pts = uv[valid_tris]

    # On trace du plus loin au plus proche pour respecter les occultations.
    order = np.argsort(-tri_depths[valid_mask].mean(axis=1))
    normals_cam_z = np.abs((mesh.triangle_normals[valid_mask] @ rotation_cam.T)[:, 2])
    base_color = np.asarray(color_bgr, dtype=np.float64)

    for idx in order:
        shade = 0.35 + 0.65 * normals_cam_z[idx]
        shaded_color = tuple((base_color * shade).astype(np.int32).tolist())
        cv2.fillConvexPoly(canvas, tri_pts[idx], shaded_color)


def draw_piece_axes_and_label(
    image: np.ndarray,
    piece: LocalizedPieceInBase,
    rotation_cam: np.ndarray,
    position_cam_m: np.ndarray,
    camera_matrix: np.ndarray,
) -> None:
    """Trace le repère local XYZ de la pièce et ses coordonnées (mm) dans la base robot."""
    axes_local = np.array(
        [
            [0.0, 0.0, 0.0],
            [AXIS_LENGTH_M, 0.0, 0.0],
            [0.0, AXIS_LENGTH_M, 0.0],
            [0.0, 0.0, AXIS_LENGTH_M],
        ],
        dtype=np.float64,
    )
    axes_cam = axes_local @ rotation_cam.T + position_cam_m
    if np.any(axes_cam[:, 2] <= MIN_PROJECTION_DEPTH_M):
        return

    pts = project_points(axes_cam, camera_matrix)
    origin = tuple(pts[0].tolist())
    # X rouge, Y vert, Z bleu (en convention BGR OpenCV).
    for endpoint, axis_color in zip(pts[1:], ((0, 0, 255), (0, 220, 0), (255, 80, 0))):
        cv2.line(image, origin, tuple(endpoint.tolist()), axis_color, 2, cv2.LINE_AA)

    pos_mm = piece.position_base_m * 1000.0
    label = f"{PIECES_BY_ID[piece.class_id].name} ({pos_mm[0]:.0f},{pos_mm[1]:.0f},{pos_mm[2]:.0f})mm {int(piece.reliability * 100)}%"
    text_pos = (max(6, origin[0] - 40), max(22, origin[1] - 10))
    cv2.putText(image, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def draw_yolo_keypoints(
    image: np.ndarray,
    detection: DetectedPiece2D,
    color_bgr: tuple[int, int, int],
) -> None:
    """Dessine les 9 points clés YOLO : les 8 sommets reliés par des traits fins et le centre d'une autre couleur."""
    pts = np.asarray(detection.keypoints_uv_px, dtype=np.float64)
    valid_mask = (
        ((np.abs(pts[:, 0]) > 1e-6) | (np.abs(pts[:, 1]) > 1e-6))
        & (detection.keypoints_confidence >= MIN_KEYPOINT_CONFIDENCE)
    )
    pts_int = np.rint(pts).astype(np.int32)

    for idx_a, idx_b in PIECE_BOX_EDGES:
        if valid_mask[idx_a] and valid_mask[idx_b]:
            cv2.line(image, tuple(pts_int[idx_a].tolist()), tuple(pts_int[idx_b].tolist()), color_bgr, 1, cv2.LINE_AA)

    for idx in range(1, len(pts_int)):
        if valid_mask[idx]:
            cv2.circle(image, tuple(pts_int[idx].tolist()), 3, color_bgr, -1, cv2.LINE_AA)

    if valid_mask[0]:
        center = tuple(pts_int[0].tolist())
        cv2.circle(image, center, 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, center, 4, CENTER_KEYPOINT_COLOR_BGR, -1, cv2.LINE_AA)


def colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """Convertit la carte de profondeur (en m) en image BGR colorée.

    Args:
        depth_m: Carte de profondeur `(H, W)` en mètres.

    Returns:
        Image BGR `(H, W, 3)` en `uint8` (noir pour les pixels invalides ou hors plage).
    """
    valid = (depth_m >= DEPTH_VIS_MIN_M) & (depth_m <= DEPTH_VIS_MAX_M) & np.isfinite(depth_m)
    safe_depth = np.where(valid, depth_m, DEPTH_VIS_MIN_M)
    norm = np.clip((safe_depth - DEPTH_VIS_MIN_M) / (DEPTH_VIS_MAX_M - DEPTH_VIS_MIN_M), 0.0, 1.0)
    colored = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def draw_obstacles(
    image: np.ndarray,
    obstacle_slots: np.ndarray,
    cam_from_robot_tf: np.ndarray,
    camera_matrix: np.ndarray,
) -> None:
    """Projette les sphères d'obstacles détectés sur l'image couleur ou profondeur.

    Args:
        image: Image BGR `(H, W, 3)` modifiée sur place.
        obstacle_slots: Tableau `(OBSTACLE_SLOT_COUNT, 5)` des obstacles en base robot.
        cam_from_robot_tf: Matrice `4x4` inverse de `T_robot_cam`.
        camera_matrix: Matrice intrinsèque `(3, 3)` en pixels.
    """
    rot_cam_robot = cam_from_robot_tf[:3, :3]
    trans_cam_robot = cam_from_robot_tf[:3, 3]
    overlay = image.copy()
    rendered: list[tuple[tuple[int, int], int, np.ndarray, float]] = []

    for slot in obstacle_slots:
        if slot[0] < 0.5:
            continue
        center_base_m = slot[1:4]
        radius_m = float(slot[4])
        center_cam_m = rot_cam_robot @ center_base_m + trans_cam_robot
        if center_cam_m[2] <= MIN_PROJECTION_DEPTH_M:
            continue

        center_px = tuple(project_points(center_cam_m.reshape(1, 3), camera_matrix)[0].tolist())
        radius_px = max(6, int(round(radius_m * camera_matrix[0, 0] / center_cam_m[2])))
        cv2.circle(overlay, center_px, radius_px, OBSTACLE_COLOR_BGR, -1, cv2.LINE_AA)
        rendered.append((center_px, radius_px, center_base_m, radius_m))

    if not rendered:
        return

    cv2.addWeighted(overlay, 0.25, image, 0.75, 0.0, dst=image)
    for center_px, radius_px, center_base_m, radius_m in rendered:
        cv2.circle(image, center_px, radius_px, OBSTACLE_COLOR_BGR, 2, cv2.LINE_AA)
        cv2.drawMarker(image, center_px, (255, 255, 255), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

        pos_mm = center_base_m * 1000.0
        label = f"OBST r={radius_m * 1000.0:.0f}mm ({pos_mm[0]:.0f},{pos_mm[1]:.0f},{pos_mm[2]:.0f})"
        text_pos = (max(6, center_px[0] - 50), max(56, center_px[1] - radius_px - 6))
        cv2.putText(image, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, label, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 140, 255), 1, cv2.LINE_AA)


def render_frame(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    output: PerceptionStepOutput,
    meshes: dict[int, CadMesh],
    cam_from_robot_tf: np.ndarray,
    camera_matrix: np.ndarray,
    show_models: bool,
    alpha: float,
    show_axes: bool,
    show_keypoints: bool,
    show_obstacles: bool,
    show_depth: bool,
    filter_enabled: bool,
    paused: bool,
) -> np.ndarray:
    """Compose l'image finale avec les modèles 3D, les axes, les obstacles et le bandeau d'état."""
    display = colorize_depth(depth_m) if show_depth else color_bgr.copy()

    # Trie les pièces de la plus éloignée à la plus proche pour dessiner les avant-plans par-dessus.
    poses_cam = [
        (piece, *base_pose_to_camera(piece, cam_from_robot_tf))
        for piece in output.localized_pieces
    ]
    poses_cam.sort(key=lambda item: float(item[2][2]), reverse=True)

    if show_models and poses_cam:
        overlay = display.copy()
        for piece, rot_cam, pos_cam in poses_cam:
            draw_piece_mesh(
                canvas=overlay,
                mesh=meshes[piece.class_id],
                rotation_cam=rot_cam,
                position_cam_m=pos_cam,
                camera_matrix=camera_matrix,
                color_bgr=CLASS_COLORS_BGR[piece.class_id],
            )
        cv2.addWeighted(overlay, alpha, display, 1.0 - alpha, 0.0, dst=display)

    if show_keypoints:
        for detection in output.detections_2d:
            draw_yolo_keypoints(
                image=display,
                detection=detection,
                color_bgr=CLASS_COLORS_BGR.get(detection.class_id, (255, 255, 255)),
            )

    if show_axes:
        for piece, rot_cam, pos_cam in poses_cam:
            draw_piece_axes_and_label(display, piece, rot_cam, pos_cam, camera_matrix)

    obstacle_count = int(np.sum(output.obstacle_slots[:, 0] >= 0.5))
    if show_obstacles:
        draw_obstacles(display, output.obstacle_slots, cam_from_robot_tf, camera_matrix)

    state = "PAUSE" if paused else "LIVE"
    mode = "STL OFF" if not show_models else f"STL {int(alpha * 100)}%"
    filt = "Filtre ON" if filter_enabled else "Filtre OFF"
    status = f"{state} | {output.elapsed_ms:.1f} ms | {len(poses_cam)} pieces | {obstacle_count} obst | {mode} | {filt}"
    controls = "[Espace] Pause [v] STL [+/-] Alpha [a] Axes [k] Kpts [o] Obst [d] RGB/Depth [f] Filtre [q] Quitter"

    cv2.rectangle(display, (0, 0), (display.shape[1], 44), (20, 20, 20), -1)
    status_color = (0, 200, 255) if paused else (80, 240, 80)
    cv2.putText(display, status, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 1, cv2.LINE_AA)
    cv2.putText(display, controls, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 200, 200), 1, cv2.LINE_AA)
    return display


def is_window_open(window_name: str) -> bool:
    try:
        return cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def main() -> None:
    args = parse_arguments()
    camera_matrix = color_intrinsic_matrix()
    meshes = load_cad_meshes()
    pipeline = PerceptionPipeline(
        yolo_weights_path=args.weights,
        extrinsic_path=args.extrinsics,
        device=args.device,
    )
    cam_from_robot_tf = np.linalg.inv(pipeline.robot_from_cam_tf)

    stream = RealSenseAlignedStream()
    stream.start()

    paused = False
    show_models = True
    show_axes = True
    show_keypoints = True
    show_obstacles = True
    show_depth = False
    filter_enabled = True
    alpha = DEFAULT_ALPHA
    last_color_bgr: np.ndarray | None = None
    last_depth_m: np.ndarray | None = None
    last_output: PerceptionStepOutput | None = None

    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        while True:
            if not paused or last_output is None:
                last_color_bgr, last_depth_m = stream.read_aligned_frames()
                last_output = pipeline.step_perception(
                    color_image=last_color_bgr,
                    depth_image_m=last_depth_m,
                )

            frame_vis = render_frame(
                color_bgr=last_color_bgr,
                depth_m=last_depth_m,
                output=last_output,
                meshes=meshes,
                cam_from_robot_tf=cam_from_robot_tf,
                camera_matrix=camera_matrix,
                show_models=show_models,
                alpha=alpha,
                show_axes=show_axes,
                show_keypoints=show_keypoints,
                show_obstacles=show_obstacles,
                show_depth=show_depth,
                filter_enabled=filter_enabled,
                paused=paused,
            )
            cv2.imshow(WINDOW_NAME, frame_vis)

            key = cv2.waitKey(30 if paused else 1) & 0xFF
            if key in (ord("q"), 27) or not is_window_open(WINDOW_NAME):
                break
            if key == ord(" "):
                paused = not paused
            elif key == ord("v"):
                show_models = not show_models
            elif key == ord("a"):
                show_axes = not show_axes
            elif key == ord("k"):
                show_keypoints = not show_keypoints
            elif key == ord("o"):
                show_obstacles = not show_obstacles
            elif key == ord("d"):
                show_depth = not show_depth
            elif key == ord("f"):
                filter_enabled = not filter_enabled
                pipeline.set_pose_filtering(filter_enabled)
            elif key in (ord("+"), ord("=")):
                alpha = min(1.0, round(alpha + 0.15, 2))
            elif key in (ord("-"), ord("_")):
                alpha = max(0.10, round(alpha - 0.15, 2))
    finally:
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
