"""Boucle complète de perception pour l'agent RL.

Ce script calcul à chaque pas de décision de l'agent, le vecteur d'observation à partir des 
images de la caméra RealSense D435i. 

La classe `PerceptionPipeline` détecte les pièces avec YOLO, estime leur pose 6D et leur 
fiabilité par SQPnP puis recalage ICP sur la profondeur, converti le tout dans la base 
du robot en maintenant la continuité des symétries et un lissage adaptatif (filtre One Euro), 
repère les obstacles imprévus dans le nuage de points et remplit les tableaux envoyés à l'agent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from configs.camera import (
    CAMERA_FPS,
    CAMERA_HEIGHT_PX,
    CAMERA_SERIAL_NUMBER,
    CAMERA_WIDTH_PX,
)
from configs.paths import DEFAULT_EXTRINSIC_PATH
from configs.pieces import (
    PIECES_BY_ID,
    PIECE_SLOT_COUNT,
    PIECE_SLOT_DIM,
    PIECE_SLOTS_PER_CLASS,
    canonicalize_piece_pose,
)
from perception.calibration import (
    camera_to_robot_frame,
    ensure_positive_scalar_quaternion,
)
from perception.detector import DetectedPiece2D, PieceKeypointDetector
from perception.obstacles import detect_obstacle_slots
from perception.pose_estimator import LocalizedPieceInBase, Pose6DEstimator

# Images ignorées à l'ouverture de la caméra pour laisser l'exposition auto se stabiliser.
CAMERA_WARMUP_FRAMES = 30
# Délai maximal d'attente au démarrage d'une trame RealSense (en ms).
FRAME_WAIT_TIMEOUT_MS = 1000
# Mode anti-scintillement 50 Hz du capteur couleur RealSense (valeur SDK 1 = 50 Hz).
COLOR_POWER_LINE_FREQUENCY_50HZ = 1.0
# Rayon de correspondance (en m) pour retrouver la même pièce d'une trame à la suivante.
TRACKING_MATCH_RADIUS_M = 0.080

# Réglages du filtre One Euro sur la pose 6D : lissage fort à l'arrêt, faible retard en mouvement.
POSE_FILTER_MIN_CUTOFF_HZ = 0.3
POSE_FILTER_D_CUTOFF_HZ = 0.5
POSE_FILTER_BETA_POS = 30.0
POSE_FILTER_BETA_ROT = 2.0
POSE_FILTER_MAX_GAP_S = 0.5


@dataclass(frozen=True)
class PerceptionStepOutput:
    """Résultat complet du pipline de perception envoyé à l'agent RL."""

    piece_slots: np.ndarray
    obstacle_slots: np.ndarray
    flattened_vision_input: np.ndarray
    localized_pieces: list[LocalizedPieceInBase]
    elapsed_ms: float
    detections_2d: tuple[DetectedPiece2D, ...] = ()


class RealSenseAlignedStream:
    """Gère le flux couleur + profondeur alignée de la caméra RealSense D435i."""

    def __init__(self) -> None:
        self._pipeline = None
        self._align = None
        self._depth_temporal_filter = None
        self._depth_scale_m = 0.0

    def start(self) -> None:
        """Ouvre la caméra, active le filtre anti-scintillement 50 Hz, aligne la profondeur et stabilise l'exposition."""
        try:
            import pyrealsense2 as rs
        except ImportError as exc:
            # Sous Docker, charge libusb globalement depuis libusb_package si pyrealsense2 ne le trouve pas.
            try:
                import ctypes
                import libusb_package
            except ImportError:
                raise exc from None
            lib_path = libusb_package.get_library_path()
            if lib_path is None:
                raise exc from None
            ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            import pyrealsense2 as rs

        self._pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(CAMERA_SERIAL_NUMBER)
        config.enable_stream(rs.stream.color, CAMERA_WIDTH_PX, CAMERA_HEIGHT_PX, rs.format.bgr8, CAMERA_FPS)
        config.enable_stream(rs.stream.depth, CAMERA_WIDTH_PX, CAMERA_HEIGHT_PX, rs.format.z16, CAMERA_FPS)
        pipeline_profile = self._pipeline.start(config)
        device = pipeline_profile.get_device()
        self._depth_scale_m = float(device.first_depth_sensor().get_depth_scale())

        # Réduit le scintillement dû à l'éclairage 50 Hz sur le flux RGB à 60 Hz.
        color_sensor = device.first_color_sensor()
        if color_sensor.supports(rs.option.power_line_frequency):
            color_sensor.set_option(rs.option.power_line_frequency, COLOR_POWER_LINE_FREQUENCY_50HZ)

        self._align = rs.align(rs.stream.color)
        self._depth_temporal_filter = rs.temporal_filter()

        for _ in range(CAMERA_WARMUP_FRAMES):
            self.read_aligned_frames()

    def read_aligned_frames(self) -> tuple[np.ndarray, np.ndarray]:
        """Récupère une image couleur et une carte de profondeur synchronisées et alignées.

        Returns:
            Tuple `(image_bgr, profondeur_m)` avec l'image couleur `(H, W, 3)` en `uint8`
            et la carte de profondeur `(H, W)` en mètres (`float64`).

        Raises:
            RuntimeError: Si le flux n'est pas démarré ou si une des deux trames manque.
        """
        if self._pipeline is None or self._align is None:
            raise RuntimeError("Le flux RealSense n'est pas démarré.")

        frames = self._pipeline.wait_for_frames(timeout_ms=FRAME_WAIT_TIMEOUT_MS)
        aligned = self._align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Echec de la récupération des images de la caméra.")
        depth_frame = self._depth_temporal_filter.process(depth_frame)

        color_image = np.asanyarray(color_frame.get_data()).copy()
        depth_image_m = np.asanyarray(depth_frame.get_data()).astype(np.float64) * self._depth_scale_m
        return color_image, depth_image_m

    def stop(self) -> None:
        """Ferme proprement le flux de la caméra."""
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
            self._align = None
            self._depth_temporal_filter = None


def format_piece_slots(pieces: list[LocalizedPieceInBase]) -> np.ndarray:
    """Remplit le tableau envoyé à l'agent RL.

    Chaque classe dispose de `PIECE_SLOTS_PER_CLASS` cases réservées (0-1 support, 2-3 bracket,
    4-5 pin, 6-7 washer), triées par coordonnée X croissante à l'intérieur de chaque classe.
    Si une pièce disparaît (occlusion), sa case passe à zéro sans décaler les autres classes.
    Chaque ligne contient `[présence, x, y, z, qx, qy, qz, qw, fiabilité]`.

    Args:
        pieces: Liste des pièces localisées dans la base du robot.

    Returns:
        Tableau `float64` de forme `(PIECE_SLOT_COUNT, PIECE_SLOT_DIM)`.
    """
    slots = np.zeros((PIECE_SLOT_COUNT, PIECE_SLOT_DIM), dtype=np.float64)
    by_class: dict[int, list[LocalizedPieceInBase]] = {}
    for piece in pieces:
        by_class.setdefault(piece.class_id, []).append(piece)

    for class_id, class_pieces in by_class.items():
        ordered = sorted(class_pieces, key=lambda item: float(item.position_base_m[0]))
        base_idx = class_id * PIECE_SLOTS_PER_CLASS
        for offset, piece in enumerate(ordered[:PIECE_SLOTS_PER_CLASS]):
            slot_idx = base_idx + offset
            slots[slot_idx, 0] = 1.0
            slots[slot_idx, 1:4] = piece.position_base_m
            slots[slot_idx, 4:8] = piece.quat_xyzw_base
            slots[slot_idx, 8] = piece.reliability

    return slots


@dataclass
class _TrackedPieceState:
    """Dernière pose connue d'une pièce en base robot et dérivées du filtre One Euro."""

    class_id: int
    position_base_m: np.ndarray
    rotation_base: np.ndarray
    pos_velocity_mps: np.ndarray
    rot_velocity_radps: np.ndarray
    timestamp_s: float


def _one_euro_alpha(cutoff_hz: float, dt_s: float) -> float:
    """Calcule le facteur de lissage du filtre One Euro pour une fréquence de coupure et un pas de temps donnés."""
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


def _smooth_pose_one_euro(
    prev: _TrackedPieceState,
    pos_base_m: np.ndarray,
    rot_base: np.ndarray,
    timestamp_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Lisse la position et l'orientation 6D par filtre One Euro.

    La fréquence de coupure reste basse quand la pièce est immobile (atténuation forte du
    tremblement) et augmente proportionnellement à la vitesse pour limitér le retard.

    Args:
        prev: État mémorisé de la même pièce à la trame précédente.
        pos_base_m: Nouvelle position mesurée `(3,)` en mètres dans la base du robot.
        rot_base: Nouvelle matrice de rotation mesurée `(3, 3)` dans la base du robot.
        timestamp_s: Horodatage courant en secondes (`time.perf_counter()`).

    Returns:
        Tuple `(position_lissee, rotation_lissee, vitesse_pos, vitesse_rot)`.
    """
    dt_s = max(timestamp_s - prev.timestamp_s, 1e-6)
    alpha_d = _one_euro_alpha(POSE_FILTER_D_CUTOFF_HZ, dt_s)

    # Lissage adaptatif de la position (m) selon la norme de la vitesse filtrée.
    raw_pos_vel = (pos_base_m - prev.position_base_m) / dt_s
    pos_vel = alpha_d * raw_pos_vel + (1.0 - alpha_d) * prev.pos_velocity_mps
    pos_cutoff = POSE_FILTER_MIN_CUTOFF_HZ + POSE_FILTER_BETA_POS * float(np.linalg.norm(pos_vel))
    alpha_pos = _one_euro_alpha(pos_cutoff, dt_s)
    filtered_pos = alpha_pos * pos_base_m + (1.0 - alpha_pos) * prev.position_base_m

    # Lissage adaptatif de l'orientation par interpolation géodésique (SLERP) sur SO(3).
    prev_rot = Rotation.from_matrix(prev.rotation_base)
    new_rot = Rotation.from_matrix(rot_base)
    delta_rotvec = (prev_rot.inv() * new_rot).as_rotvec()
    raw_rot_vel = delta_rotvec / dt_s
    rot_vel = alpha_d * raw_rot_vel + (1.0 - alpha_d) * prev.rot_velocity_radps
    rot_cutoff = POSE_FILTER_MIN_CUTOFF_HZ + POSE_FILTER_BETA_ROT * float(np.linalg.norm(rot_vel))
    alpha_rot = _one_euro_alpha(rot_cutoff, dt_s)
    filtered_rot = (prev_rot * Rotation.from_rotvec(alpha_rot * delta_rotvec)).as_matrix()

    return filtered_pos, filtered_rot, pos_vel, rot_vel


class PerceptionPipeline:

    def __init__(
        self,
        yolo_weights_path: str | Path,
        extrinsic_path: Path = DEFAULT_EXTRINSIC_PATH,
        device: int | str = 0,
        enable_pose_filtering: bool = True,
    ) -> None:
        """Initialise YOLO, l'estimateur de pose 6D et la calibration caméra-robot.

        Args:
            yolo_weights_path: Chemin vers les poids YOLO26-Pose (`.pt` ou moteur TensorRT `.engine`).
            extrinsic_path: Fichier `.npy` contenant la matrice 4x4 caméra vers base du robot.
            device: Périphérique d'inférence YOLO (indice GPU CUDA ou `"cpu"`).
            enable_pose_filtering: Si True, applique le filtre temporel One Euro sur les poses 6D.
        """
        self.robot_from_cam_tf = np.load(str(extrinsic_path)).astype(np.float64).reshape(4, 4)
        self._detector = PieceKeypointDetector(weights_path=yolo_weights_path, device=device)
        self._pose_estimator = Pose6DEstimator()
        self._enable_pose_filtering = enable_pose_filtering
        self._previous_poses_base: list[_TrackedPieceState] = []

    def set_pose_filtering(self, enabled: bool) -> None:
        """Active ou désactive le filtre temporel One Euro en réinitialisant les vitesses mémorisées.

        Args:
            enabled: Vrai pour lisser les poses 6D entre trames, faux pour renvoyer les mesures brutes.
        """
        self._enable_pose_filtering = enabled
        for state in self._previous_poses_base:
            state.pos_velocity_mps.fill(0.0)
            state.rot_velocity_radps.fill(0.0)

    def step_perception(
        self,
        color_image: np.ndarray,
        depth_image_m: np.ndarray,
        arm_joint_positions_base_m: np.ndarray | None = None,
    ) -> PerceptionStepOutput:
        """Exécute tout le pipeline de perception et renvoie le tableau RL.

        Args:
            color_image: Image couleur BGR `(H, W, 3)` en `uint8`.
            depth_image_m: Carte de profondeur alignée `(H, W)` en mètres.
            arm_joint_positions_base_m: Positions `(N, 3)` en mètres des articulations et pinces des
                bras dans la base du robot, pour ne pas confondre les bras avec des obstacles.

        Returns:
            Résultat complet contenant les cases pièce et obstacle, le tableau pour
            l'agent, la liste des pièces localisées, la durée et les détections 2D brutes.
        """
        start_time = time.perf_counter()
        # Eviter qu'une ancienne pièce disparue ne soit réassociée à une nouvelle pièce apparue au même endroit plus tard.
        self._previous_poses_base = [
            state for state in self._previous_poses_base if (start_time - state.timestamp_s) <= POSE_FILTER_MAX_GAP_S
        ]

        detections_2d = self._detector.detect_pieces(color_image)
        poses_cam = self._pose_estimator.estimate_poses(
            detections=detections_2d,
            depth_image_m=depth_image_m,
            robot_from_cam_tf=self.robot_from_cam_tf,
        )

        localized_pieces: list[LocalizedPieceInBase] = []
        used_prev_indices: set[int] = set()
        for pose_cam in poses_cam:
            pos_base, rot_base = camera_to_robot_frame(
                pose_cam.position_cam_m, pose_cam.rotation_cam, self.robot_from_cam_tf
            )
            # Retrouve la pièce à la trame précédente pour choisir la symétrie la plus proche dans le temps.
            prev_idx, prev_state = self._find_previous_state(pose_cam.class_id, pos_base, used_prev_indices)
            pos_base, rot_base = canonicalize_piece_pose(
                pos_base,
                rot_base,
                PIECES_BY_ID[pose_cam.class_id],
                reference_rotation=prev_state.rotation_base if prev_state is not None else None,
            )

            if self._enable_pose_filtering and prev_state is not None:
                pos_base, rot_base, pos_vel, rot_vel = _smooth_pose_one_euro(
                    prev=prev_state,
                    pos_base_m=pos_base,
                    rot_base=rot_base,
                    timestamp_s=start_time,
                )
            else:
                pos_vel = np.zeros(3, dtype=np.float64)
                rot_vel = np.zeros(3, dtype=np.float64)

            quat_base = ensure_positive_scalar_quaternion(Rotation.from_matrix(rot_base).as_quat())
            localized_pieces.append(
                LocalizedPieceInBase(
                    class_id=pose_cam.class_id,
                    position_base_m=pos_base,
                    quat_xyzw_base=quat_base,
                    reliability=pose_cam.reliability,
                )
            )

            # Mémorise l'état pour conserver la continuité des symétries et du filtre à la trame suivante.
            entry = _TrackedPieceState(
                class_id=pose_cam.class_id,
                position_base_m=pos_base,
                rotation_base=rot_base,
                pos_velocity_mps=pos_vel,
                rot_velocity_radps=rot_vel,
                timestamp_s=start_time,
            )
            if prev_idx is not None:
                self._previous_poses_base[prev_idx] = entry
                used_prev_indices.add(prev_idx)
            else:
                self._previous_poses_base.append(entry)
                used_prev_indices.add(len(self._previous_poses_base) - 1)

        obstacle_slots = detect_obstacle_slots(
            depth_image_m=depth_image_m,
            robot_from_cam_tf=self.robot_from_cam_tf,
            arm_joint_positions_base_m=arm_joint_positions_base_m,
            known_pieces_base=localized_pieces,
        )

        piece_slots = format_piece_slots(localized_pieces)
        flattened = np.concatenate((piece_slots.reshape(-1), obstacle_slots.reshape(-1)))

        return PerceptionStepOutput(
            piece_slots=piece_slots,
            obstacle_slots=obstacle_slots,
            flattened_vision_input=flattened,
            localized_pieces=localized_pieces,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
            detections_2d=tuple(detections_2d),
        )

    def _find_previous_state(
        self,
        class_id: int,
        pos_base_m: np.ndarray,
        excluded_indices: set[int],
    ) -> tuple[int | None, _TrackedPieceState | None]:
        """Retrouve l'état mémorisé de la même pièce à la trame précédente.

        Cherche dans l'historique la pièce de même classe la plus proche sous
        `TRACKING_MATCH_RADIUS_M` encore non associée sur la trame courante.
        """
        best_idx, best_state, best_dist = None, None, TRACKING_MATCH_RADIUS_M
        for idx, state in enumerate(self._previous_poses_base):
            if idx in excluded_indices or state.class_id != class_id:
                continue
            dist = float(np.linalg.norm(pos_base_m - state.position_base_m))
            if dist < best_dist:
                best_idx, best_dist, best_state = idx, dist, state
        return best_idx, best_state
