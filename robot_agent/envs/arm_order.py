"""Réception et traitement des ordres des deux bras.

À chaque décision (10 Hz), l'agent fournit 14 valeurs dans [-1, 1], soit 7 par bras
(gauche puis droit) : déplacement relatif (dx, dy, dz), rotation incrémentale en vecteur
d'axe-angle (drx, dry, drz) dans la base du robot, et ouverture cible de la pince.

Les incréments de mouvement sont lissés par un filtre passe-bas puis cumulés sur une cible
cartésienne glissante propre à chaque bras (bornée dans sa boîte de travail et limitée en
avance par rapport à la pose mesurée pour éviter toute dérive en contact). Ce fonctionnement
supprime les à-coups au démarrage et changement brusque de direction malgré
le retard de 40 ms et la précommande vitesse (k_ff = 1,15) du contrôleur EGM réel.
"""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_angle_axis, quat_mul

from configs.yumi import (
    EGM_DELAY_STEPS_RANGE,
    GRIPPER_CENTER_OFFSET_M,
    GRIPPER_STROKE_M,
    LEFT_ARM_JOINTS,
    LEFT_GRIPPER_BODY,
    LEFT_GRIPPER_JOINTS,
    LEFT_WORKSPACE_MAX_M,
    LEFT_WORKSPACE_MIN_M,
    RIGHT_ARM_JOINTS,
    RIGHT_GRIPPER_BODY,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_WORKSPACE_MAX_M,
    RIGHT_WORKSPACE_MIN_M,
    apply_gravity_compensation,
)
from envs.egm import EgmController
from envs.gripper import GripperCommand
from envs.posture import aim_arm, center_pose, make_ik, pose_gap
from envs.trajectory import MIN_CARTESIAN_SPEED, JointCommand

# Structure du vecteur d'action d'un bras : déplacement (3), rotation axe-angle (3)
MOTION_DIM = 6
OPENING_INDEX = MOTION_DIM
ARM_ORDER_DIM = MOTION_DIM + 1 # Ouverture de la pince (1).
ORDER_DIM = 2 * ARM_ORDER_DIM  # Gauche puis droit (14 valeurs).

# Norme minimale d'une rotation incrémentale (rad) en dessous de laquelle elle est traitée comme nulle.
MIN_ROTATION_NORM = 1e-8
# Seuils sous lesquels la cible cartésienne d'un bras est jugée inchangée (évite de relancer l'IK).
TARGET_POS_ATOL_M = 1e-5
TARGET_QUAT_ATOL = 1e-5
# Réglages internes de la génération de trajectoire et de l'IK sur cible proche.
MAX_CARTESIAN_SPEED_M_S = 0.15
SEGMENT_DURATION_S = 0.20
MAX_TARGET_LEAD_M = 0.04  # Avance max de la cible glissante devant la pince mesurée (m).
IK_ATTEMPTS = 4  # Itérations max d'IK.


class ArmOrderAction(ActionTerm):
    """Traitement du vecteur d'actions des deux bras et de leurs pinces.

    Chaque bras possède sa boîte de travail, sa cible glissante, sa courbe (`JointCommand`),
    son modèle EGM (`EgmController`), sa pince (`GripperCommand`) et son contrôleur IK (`make_ik`).
    """

    cfg: "ArmOrderActionCfg"

    def __init__(self, cfg: "ArmOrderActionCfg", env):
        super().__init__(cfg, env)
        self._left_ids, self._left_body = _arm(env, LEFT_ARM_JOINTS, LEFT_GRIPPER_BODY)
        self._right_ids, self._right_body = _arm(env, RIGHT_ARM_JOINTS, RIGHT_GRIPPER_BODY)
        self._arm_ids = self._left_ids + self._right_ids
        self._left_gripper_ids = _joint_ids(env, LEFT_GRIPPER_JOINTS)
        self._right_gripper_ids = _joint_ids(env, RIGHT_GRIPPER_JOINTS)

        self._left = _curve(self._asset, self._left_ids)
        self._right = _curve(self._asset, self._right_ids)
        self._left_egm = _egm(self._asset, self._left_ids, self._env.physics_dt, cfg.randomize_dynamics)
        self._right_egm = _egm(self._asset, self._right_ids, self._env.physics_dt, cfg.randomize_dynamics)
        self._left_gripper = GripperCommand(
            self._gripper_measured(self._left_gripper_ids), dt=self._env.physics_dt, randomize=cfg.randomize_dynamics
        )
        self._right_gripper = GripperCommand(
            self._gripper_measured(self._right_gripper_ids), dt=self._env.physics_dt, randomize=cfg.randomize_dynamics
        )
        self._left_ik, self._left_command = make_ik(self.num_envs, self.device)
        self._right_ik, self._right_command = make_ik(self.num_envs, self.device)

        self._left_min = torch.tensor(LEFT_WORKSPACE_MIN_M, device=self.device)
        self._left_max = torch.tensor(LEFT_WORKSPACE_MAX_M, device=self.device)
        self._right_min = torch.tensor(RIGHT_WORKSPACE_MIN_M, device=self.device)
        self._right_max = torch.tensor(RIGHT_WORKSPACE_MAX_M, device=self.device)

        self._time = torch.zeros((self.num_envs, 1), device=self.device)
        self._raw = torch.zeros((self.num_envs, ORDER_DIM), device=self.device)
        self._processed = torch.zeros((self.num_envs, ORDER_DIM), device=self.device)
        self._left_missed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._right_missed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Cible cartésienne glissante de chaque bras (mètres et quaternion xyzw dans la base).
        self._left_target_pos, self._left_target_quat = center_pose(self._asset, self._left_body)
        self._right_target_pos, self._right_target_quat = center_pose(self._asset, self._right_body)

    @property
    def action_dim(self) -> int:
        """Nombre de valeurs dans le vecteur d'action."""
        return ORDER_DIM

    @property
    def raw_actions(self) -> torch.Tensor:
        """Dernier vecteur d'action reçu dans [-1, 1]."""
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        """Incréments lissés (m, rad) et courses de pince (m), forme (num_envs, 14)."""
        return self._processed

    @property
    def target_missed(self) -> torch.Tensor:
        """Masque d'échec IK du dernier ordre, forme (num_envs, 2) : colonne 0 gauche, colonne 1 droite."""
        return torch.stack((self._left_missed, self._right_missed), dim=-1)

    def observed_opening(self, side: str) -> torch.Tensor:
        """Ouverture observée d'une pince en mètres (moyenne des deux doigts, retardée et quantifiée).

        Args:
            side: "left" ou "right".

        Returns:
            Tensor (num_envs, 1), en mètres.
        """
        if side == "left":
            return self._left_gripper.observed_opening
        if side == "right":
            return self._right_gripper.observed_opening
        raise ValueError(f"Côté de pince inconnu : {side}")

    def target_pose(self, side: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Cible cartésienne glissante d'un bras dans la base du robot (position m, quaternion xyzw)."""
        if side == "left":
            return self._left_target_pos, self._left_target_quat
        if side == "right":
            return self._right_target_pos, self._right_target_quat

    def process_actions(self, actions: torch.Tensor):
        """Reçoit et traite les vecteurs d'action des deux bras (toutes les 100 ms),
        fait avancer les cibles glissantes et met à jour les courbes.


        Args:
            actions: Vecteur d'actions dans [-1, 1], forme (num_envs, ORDER_DIM).
        """
        self._raw = actions.clone()
        scaled = self._scale_actions(actions)

        # Lissage passe-bas sur les incréments de mouvement (les pinces ont déjà leur propre rampe).
        alpha = self.cfg.action_smoothing
        for start in (0, ARM_ORDER_DIM):
            end = start + MOTION_DIM
            self._processed[:, start:end] = alpha * scaled[:, start:end] + (1.0 - alpha) * self._processed[:, start:end]
            self._processed[:, start + OPENING_INDEX] = scaled[:, start + OPENING_INDEX]

        self._left_gripper.set_target(self._processed[:, OPENING_INDEX])
        self._right_gripper.set_target(self._processed[:, ARM_ORDER_DIM + OPENING_INDEX])

        left_measured = self._asset.data.joint_pos.torch[:, self._left_ids]
        right_measured = self._asset.data.joint_pos.torch[:, self._right_ids]
        left_off = self._left.off_command(self._time, left_measured, self._left_egm.positions)
        right_off = self._right.off_command(self._time, right_measured, self._right_egm.positions)

        self._sync_on_contact(
            left_off, self._left_egm, self._left_ids, self._left_body, self._left_target_pos, self._left_target_quat, 0
        )
        self._sync_on_contact(
            right_off,
            self._right_egm,
            self._right_ids,
            self._right_body,
            self._right_target_pos,
            self._right_target_quat,
            ARM_ORDER_DIM,
        )

        self._send(
            left_off,
            self._left,
            self._left_ids,
            self._left_body,
            self._left_ik,
            self._left_command,
            self._left_min,
            self._left_max,
            self._left_target_pos,
            self._left_target_quat,
            0,
            self._left_egm.positions,
        )
        self._send(
            right_off,
            self._right,
            self._right_ids,
            self._right_body,
            self._right_ik,
            self._right_command,
            self._right_min,
            self._right_max,
            self._right_target_pos,
            self._right_target_quat,
            ARM_ORDER_DIM,
            self._right_egm.positions,
        )

    def apply_actions(self):
        """Applique les consignes EGM, les pinces et la compensation de gravité au pas de 4 ms."""
        left_position, left_velocity = self._left_egm.step(*self._left.command_at(self._time))
        right_position, right_velocity = self._right_egm.step(*self._right.command_at(self._time))
        self._asset.actuators.target_command.set_position_index(value=left_position, joint_ids=self._left_ids)
        self._asset.actuators.target_command.set_velocity_index(value=left_velocity, joint_ids=self._left_ids)
        self._asset.actuators.target_command.set_position_index(value=right_position, joint_ids=self._right_ids)
        self._asset.actuators.target_command.set_velocity_index(value=right_velocity, joint_ids=self._right_ids)
        self._command_gripper(
            self._left_gripper_ids, self._left_gripper.step(self._gripper_measured(self._left_gripper_ids))
        )
        self._command_gripper(
            self._right_gripper_ids, self._right_gripper.step(self._gripper_measured(self._right_gripper_ids))
        )
        apply_gravity_compensation(self._asset, self._arm_ids)
        self._time += self._env.physics_dt

    def reset(self, env_ids=None) -> None:
        """Réinitialise l'horloge, les cibles glissantes, les courbes, l'EGM et les pinces."""
        ids = _ids(env_ids, self.num_envs, self.device)
        self._time[ids] = 0.0
        self._left_missed[ids] = False
        self._right_missed[ids] = False

        joints = self._asset.data.joint_pos.torch
        left_joints = joints[ids][:, self._left_ids]
        right_joints = joints[ids][:, self._right_ids]
        self._left.reset(ids, left_joints)
        self._right.reset(ids, right_joints)

        base_delay = None
        if self.cfg.randomize_dynamics:
            base_delay = torch.randint(
                EGM_DELAY_STEPS_RANGE[0], EGM_DELAY_STEPS_RANGE[1] + 1, (ids.shape[0],), device=self.device
            )
        self._left_egm.reset(ids, left_joints, base_delay)
        self._right_egm.reset(ids, right_joints, base_delay)

        left_open = self._gripper_measured(self._left_gripper_ids)[ids]
        right_open = self._gripper_measured(self._right_gripper_ids)[ids]
        self._left_gripper.reset(ids, left_open)
        self._right_gripper.reset(ids, right_open)

        left_pos, left_quat = center_pose(self._asset, self._left_body, ids)
        right_pos, right_quat = center_pose(self._asset, self._right_body, ids)
        self._left_target_pos[ids] = left_pos
        self._left_target_quat[ids] = left_quat
        self._right_target_pos[ids] = right_pos
        self._right_target_quat[ids] = right_quat

        self._raw[ids] = 0.0
        self._processed[ids] = 0.0
        self._raw[ids, OPENING_INDEX] = 2.0 * left_open / GRIPPER_STROKE_M - 1.0
        self._raw[ids, ARM_ORDER_DIM + OPENING_INDEX] = 2.0 * right_open / GRIPPER_STROKE_M - 1.0
        self._processed[ids, OPENING_INDEX] = left_open
        self._processed[ids, ARM_ORDER_DIM + OPENING_INDEX] = right_open

    def _sync_on_contact(
        self,
        off_mask: torch.Tensor,
        egm: EgmController,
        joint_ids: list[int],
        body_index: int,
        target_pos: torch.Tensor,
        target_quat: torch.Tensor,
        start: int,
    ) -> None:
        """Réadapte l'EGM, la cible glissante et l'état du filtre sur la pose mesurée après un contact."""
        off_ids = off_mask.nonzero(as_tuple=False).reshape(-1)
        if off_ids.numel() == 0:
            return
        measured_pos = self._asset.data.joint_pos.torch[off_ids][:, joint_ids]
        measured_vel = self._asset.data.joint_vel.torch[off_ids][:, joint_ids]
        egm.sync(off_ids, measured_pos, measured_vel)
        cur_pos, cur_quat = center_pose(self._asset, body_index, off_ids)
        target_pos[off_ids] = cur_pos
        target_quat[off_ids] = cur_quat
        self._processed[off_ids, start : start + MOTION_DIM] = 0.0

    def _scale_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Convertit les actions dans [-1, 1] en incréments (m, rad) et ouvertures de pince (m).

        La translation et la rotation sont bornées par leur norme pour garder la même
        vitesse maximale quelle que soit la direction 3D.
        """
        scaled = torch.empty_like(actions)
        for start in (0, ARM_ORDER_DIM):
            scaled[:, start : start + 3] = _bounded_vector(actions[:, start : start + 3], self.cfg.max_delta_pos_m)
            scaled[:, start + 3 : start + 6] = _bounded_vector(actions[:, start + 3 : start + 6], self.cfg.max_delta_rot_rad)
            opening = actions[:, start + OPENING_INDEX].clamp(-1.0, 1.0)
            scaled[:, start + OPENING_INDEX] = 0.5 * (opening + 1.0) * GRIPPER_STROKE_M
        return scaled

    def _gripper_measured(self, joint_ids: list[int]) -> torch.Tensor:
        """Moyenne mesurée des deux doigts d'une pince en mètres.

        La pince réelle a un seul encodeur commun aux deux doigts.
        Prendre la moyenne supprime l'asymétrie si un doigt touche un obstacle avant l'autre.
        """
        return self._asset.data.joint_pos.torch[:, joint_ids].mean(dim=-1)

    def _command_gripper(self, joint_ids: list[int], opening: torch.Tensor) -> None:
        target = opening.reshape(-1, 1).expand(-1, len(joint_ids)).contiguous()
        self._asset.actuators.target_command.set_position_index(value=target, joint_ids=joint_ids)

    def _send(
        self,
        force_mask: torch.Tensor,
        curve: JointCommand,
        joint_ids: list[int],
        body_index: int,
        ik,
        command: torch.Tensor,
        workspace_min: torch.Tensor,
        workspace_max: torch.Tensor,
        target_pos: torch.Tensor,
        target_quat: torch.Tensor,
        start: int,
        expected_positions: torch.Tensor,
    ) -> None:
        """Avance la cible glissante, limite son avance sur la pose mesurée, puis résout l'IK si besoin."""
        cur_pos, cur_quat = center_pose(self._asset, body_index)
        delta_pos = self._processed[:, start : start + 3]
        delta_rot = self._processed[:, start + 3 : start + 6]

        # Cumule le delta sur la cible glissante, puis empêche une dérive excessive en cas de contact léger.
        proposed_pos = target_pos + delta_pos
        lead = proposed_pos - cur_pos
        lead_norm = torch.linalg.norm(lead, dim=-1, keepdim=True)
        proposed_pos = cur_pos + lead * (MAX_TARGET_LEAD_M / lead_norm.clamp_min(MAX_TARGET_LEAD_M))
        new_pos = torch.clamp(proposed_pos, min=workspace_min, max=workspace_max)
        new_quat = quat_mul(_delta_quat(delta_rot), target_quat)

        pos_changed = (new_pos - target_pos).abs().amax(dim=-1) > TARGET_POS_ATOL_M
        quat_changed = (new_quat - target_quat).abs().amax(dim=-1) > TARGET_QUAT_ATOL
        changed = force_mask | pos_changed | quat_changed

        target_pos[:] = new_pos
        target_quat[:] = new_quat

        ids = changed.nonzero(as_tuple=False).reshape(-1)
        if ids.numel() == 0:
            return

        position_gap, orientation_gap = pose_gap(cur_pos[ids], cur_quat[ids], new_pos[ids], new_quat[ids])
        distance = torch.hypot(position_gap, GRIPPER_CENTER_OFFSET_M[2] * orientation_gap)
        speed = (distance / SEGMENT_DURATION_S).clamp(MIN_CARTESIAN_SPEED, MAX_CARTESIAN_SPEED_M_S)

        posture, reached = aim_arm(
            self._asset,
            body_index,
            joint_ids,
            new_pos[ids],
            new_quat[ids],
            ids,
            ik,
            command,
            max_attempts=IK_ATTEMPTS,
        )
        missed = self._left_missed if start == 0 else self._right_missed
        missed[ids] = ~reached
        curve.update_target(
            self._time[ids],
            posture,
            distance,
            speed,
            ids,
            actual_positions=self._asset.data.joint_pos.torch[ids][:, joint_ids],
            actual_velocities=self._asset.data.joint_vel.torch[ids][:, joint_ids],
            expected_positions=expected_positions[ids],
        )


@configclass
class ArmOrderActionCfg(ActionTermCfg):
    class_type: type = ArmOrderAction
    asset_name: str = "robot"
    # Incréments max par décision de 0,1 s (soit 150 mm/s et 150 deg/s en régime établi).
    max_delta_pos_m: float = 0.015
    max_delta_rot_rad: float = 0.26
    action_smoothing: float = 0.70  # Coefficient du filtre passe-bas sur les incréments.
    randomize_dynamics: bool = True  # Randomisation par épisode des paramètres EGM et pinces.


def _bounded_vector(vec: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Projette un vecteur 3D sur la boule unité puis le met à l'échelle `max_norm`."""
    norm = torch.linalg.norm(vec, dim=-1, keepdim=True)
    return vec * (max_norm / norm.clamp_min(1.0))


def _delta_quat(rot_vec: torch.Tensor) -> torch.Tensor:
    """Convertit un vecteur de rotation axe-angle (rad) en quaternion unitaire (x, y, z, w)."""
    angle = torch.linalg.norm(rot_vec, dim=-1)
    axis = rot_vec / angle.clamp_min(MIN_ROTATION_NORM).unsqueeze(-1)
    # Un axe arbitraire associé à un angle nul produit exactement le quaternion identité (0, 0, 0, 1).
    fallback = rot_vec.new_tensor((0.0, 0.0, 1.0))
    axis = torch.where((angle >= MIN_ROTATION_NORM).unsqueeze(-1), axis, fallback)
    return quat_from_angle_axis(angle, axis)


def _arm(env, joint_names: list[str], body_name: str) -> tuple[list[int], int]:
    """Indices des axes du bras et de la base de la pince (ordre cinématique préservé)."""
    arm = SceneEntityCfg("robot", joint_names=joint_names, body_names=[body_name], preserve_order=True)
    arm.resolve(env.scene)
    return [int(index) for index in arm.joint_ids], int(arm.body_ids[0])


def _joint_ids(env, joint_names: list[str]) -> list[int]:
    joints = SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True)
    joints.resolve(env.scene)
    return [int(index) for index in joints.joint_ids]


def _curve(robot, joint_ids: list[int]) -> JointCommand:
    joints = robot.data.joint_pos.torch[:, joint_ids].clone()
    limits = robot.data.joint_vel_limits.torch[:, joint_ids]
    return JointCommand(joints, limits)


def _egm(robot, joint_ids: list[int], dt: float, randomize: bool) -> EgmController:
    joints = robot.data.joint_pos.torch[:, joint_ids].clone()
    pos_limits = robot.data.soft_joint_pos_limits.torch[:, joint_ids]
    vel_limits = robot.data.joint_vel_limits.torch[:, joint_ids]
    return EgmController(joints, pos_limits, vel_limits, dt=dt, randomize=randomize)


def _ids(env_ids, count: int, device) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(count, device=device)
    if isinstance(env_ids, slice):
        return torch.arange(count, device=device)[env_ids]
    return env_ids.to(device=device, dtype=torch.long).reshape(-1)
