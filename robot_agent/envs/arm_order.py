"""Réception et traitement des ordres des deux bras.

Ce fichier reçoit les ordres des deux bras, calcule les angles moteurs permettant d'atteindre le point,
puis crée la courbe de mouvement qui y mène.
Chaque bras a son ordre : le centre de la pince visé, son orientation, la vitesse et l'ouverture.

Quand le point, l'orientation ou la vitesse d'un bras change, posture.py calcule la cinématique inverse,
puis trajectory.py crée la courbe de mouvement qui y mène.
À chaque pas de 4 ms, egm.py filtre cette courbe avec la dynamique mesurée du contrôleur IRC5
(retard pur, gain proportionnel, précommande vitesse et filtre passe-bas).
L'ouverture des pinces est gérée par gripper.py.
Si l'IK rate la cible, on récupère la posture la plus proche trouvée.
"""

import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from configs.yumi import (
    EGM_DELAY_STEPS_RANGE,
    GRIPPER_CENTER_OFFSET_M,
    GRIPPER_STROKE_M,
    LEFT_ARM_JOINTS,
    LEFT_GRIPPER_BODY,
    LEFT_GRIPPER_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_GRIPPER_BODY,
    RIGHT_GRIPPER_JOINTS,
    apply_gravity_compensation,
)
from envs.egm import EgmController
from envs.gripper import GripperCommand
from envs.posture import aim_arm, center_pose, make_ik, pose_gap
from envs.trajectory import MIN_CARTESIAN_SPEED, JointCommand

# Partie du vecteur d'action qui déplace le bras : point (3), quaternion (4), vitesse du centre (1).
# Un changement de l'un d'entre eux relance la cinématique inverse.
MOTION_DIM = 8
# Dernier nombre du vecteur d'action d'un bras : course d'un doigt, en mètres.
# 0 ferme la pince, 0,025 m écarte chaque doigt de 25 mm. L'espace entre les doigts vaut le double.
OPENING_INDEX = MOTION_DIM
ARM_ORDER_DIM = MOTION_DIM + 1
# Les deux bras sont dans le même vecteur d'action: le gauche d'abord, le droit ensuite.
ORDER_DIM = 2 * ARM_ORDER_DIM
# Un quaternion de norme inférieure à cette valeur est traité comme nul.
MIN_QUATERNION_NORM = 1e-8
# Écart en dessous duquel deux ordres sont le même. Évite de relancer l'IK pour un bruit d'arrondi.
ACTION_CHANGE_ATOL = 1e-5
# Boîte de travail de l'IK, en mètres (x, y, z).
# Elle ne sert que si normalize_actions est vrai, pour convertir une sortie de l'agent entre -1 et 1.
# La zone réelle va environ de (-0,56, -0,82, -0,25) à (0,84, 0,82, 1,18) m, tronquée pour simplifier l'apprentissage.
WORKSPACE_MIN_M = (0.00, -0.70, 0.01)
WORKSPACE_MAX_M = (0.84, 0.70, 0.55)


class ArmOrderAction(ActionTerm):
    """Réception et traitement des ordres des deux bras.

    Chaque bras a sa courbe (`JointCommand`), son contrôleur EGM (`EgmController`),
    sa pince (`GripperCommand`) et son contrôleur IK (`make_ik`).
    Les courbes, l'EGM et les pinces se mettent à jour à chaque pas de 4 ms.
    Si l'ordre d'un bras n'a pas changé, il garde sa courbe.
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
        # Horloge de l'épisode, une par environnement, remise à 0 au reset. Les courbes sont lues sur cette horloge.
        self._time = torch.zeros((self.num_envs, 1), device=self.device)
        # Dernier vecteur d'action reçu, et le même vecteur d'action converti en mètres, quaternion et m/s.
        self._raw = torch.zeros((self.num_envs, ORDER_DIM), device=self.device)
        self._processed = torch.zeros((self.num_envs, ORDER_DIM), device=self.device)
        self._workspace_min = torch.tensor(WORKSPACE_MIN_M, device=self.device)
        self._workspace_max = torch.tensor(WORKSPACE_MAX_M, device=self.device)
        # Vrai après un reset : le premier ordre de l'épisode est pris même s'il est identique au dernier.
        self._fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        # Vrai si le dernier ordre recalculé de ce bras a raté la cible. La récompense le lira plus tard.
        self._left_missed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._right_missed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    @property
    def action_dim(self) -> int:
        """Nombre de valeurs dans le vecteur d'action."""
        return ORDER_DIM

    @property
    def raw_actions(self) -> torch.Tensor:
        """Dernier ordre reçu de l'agent."""
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        """Vecteur d'action converti en mètres, quaternion normé, m/s, course de pince en mètres."""
        return self._processed

    @property
    def target_missed(self) -> torch.Tensor:
        """Vrai si le dernier ordre recalculé de ce bras n'a pas atteint la cible.

        La courbe va donc au plus proche possible mais ne l'atteindra pas.

        Returns:
            Masque de forme (environnements, 2). Colonne 0 : bras gauche. Colonne 1 : bras droit.
        """
        return torch.stack((self._left_missed, self._right_missed), dim=-1)

    def observed_opening(self, side: str) -> torch.Tensor:
        """Ouverture observée d'une pince en mètres (moyenne des deux doigts, retardée et quantifiée).

        Args:
            side: "left" ou "right".

        Returns:
            Tensor (environnements, 1), en mètres.
        """
        if side == "left":
            return self._left_gripper.observed_opening
        if side == "right":
            return self._right_gripper.observed_opening
        raise ValueError(f"Côté de pince inconnu : {side}")

    def process_actions(self, actions: torch.Tensor):
        """Reçoit et traite les vecteurs d'action des deux bras (toutes les 100 ms).

        Un bras n'est recalculé (IK puis courbe) que si sa cible, son orientation ou sa vitesse a changé,
        ou si le bras mesuré a quitté la position attendue par le contrôleur EGM (contact, obstacle).
        L'ouverture des pinces est confiée à `GripperCommand` et appliquée à chaque pas de physique.

        Args:
            actions: Vecteurs d'action de tous les environnements, forme (environnements, ORDER_DIM).
        """
        scaled = self._scale_actions(actions)
        left_measured = self._asset.data.joint_pos.torch[:, self._left_ids]
        right_measured = self._asset.data.joint_pos.torch[:, self._right_ids]
        left_off = self._left.off_command(self._time, left_measured, self._left_egm.positions)
        right_off = self._right.off_command(self._time, right_measured, self._right_egm.positions)
        left_changed = self._motion_changed(scaled, 0) | left_off
        right_changed = self._motion_changed(scaled, ARM_ORDER_DIM) | right_off
        self._raw = actions.clone()
        self._processed = scaled
        self._fresh[left_changed | right_changed] = False
        self._left_gripper.set_target(self._processed[:, OPENING_INDEX])
        self._right_gripper.set_target(self._processed[:, ARM_ORDER_DIM + OPENING_INDEX])

        left_off_ids = left_off.nonzero(as_tuple=False).reshape(-1)
        right_off_ids = right_off.nonzero(as_tuple=False).reshape(-1)
        self._left_egm.sync(
            left_off_ids, left_measured[left_off_ids], self._asset.data.joint_vel.torch[left_off_ids][:, self._left_ids]
        )
        self._right_egm.sync(
            right_off_ids,
            right_measured[right_off_ids],
            self._asset.data.joint_vel.torch[right_off_ids][:, self._right_ids],
        )
        self._send(
            left_changed.nonzero(as_tuple=False).reshape(-1),
            self._left,
            self._left_ids,
            self._left_body,
            self._left_ik,
            self._left_command,
            self._processed,
            0,
            self._left_egm.positions,
        )
        self._send(
            right_changed.nonzero(as_tuple=False).reshape(-1),
            self._right,
            self._right_ids,
            self._right_body,
            self._right_ik,
            self._right_command,
            self._processed,
            ARM_ORDER_DIM,
            self._right_egm.positions,
        )

    def apply_actions(self):
        """Applique les angles, les vitesses et l'ouverture des pinces pour ce pas de physique (4 ms).

        La courbe fournit la consigne 250 Hz (`q_cmd`, `speedRef`) que `EgmController` filtre
        avant de l'envoyer à PhysX. La compensation de poids est appliquée aux bras (configs/yumi.py),
        puis un pas de physique est ajouté à l'horloge.
        """
        left_position, left_velocity = self._left_egm.step(*self._left.command_at(self._time))
        right_position, right_velocity = self._right_egm.step(*self._right.command_at(self._time))
        self._asset.actuators.target_command.set_position_index(value=left_position, joint_ids=self._left_ids)
        self._asset.actuators.target_command.set_velocity_index(value=left_velocity, joint_ids=self._left_ids)
        self._asset.actuators.target_command.set_position_index(value=right_position, joint_ids=self._right_ids)
        self._asset.actuators.target_command.set_velocity_index(value=right_velocity, joint_ids=self._right_ids)
        self._command_gripper(self._left_gripper_ids, self._left_gripper.step(self._gripper_measured(self._left_gripper_ids)))
        self._command_gripper(
            self._right_gripper_ids, self._right_gripper.step(self._gripper_measured(self._right_gripper_ids))
        )
        apply_gravity_compensation(self._asset, self._arm_ids)
        self._time += self._env.physics_dt

    def reset(self, env_ids=None) -> None:
        """Remet à zéro l'horloge et réinitialise les courbes, l'EGM et les pinces.

        Chaque bras prend sa posture de départ, à l'arrêt. Un retard EGM de base est choisi aléatoirement
        pour chaque environnement et partagé entre les deux bras (plus un léger décalage inter-bras).

        Args:
            env_ids: Ids des environnements. Tous si absent.
        """
        ids = _ids(env_ids, self.num_envs, self.device)
        self._time[ids] = 0
        self._fresh[ids] = True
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
        self._raw[ids, OPENING_INDEX] = left_open
        self._raw[ids, ARM_ORDER_DIM + OPENING_INDEX] = right_open
        self._processed[ids, OPENING_INDEX] = left_open
        self._processed[ids, ARM_ORDER_DIM + OPENING_INDEX] = right_open

    def _motion_changed(self, actions: torch.Tensor, start: int) -> torch.Tensor:
        """Vrai si la cible, l'orientation ou la vitesse de ce bras diffère de l'ordre précédent.

        La comparaison ignore un écart inférieur à ACTION_CHANGE_ATOL. 
        Le premier vecteur d'action reçu après un reset est pris même si les valeurs sont identiques.

        Args:
            actions: Vecteurs d'action de tous les environnements.
            start: Indice du premier nombre de ce bras dans le vecteur d'action.

        Returns:
            Masque booléen, un booléen par environnement.
        """
        end = start + MOTION_DIM
        same = torch.isclose(actions[:, start:end], self._processed[:, start:end], atol=ACTION_CHANGE_ATOL, rtol=0.0)
        return self._fresh | ~torch.all(same, dim=-1)

    def _scale_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Convertit le vecteur d'action de l'agent en mètres, en quaternion normé, en m/s et en course de pince.

        Si `normalize_actions` est faux, le vecteur d'action est déjà fourni en mètres, quaternion normé, m/s et course de pince : 
        la vitesse est seulement bornée, et la course de la pince aussi. S'il est vrai, 
        chaque valeur entre -1 et 1 est redimensionnée dans l'espace de travail, la vitesse et la course de la pince.

        Args:
            actions: Vecteur d'action de l'agent, forme (environnements, ORDER_DIM).

        Returns:
            Vecteur d'action converti en mètres, quaternion normé, m/s, course de pince en mètres, même forme.
        """
        scaled = actions.clone()
        max_speed = self.cfg.max_cartesian_speed
        for start in (0, ARM_ORDER_DIM):
            scaled[:, start + 3 : start + 7] = _unit_quaternion(scaled[:, start + 3 : start + 7])
            if self.cfg.normalize_actions:
                # -1 et 1 deviennent les deux extrémités de l'espace de travail. Pour la vitesse, -1 est le min, 1 le max.
                position = scaled[:, start : start + 3].clamp(-1.0, 1.0)
                scaled[:, start : start + 3] = self._workspace_min + 0.5 * (position + 1.0) * (
                    self._workspace_max - self._workspace_min
                )
                speed = scaled[:, start + 7].clamp(-1.0, 1.0)
                scaled[:, start + 7] = MIN_CARTESIAN_SPEED + 0.5 * (speed + 1.0) * (max_speed - MIN_CARTESIAN_SPEED)
                opening = scaled[:, start + 8].clamp(-1.0, 1.0)
                scaled[:, start + 8] = 0.5 * (opening + 1.0) * GRIPPER_STROKE_M
            else:
                scaled[:, start + 7] = scaled[:, start + 7].abs().clamp(MIN_CARTESIAN_SPEED, max_speed)
                scaled[:, start + 8] = scaled[:, start + 8].clamp(0.0, GRIPPER_STROKE_M)
        return scaled

    def _gripper_measured(self, joint_ids: list[int]) -> torch.Tensor:
        """Moyenne mesurée des deux doigts d'une pince en mètres.

        La pince réelle a un seul encodeur commun aux deux doigts.
        Prendre la moyenne supprime l'asymétrie si un doigt touche un obstacle avant l'autre.
        """
        return self._asset.data.joint_pos.torch[:, joint_ids].mean(dim=-1)

    def _command_gripper(self, joint_ids: list[int], opening: torch.Tensor) -> None:
        """Envoie la même course aux deux doigts d'une pince.

        Args:
            joint_ids: Indices des deux doigts.
            opening: Course tenue en mètres, une valeur par environnement.
        """
        target = opening.reshape(-1, 1).expand(-1, len(joint_ids)).contiguous()
        self._asset.actuators.target_command.set_position_index(value=target, joint_ids=joint_ids)

    def _send(
        self,
        ids: torch.Tensor,
        curve: JointCommand,
        joint_ids: list[int],
        body_index: int,
        ik,
        command: torch.Tensor,
        actions: torch.Tensor,
        start: int,
        expected_positions: torch.Tensor | None = None,
    ):
        """Lance l'ordre d'un bras : IK vers le point, puis nouvelle courbe.

        Si l'IK rate la cible, `target_missed` passe à vrai et la posture la plus proche est envoyée.

        Args:
            ids: Ids des environnements.
            curve: Courbe du bras.
            joint_ids: Indices des axes du bras.
            body_index: Indice de la base de la pince.
            ik: Contrôleur de ce bras, déjà créé par `make_ik`, une ligne par environnement.
            command: Tableau des cibles. Cet ordre est écrit au début, les autres lignes restent vides.
            actions: Ordres de tous les environnements.
            start: Indice de la première valeur de ce bras dans le vecteur d'action.
            expected_positions: Position attendue du contrôleur EGM en rad, ou None.
        """
        if ids.numel() == 0:
            return
        point = actions[ids, start : start + 3]
        orientation = actions[ids, start + 3 : start + 7]
        position, current_orientation = center_pose(self._asset, body_index, ids)
        position_gap, orientation_gap = pose_gap(position, current_orientation, point, orientation)
        # Distance équivalente : translation du centre et arc de la rotation.
        distance = torch.hypot(position_gap, GRIPPER_CENTER_OFFSET_M[2] * orientation_gap)
        posture, reached = aim_arm(self._asset, body_index, joint_ids, point, orientation, ids, ik, command)
        missed = self._left_missed if start == 0 else self._right_missed
        missed[ids] = ~reached
        expected = None if expected_positions is None else expected_positions[ids]
        curve.update_target(
            self._time[ids],
            posture,
            distance,
            actions[ids, start + 7],
            ids,
            actual_positions=self._asset.data.joint_pos.torch[ids][:, joint_ids],
            actual_velocities=self._asset.data.joint_vel.torch[ids][:, joint_ids],
            expected_positions=expected,
        )


@configclass
class ArmOrderActionCfg(ActionTermCfg):
    class_type: type = ArmOrderAction
    asset_name: str = "robot"
    # Faux : le vecteur d'action est reçu en mètres, quaternion et m/s. Vrai : une sortie entre -1 et 1 convertie.
    normalize_actions: bool = False
    # Vitesse cartésienne maximale du centre des pinces, en m/s.
    max_cartesian_speed: float = 0.15
    # Active la randomisation par épisode des paramètres EGM et pinces.
    randomize_dynamics: bool = True


def _arm(env, joint_names: list[str], body_name: str) -> tuple[list[int], int]:
    """Indices des axes du bras et de la base de la pince.

    `preserve_order=True` garde l'ordre de la liste (celui du port UDP) et non l'ordre du modèle.

    Args:
        env: Environnement
        joint_names: Noms des axes du bras.
        body_name: Nom de la base de la pince.
    """
    arm = SceneEntityCfg("robot", joint_names=joint_names, body_names=[body_name], preserve_order=True)
    arm.resolve(env.scene)
    return [int(index) for index in arm.joint_ids], int(arm.body_ids[0])


def _joint_ids(env, joint_names: list[str]) -> list[int]:
    joints = SceneEntityCfg("robot", joint_names=joint_names, preserve_order=True)
    joints.resolve(env.scene)
    return [int(index) for index in joints.joint_ids]


def _curve(robot, joint_ids: list[int]) -> JointCommand:
    """Crée la courbe de mouvement d'un bras pour atteindre la posture souhaitée.

    Voir envs/trajectory.py pour la définition de la courbe.

    Args:
        robot: Robot simulé.
        joint_ids: Indices des axes du bras.
    """
    joints = robot.data.joint_pos.torch[:, joint_ids].clone()
    limits = robot.data.joint_vel_limits.torch[:, joint_ids]
    return JointCommand(joints, limits)


def _egm(robot, joint_ids: list[int], dt: float, randomize: bool) -> EgmController:
    """Crée le modèle EGM d'un bras (voir envs/egm.py).

    Args:
        robot: Robot simulé.
        joint_ids: Indices des axes du bras.
        dt: Pas de physique en secondes.
        randomize: Si vrai, choisi aléatoirement les paramètres EGM à chaque reset.
    """
    joints = robot.data.joint_pos.torch[:, joint_ids].clone()
    pos_limits = robot.data.soft_joint_pos_limits.torch[:, joint_ids]
    vel_limits = robot.data.joint_vel_limits.torch[:, joint_ids]
    return EgmController(joints, pos_limits, vel_limits, dt=dt, randomize=randomize)


def _ids(env_ids, count: int, device) -> torch.Tensor:
    """Indices des environnements, quelle que soit la forme que donne Isaac Lab.

    Args:
        env_ids: None, tranche ou tenseur d'indices.
        count: Nombre total d'environnements.
        device: cuda ou CPU
    """
    if env_ids is None:
        return torch.arange(count, device=device)
    if isinstance(env_ids, slice):
        return torch.arange(count, device=device)[env_ids]
    return env_ids.to(device=device, dtype=torch.long).reshape(-1)


def _unit_quaternion(orientation: torch.Tensor) -> torch.Tensor:
    """Normalise le quaternion du vecteur d'action.

    Un quaternion nul ou presque nul devient l'identité (0, 0, 0, 1) pour éviter une erreur.

    Args:
        orientation: Quaternion (x, y, z, w), une ligne par environnement choisi.

    Returns:
        Quaternion de norme 1, même forme que l'entrée.
    """
    length = torch.linalg.norm(orientation, dim=-1, keepdim=True)
    usable = length >= MIN_QUATERNION_NORM
    normalized = orientation / length.clamp_min(MIN_QUATERNION_NORM)
    identity = torch.zeros_like(orientation)
    # Un quaternion nul est traité comme l'identité (0, 0, 0, 1).
    identity[..., 3] = 1.0
    return torch.where(usable, normalized, identity)
