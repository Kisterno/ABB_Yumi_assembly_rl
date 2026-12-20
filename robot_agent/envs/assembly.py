"""Environnement d'entraînement : deux bras YuMi qui suivent les ordres de l'agent.

Ce fichier assemble la scène, l'action, les observations et la fin d'épisode pour Isaac Lab
(ManagerBasedRLEnv), puis enregistre l'environnement sous le nom "Yumi-Arm-Order-vX".

État actuel : PROVISOIRE. Il n'y a pas encore de pièce, pas de récompense et pas d'obstacle.
Cet environnement sert à valider la chaîne complète : ordre de l'agent, IK, courbe, moteurs.
La pièce et les récompenses seront ajoutées une fois cette chaîne stable.
"""

import gymnasium as gym
import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs.mdp import joint_pos_rel, joint_vel_rel, reset_joints_by_offset, reset_scene_to_default, time_out
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from configs.yumi import (
    LEFT_ARM_JOINTS,
    LEFT_GRIPPER_BODY,
    LEFT_GRIPPER_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_GRIPPER_BODY,
    RIGHT_GRIPPER_JOINTS,
    load_articulation,
)
from envs.arm_order import ArmOrderActionCfg
from envs.posture import center_pose
from envs.trajectory import COMMAND_PERIOD_S

# L'agent décide toutes les 0,1 s (10 Hz).
AGENT_PERIOD_S = 0.1
# Le pas de physique est celui des moteurs (4 ms), donc il y a DECIMATION = 25 pas de physique par décision.
DECIMATION = round(AGENT_PERIOD_S / COMMAND_PERIOD_S)
# Durée d'un épisode, en secondes. Valeur de départ, à fixer quand la tâche d'assemblage existera.
EPISODE_S = 20.0
# Décalage des axes au reset, en radians.
START_OFFSET_RAD = 0.25


def center_in_base(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Position et orientation du centre de la pince, dans le repère de la base du robot.

    Args:
        env: Tensor des environnements (num_envs,).
        asset_cfg: Robot et base de la pince.

    Returns:
        Tensor (environnements, 7) : position x y z, puis quaternion x y z w.
    """
    robot = env.scene[asset_cfg.name]
    position, orientation = center_pose(robot, int(asset_cfg.body_ids[0]))
    return torch.cat((position, orientation), dim=-1)


def gripper_opening(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Ouverture réelle d'un doigt de la pince, en mètres.

    Les deux doigts reçoivent la même consigne.

    Args:
        env: Environnement
        asset_cfg: Robot et doigt de la pince.

    Returns:
        Tensor (environnements, 1), en mètres.
    """
    robot = env.scene[asset_cfg.name]
    joint_index = int(asset_cfg.joint_ids[0])
    return robot.data.joint_pos.torch[:, joint_index : joint_index + 1]


@configclass
class AssemblySceneCfg(InteractiveSceneCfg):
    """Scène : sol, un robot par environnement et une lumière.

    `num_envs` vaut 1 par défaut.
    `env_spacing` est la distance en mètres entre deux environnements.
    """

    num_envs: int = 1
    env_spacing: float = 3.0
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot = load_articulation("{ENV_REGEX_NS}/robot")
    # Lumière pour l'affichage seulement. Elle n'a aucun effet sur la physique.
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )


@configclass
class ActionsCfg:
    """Actions de l'agent : un vecteur pour les deux bras (voir arm_order.py).

    Il contient les coordonées de la cible, son orientation, la vitesse et l'ouverture de chaque pince.
    """

    order: ArmOrderActionCfg = ArmOrderActionCfg()


@configclass
class ObservationsCfg:
    """Paramètres que l'agent recoit.

    PROVISOIRE : les pièces, les obstacles et le reste de la tâche manquent encore.
    Pour l'instant l'agent reçoit le centre et l'ouverture de chaque pince, les angles et les vitesses des deux bras.
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """Groupe d'observations donné à l'agent : centre, ouverture, angles et vitesses des deux bras."""

        left_center = ObsTerm(
            func=center_in_base,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[LEFT_GRIPPER_BODY])},
        )
        right_center = ObsTerm(
            func=center_in_base,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[RIGHT_GRIPPER_BODY])},
        )
        left_opening = ObsTerm(
            func=gripper_opening,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[LEFT_GRIPPER_JOINTS[0]])},
        )
        right_opening = ObsTerm(
            func=gripper_opening,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[RIGHT_GRIPPER_JOINTS[0]])},
        )
        arm_joint_pos = ObsTerm(
            func=joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS, preserve_order=True
                )
            },
        )
        arm_joint_vel = ObsTerm(
            func=joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS, preserve_order=True
                )
            },
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    """PROVISOIRE : ... (à définir).
    """


@configclass
class TerminationsCfg:
    """Fin d'épisode : pour le moment seulement le temps écoulé (EPISODE_S).

    `time_out=True` signale une coupure de temps et non un échec de l'agent.
    PROVISOIRE : ... (à définir).
    """

    time_out = DoneTerm(func=time_out, time_out=True)


@configclass
class EventsCfg:
    """Remise à zéro de la scène, puis petit décalage de chaque axe autour de leur position de référence.
    """

    reset_scene = EventTerm(func=reset_scene_to_default, mode="reset")
    offset_arms = EventTerm(
        func=reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (-START_OFFSET_RAD, START_OFFSET_RAD),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS),
        },
    )


@configclass
class AssemblyEnvCfg(ManagerBasedRLEnvCfg):
    """Environnement complet des deux bras, sans tâche d'assemblage (voir l'état actuel en tête de fichier)."""

    scene: AssemblySceneCfg = AssemblySceneCfg()
    events: EventsCfg = EventsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = DECIMATION
        self.episode_length_s = EPISODE_S
        self.sim.dt = COMMAND_PERIOD_S
        # Affichage à 60 Hz.
        self.sim.render_interval = 4


# Enregistrement Gymnasium : permet de créer l'environnement par son nom (gym.make("Yumi-Arm-Order-vX")).
gym.register(
    id="Yumi-Arm-Order-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={"env_cfg_entry_point": "envs.assembly:AssemblyEnvCfg"},
    # Le vérificateur de Gymnasium est coupé, car il ne gère pas les environnements vectorisés d'Isaac Lab.
    disable_env_checker=True,
)
