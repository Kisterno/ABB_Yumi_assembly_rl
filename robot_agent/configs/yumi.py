"""Initialisation du robot ABB YuMi.

Le modèle vient de l'URDF Orebro, converti en USD.
L'agent vise le centre de la pince.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg

USD_PATH = Path(__file__).resolve().parents[1] / "assets" / "usd" / "yumi" / "yumi.usda"

# Gains du suivi de position des bras : raideur en Nm/rad, amortissement en Nm.s/rad.
# Ces valeurs très hautes imitent l'asservissement du YuMi réel, qui se répète à 0,02 mm.
# Avec des gains faibles, le robot serait trop peu réactif, souple ou oscillerait.
POSITION_STIFFNESS = 8000.0
POSITION_DAMPING = 800.0

# Axes de chaque bras, dans l'ordre cinématique du YuMi : l'axe 7 est le troisième du bras (numérotation ABB).
# Cet ordre est utilisé partout : colonnes de la jacobienne, tableaux d'angles de la courbe,
# et angles envoyés à la Jetson (un port UDP par bras).
LEFT_ARM_JOINTS = [
    "yumi_joint_1_l",
    "yumi_joint_2_l",
    "yumi_joint_7_l",
    "yumi_joint_3_l",
    "yumi_joint_4_l",
    "yumi_joint_5_l",
    "yumi_joint_6_l",
]
RIGHT_ARM_JOINTS = [
    "yumi_joint_1_r",
    "yumi_joint_2_r",
    "yumi_joint_7_r",
    "yumi_joint_3_r",
    "yumi_joint_4_r",
    "yumi_joint_5_r",
    "yumi_joint_6_r",
]
# La bride porte la pince. L'agent ne la vise pas : le point commandé est le centre, plus bas.
LEFT_FLANGE_BODY = "yumi_link_7_l"
RIGHT_FLANGE_BODY = "yumi_link_7_r"
# Base de la pince, soudée à la bride. Son orientation est celle que l'agent commande.
LEFT_GRIPPER_BODY = "gripper_l_base"
RIGHT_GRIPPER_BODY = "gripper_r_base"
# Les deux doigts d'une pince. Sur le YuMi les deux doigts bougent ensemble.
LEFT_GRIPPER_JOINTS = ["gripper_l_joint", "gripper_l_joint_m"]
RIGHT_GRIPPER_JOINTS = ["gripper_r_joint", "gripper_r_joint_m"]
# Course d'un doigt, en mètres donc 0 à 50 mm entre les doigts.
GRIPPER_STROKE_M = 0.025
# Vitesse max du servo, en m/s
GRIPPER_SPEED_M_S = 0.025
# Effort max au point de prise, en newtons
GRIPPER_FORCE_N = 20.0
# Gains du suivi de position des pinces.
GRIPPER_STIFFNESS = 2000.0 # Raideur linéaire (N/m)
GRIPPER_DAMPING = 50.0  # Amortissement linéaire (N.s/m)
# Sous cet écart, l'ordre g_MoveTo ne déplace pas la pince. D'après le manuel ABB.
GRIPPER_MIN_MOVE_M = 0.0002
# Milieu des deux doigts, dans le repère de la base de la pince, en mètres.
GRIPPER_CENTER_OFFSET_M = (0.0, 0.0, 0.115)

# Accélération articulaire maximale autorisée par la courbe, en rad/s^2.
MAX_JOINT_ACCEL_RAD_S2 = 15.0

# Paramètres du controleur EGM de l'IRC5 identifiés avec les essais réels.
# Les intervalles servent à la randomisation pour le RL.
EGM_DELAY_STEPS_NOMINAL = 10  # Retard pur en pas de 4 ms.
EGM_DELAY_STEPS_RANGE = (9, 11)
EGM_INTER_ARM_OFFSET_STEPS = 1  # Décalage max entre les deux bras en pas de 4 ms.
EGM_KP_NOMINAL = 5.8  # Gain proportionnel de position (s^-1).
EGM_KP_RANGE = (5.2, 6.5)
EGM_TAU_V_NOMINAL_S = 0.021  # Constante de temps du filtre vitesse (s).
EGM_TAU_V_RANGE_S = (0.018, 0.026)
EGM_K_FF_NOMINAL = 1.15  # Facteur de précommande vitesse speedRef (sans unité).
EGM_K_FF_RANGE = (1.12, 1.18)

# Paramètres des pinces SmartGripper mesurée.
GRIPPER_BIAS_NOMINAL_M = 0.00045  # Dépassement directionnel sur grand déplacement (m).
GRIPPER_BIAS_RANGE_M = (0.0, 0.0006)
GRIPPER_BIAS_FULL_MOVE_M = 0.005  # Valeur à partir de laquelle le dépassement est max (m).
GRIPPER_CMD_DELAY_STEPS_NOMINAL = 30  # Latence de commande (pas de 4 ms).
GRIPPER_CMD_DELAY_STEPS_RANGE = (15, 50)
GRIPPER_SPEED_RANGE_M_S = (0.023, 0.028)  # Plage de vitesse d'un doigt (m/s).
GRIPPER_OBS_PERIOD_STEPS_NOMINAL = 48  # Période du retour de postion par RWS (pas de 4 ms, ~5 Hz).
GRIPPER_OBS_PERIOD_STEPS_RANGE = (40, 56)
GRIPPER_FEEDBACK_RES_M = 0.0001  # Résolution du retour de position (mm).

# Posture de référence, en radians, dans l'ordre cinématique : axe 1, 2, 7, 3, 4, 5, 6.
# Le bras gauche pose le centre vers x = 0,32 m, y = 0,25 m, z = 0,25 m dans la base.
# Le bras droit pose le centre vers x = 0,31 m, y = -0,27 m, z = 0,24 m.
LEFT_HOME_RAD = (-0.63, -1.60, 0.80, 0.72, 1.17, 1.41, 0.46)
RIGHT_HOME_RAD = (0.47, -1.41, -0.94, 0.66, -1.03, 1.19, 1.06)

# Boîtes de travail de chaque bras dans la base du robot, en mètres (x, y, z).
LEFT_WORKSPACE_MIN_M = (0.12, -0.20, 0.005)
LEFT_WORKSPACE_MAX_M = (0.55, 0.50, 0.42)
RIGHT_WORKSPACE_MIN_M = (0.12, -0.50, 0.005)
RIGHT_WORKSPACE_MAX_M = (0.55, 0.20, 0.42)


def _home_joint_positions() -> dict[str, float]:
    """Angles de la posture de référence, et pinces fermées.

    Returns:
        Nom d'axe vers position initiale.
    """
    return {
        **dict(zip(LEFT_ARM_JOINTS, LEFT_HOME_RAD, strict=True)),
        **dict(zip(RIGHT_ARM_JOINTS, RIGHT_HOME_RAD, strict=True)),
        "gripper_l_joint": 0.0,
        "gripper_l_joint_m": 0.0,
        "gripper_r_joint": 0.0,
        "gripper_r_joint_m": 0.0,
    }


def apply_gravity_compensation(robot, joint_ids: list[int] | None = None) -> None:
    """Ajoute au suivi de position le couple qui compense le poids des bras.

    Sans lui, le bras simulé tombe sous son poids. PhysX calcule ce couple
    pour la posture actuelle, et il est envoyé aux moteurs en plus de l'angle visé.
    À appeler à chaque pas de physique.

    Args:
        robot: Robot simulé.
        joint_ids: Indices des axes des bras, déjà connus de l'appelant. Si absents, 
        ils sont retrouvés dans joint_names. L'appelant les passe pour ne pas refaire cette lecture à chaque pas.
    """
    if joint_ids is None:
        joint_ids = [index for index, name in enumerate(robot.joint_names) if name.startswith("yumi_joint_")]
    torque = robot.data.gravity_compensation_forces.torch[:, joint_ids]
    robot.actuators.target_command.set_effort_index(value=torque, joint_ids=joint_ids)


def load_articulation(prim_path: str) -> ArticulationCfg:
    """Configuration du robot pour la scène.
    L'auto-collision est activée ici.

    Args:
        prim_path: Emplacement du robot dans la scène.

    Returns:
        Configuration du robot, à mettre dans la scène.
    """
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(USD_PATH),
            fix_root_link=True,
            articulation_props=[
                PhysxArticulationCfg(enabled_self_collisions=False),
                NewtonArticulationCfg(self_collision_enabled=False),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=_home_joint_positions()),
        actuators={
            "arms": ImplicitActuatorCfg(
                joint_names_expr=["yumi_joint_.*"],
                stiffness=POSITION_STIFFNESS,
                damping=POSITION_DAMPING,
            ),
            "grippers": ImplicitActuatorCfg(
                joint_names_expr=["gripper_.*"],
                stiffness=GRIPPER_STIFFNESS,
                damping=GRIPPER_DAMPING,
                joint_velocity_limit=GRIPPER_SPEED_M_S,
                joint_effort_limit=GRIPPER_FORCE_N,
            ),
        },
    )
