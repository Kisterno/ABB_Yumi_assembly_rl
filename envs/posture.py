"""Cinématique inverse

L'agent donne un point et une orientation pour le centre de la pince. Ce fichier trouve les angles
du bras qui y mènent, avec le DifferentialIKController d'Isaac Lab, en partant des angles actuels.
Le même calcul est réécrit en C++ sur la Jetson.

Le centre est un point fixe au centre des deux doigts d'une pince (configs/yumi.py).

Le calcul est répété jusqu'à 16 fois. À chaque essai, le contrôleur propose des angles.
On les écrit dans la simulation (le bras est téléporté, sans physique) pour lire la nouvelle pose
du centre et mesurer l'écart avec la cible. On s'arrête sous la tolérance.
Si la cible reste hors d'atteinte, `aim_arm` le signale par un masque et renvoie
la posture la plus proche parmi les essais. L'appelant décide s'il l'utilise.

Les angles trouvés sont donnés à trajectory.py, qui calcule la courbe des angles moteurs jusqu'à eux.

Deux voies existent. `aim_arm` est la voie de l'environnement (appelée par arm_order.py) :
elle remet le robot dans son état de départ.
`posture_for_point` et `hold_posture` sont des fonctions de TEST :
elles déplacent vraiment le robot et ne servent qu'au script scripts/tempo/aller_a_un_point.py.
Ils seront donc supprimés dans un futur proche.
"""

import math

import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    compute_pose_error,
    matrix_from_quat,
    quat_apply,
    quat_inv,
    skew_symmetric_matrix,
    subtract_frame_transforms,
)

from configs.yumi import GRIPPER_CENTER_OFFSET_M, apply_gravity_compensation

# Amortissement de la méthode DLS (moindres carrés amortis). Il limite la correction d'angles près d'une singularité.
IK_DAMPING = 0.01
# Gain du controleur permettant d'éviter les butées. (0.5 est une valeur retrouvée dans la documentation d'Isaac Lab.)
JOINT_LIMIT_GAIN = 0.5
# Distance angulaire pour laquelle le biais commence en partant de la butée.
JOINT_LIMIT_MARGIN_RAD = 0.3
# Nombre maximal d'essais avant de déclarer que la cible n'est pas atteinte.
POSTURE_ATTEMPTS = 16
# Précision visée : 0,1 mm en position et 1 degré en orientation.
POSTURE_TOLERANCE_M = 0.0001
ORIENTATION_TOLERANCE_RAD = math.pi / 180.0
# Poids en mètres par radian, seulement pour départager les essais hors de la tolérance.
ORIENTATION_SCORE_WEIGHT_M_PER_RAD = 0.05
# Commande pose : position (3), puis quaternion (x, y, z, w).
POSE_DIM = 7


def make_ik(num_envs: int, device) -> tuple[DifferentialIKController, torch.Tensor]:
    """Initialise le contrôleur IK des bras.

    Il initialise les paramètres du contrôleur et crée un tableau pour les futures cibles.

    La commande est une ligne de coordonnées de pose (position et quaternion) par environnement (taille fixe),
    et si un environnement n'a pas de cible, la ligne reste vide (ne pas oublier le quaternion identité).

    Args:
        num_envs: Nombre d'environnements.
        device: Appareil du robot.

    Returns:
        Contrôleur, et commande de forme (environnements, 7) : position, puis quaternion (x, y, z, w).
    """
    ik = DifferentialIKController(
        cfg=DifferentialIKControllerCfg(
            command_type="pose",
            ik_method="dls",
            ik_params={"lambda_val": IK_DAMPING},
            joint_limit_avoidance_gain=JOINT_LIMIT_GAIN,
            joint_limit_avoidance_margin=JOINT_LIMIT_MARGIN_RAD,
        ),
        num_envs=num_envs,
        device=device,
    )
    command = torch.zeros(num_envs, POSE_DIM, device=device)
    # L'identité d'un quaternion est (0, 0, 0, 1).
    command[:, 6] = 1.0
    ik.set_command(command)
    return ik, command


def pose_in_base(robot, body_index: int, env_ids: torch.Tensor | None = None):
    """Position et orientation d'un corps, dans le repère de la base du robot.

    Args:
        robot: Robot simulé.
        body_index: Indice du corps.
        env_ids: Environnements concernés. Tous si absent.

    Returns:
        Position en mètres dans la base du robot et quaternion (x, y, z, w), une ligne par environnement.
    """
    if env_ids is None:
        pose = robot.data.body_pose_w.torch[:, body_index]
        root = robot.data.root_pose_w.torch
    else:
        pose = robot.data.body_pose_w.torch[env_ids, body_index]
        root = robot.data.root_pose_w.torch[env_ids]
    return subtract_frame_transforms(root[:, 0:3], root[:, 3:7], pose[:, 0:3], pose[:, 3:7])


def center_pose(robot, body_index: int, env_ids: torch.Tensor | None = None):
    """Position et orientation du centre de la pince, dans le repère de la base du robot.

    Le corps donné est la base de la pince. Le centre est devant elle, sur son axe,
    au milieu des deux doigts. Son orientation est la même que celle de cette base.

    Args:
        robot: Robot simulé.
        body_index: Indice du corps de la base de la pince.
        env_ids: Environnements concernés. Tous si absent.

    Returns:
        Position en mètres dans la base du robot et quaternion (x, y, z, w), une ligne par environnement.
    """
    position, orientation = pose_in_base(robot, body_index, env_ids)
    offset = _center_offset(position)
    return combine_frame_transforms(position, orientation, offset)


def jacobian_in_base(robot, body_index: int, joint_ids: list[int], env_ids: torch.Tensor | None = None):
    """Jacobienne d'un corps, dans le repère de la base du robot.

    La jacobienne relie la vitesse des axes à celle du corps.

    Args:
        robot: Robot simulé.
        body_index: Indice du corps.
        joint_ids: Indices des axes du bras.
        env_ids: Environnements concernés. Tous si absent.

    Returns:
        Jacobienne, une par environnement. Six lignes : vitesse linéaire, puis vitesse angulaire.
    """
    # Base fixe : Isaac Lab n'a pas de ligne de jacobienne pour le corps de la base,
    # donc l'indice de chaque corps recule de 1.
    row = body_index - 1
    if env_ids is None:
        jacobian = robot.data.body_link_jacobian_w.torch[:, row, :, joint_ids].clone()
        root_quat = robot.data.root_quat_w.torch
    else:
        jacobian = robot.data.body_link_jacobian_w.torch[env_ids, row][:, :, joint_ids].clone()
        root_quat = robot.data.root_quat_w.torch[env_ids]
    # Isaac Lab donne la jacobienne dans le repère du monde. On la convertit dans le repère de la base.
    rotation = matrix_from_quat(quat_inv(root_quat))
    jacobian[:, :3, :] = torch.bmm(rotation, jacobian[:, :3, :])
    jacobian[:, 3:, :] = torch.bmm(rotation, jacobian[:, 3:, :])
    return jacobian


def center_jacobian(robot, body_index: int, joint_ids: list[int], env_ids: torch.Tensor | None = None):
    """Jacobienne du centre de la pince, dans le repère de la base du robot.

    La vitesse du centre vaut la vitesse de la base de la pince, plus la vitesse due à la rotation
    autour de cette base.

    Args:
        robot: Robot simulé.
        body_index: Indice du corps de la base de la pince.
        joint_ids: Indices des axes du bras.
        env_ids: Environnements concernés. Tous si absent.

    Returns:
        Jacobienne, une par environnement. Six lignes : vitesse linéaire, puis vitesse angulaire.
    """
    jacobian = jacobian_in_base(robot, body_index, joint_ids, env_ids)
    _, orientation = pose_in_base(robot, body_index, env_ids)
    # Bras de levier du centre, exprimé dans la base du robot, comme la jacobienne.
    lever = quat_apply(orientation, _center_offset(orientation))
    jacobian[:, :3, :] = jacobian[:, :3, :] - torch.bmm(skew_symmetric_matrix(lever), jacobian[:, 3:, :])
    return jacobian


def _center_offset(like: torch.Tensor) -> torch.Tensor:
    """Décalage du centre des doigts, une copie par environnement.

    Args:
        like: Tenseur dont on reprend le nombre de lignes, l'appareil et le type.

    Returns:
        Décalage en mètres dans le repère de la base de la pince, forme (environnements, 3).
    """
    offset = like.new_tensor(GRIPPER_CENTER_OFFSET_M)
    return offset.reshape(1, 3).expand(like.shape[0], 3)


def pose_gap(position, orientation, target_point, target_orientation):
    """Écart entre la pose du centre de la pince et la cible visée : position en mètres, orientation en radians.

    Args:
        position: Position actuelle du centre de la pince, dans la base du robot.
        orientation: Orientation actuelle, quaternion (x, y, z, w).
        target_point: Cible visée, dans la base du robot.
        target_orientation: Orientation visée, quaternion (x, y, z, w).

    Returns:
        Norme de l'écart de position et norme de l'écart d'orientation, une valeur par environnement.
    """
    position_error, orientation_error = compute_pose_error(position, orientation, target_point, target_orientation, rot_error_type="axis_angle")
    return torch.linalg.norm(position_error, dim=-1), torch.linalg.norm(orientation_error, dim=-1)


def hold_posture(sim, scene, robot, joint_ids: list[int], positions: torch.Tensor) -> None:
    """TEST : place le bras sur ces angles, à l'arrêt, puis fait un pas de simulation.

    Le pas laisse le contrôleur tenir ces angles pendant 4 ms.
    La pose et la jacobienne sont déjà à jour dès l'écriture des angles :
    Isaac Lab recalcule la cinématique sans pas de physique.

    Args:
        sim: Contexte de simulation.
        scene: Scène contenant le robot.
        robot: Robot simulé.
        joint_ids: Indices des axes du bras.
        positions: Angles à appliquer, une ligne par environnement.
    """
    robot.write_joint_position_to_sim_index(position=positions, joint_ids=joint_ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(positions), joint_ids=joint_ids)
    robot.actuators.target_command.set_position_index(value=positions, joint_ids=joint_ids)
    apply_gravity_compensation(robot)
    scene.write_data_to_sim()
    sim.step(render=False)
    scene.update(sim.get_physics_dt())


def posture_for_point(sim, scene, robot, body_index: int, joint_ids: list[int], target_point, orientation):
    """TEST : angles qui mettent le centre de la pince sur la cible, en laissant le bras dans cette posture.

    Différence avec `aim_arm` : ici le robot reste déplacé, il faut le remettre soi-même (avec `hold_posture`).

    Args:
        sim: Contexte de simulation.
        scene: Scène qui contient le robot.
        robot: Robot simulé.
        body_index: Indice du corps de la base de la pince.
        joint_ids: Indices des axes du bras.
        target_point: Point visé, dans la base du robot.
        orientation: Orientation visée du centre de la pince, quaternion (x, y, z, w).

    Returns:
        Angles du bras, une ligne par environnement.

    Raises:
        RuntimeError: Si l'IK n'atteint pas la tolérance. Le message donne l'écart restant.
    """
    env_ids = torch.arange(target_point.shape[0], device=robot.device)
    # TEST : contrôleur créé seulement pour ce script. Dans l'environnement, c'est l'action qui le crée, une fois.
    ik, command = make_ik(target_point.shape[0], robot.device)

    def write(posture: torch.Tensor) -> None:
        hold_posture(sim, scene, robot, joint_ids, posture)

    _, success, position_error, orientation_error = _converge(
        robot, body_index, joint_ids, target_point, orientation, env_ids, ik, command, write
    )
    _raise_if_short(env_ids, success, position_error, orientation_error)
    return robot.data.joint_pos.torch[:, joint_ids].clone()


def aim_arm(
    robot,
    body_index: int,
    joint_ids: list[int],
    target_point: torch.Tensor,
    orientation: torch.Tensor,
    env_ids: torch.Tensor,
    ik: DifferentialIKController,
    command: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Calcul des angles permettant au centre de la pince d'atteindre la cible donnée (utilise `_converge` pour l'IK).

    Les angles d'essai sont écrits dans la simulation pour lire la pose du centre de la pince.
    Les angles et les vitesses de départ sont remis à la fin, même si l'IK échoue.

    ATTENTION : Aucun pas de simulation n'est fait entre les essais. 

    Args:
        robot: Robot simulé.
        body_index: Indice du corps de la base de la pince.
        joint_ids: Indices des axes du bras.
        target_point: Point visé, dans la base du robot.
        orientation: Orientation visée du centre de la pince, quaternion (x, y, z, w).
        env_ids: Indices des environnements concernés.
        ik: Contrôleur du bras, déjà créé par `make_ik`.
        command: Tableau des cibles, une ligne par environnement. Cet ordre écrit les siennes au début, le reste reste vide.

    Returns:
        Angles du bras, une ligne par environnement choisi, et un masque vrai
        quand la tolérance est atteinte. Tableaux vides si aucun environnement n'est choisi.
        Une ligne dont le masque est faux contient la posture valide la plus proche, pas une solution :
        l'appelant peut la rejeter et continuer avec la courbe en cours.
    """
    if env_ids.numel() == 0:
        empty_angles = target_point.new_empty((0, len(joint_ids)))
        empty_mask = torch.zeros(0, dtype=torch.bool, device=target_point.device)
        return empty_angles, empty_mask

    # On sauvegarde les angles actuels des environnements concernés pour pouvoir les restaurer à la fin.
    saved_position = robot.data.joint_pos.torch[env_ids][:, joint_ids].clone()
    saved_velocity = robot.data.joint_vel.torch[env_ids][:, joint_ids].clone()

    def write(posture: torch.Tensor) -> None:
        robot.write_joint_position_to_sim_index(position=posture, joint_ids=joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(posture), joint_ids=joint_ids, env_ids=env_ids)

    try:
        commanded, success, _, _ = _converge(
            robot, body_index, joint_ids, target_point, orientation, env_ids, ik, command, write
        )
        return commanded, success
    finally:
        robot.write_joint_position_to_sim_index(position=saved_position, joint_ids=joint_ids, env_ids=env_ids)
        robot.write_joint_velocity_to_sim_index(velocity=saved_velocity, joint_ids=joint_ids, env_ids=env_ids)


def _converge(robot, body_index, joint_ids, target_point, orientation, env_ids, ik, command, write):
    """Boucle d'IK : propose des angles, les écrit, mesure l'écart du centre de la pince, et recommence.

    Elle s'arrête quand tous les environnements concernés sont assez près, en position et en orientation.
    Après 16 essais, elle renvoie les angles permettant d'atteindre la cible, ou sinon la posture valide la plus proche.

    La commande possède une ligne par environnement, mais l'ensemble des environements n'ont pas forcément de nouvelle cible.
    Les nouvelles cibles sont écrites au début du tableau, dans l'ordre de `env_ids` (le reste reste vide).
    ATTENTION : `ik.compute` compare la pose lue au tableau `ee_pos_des`, qui a une ligne par environnement.
    On ne lui laisse donc que les lignes des environnements choisis. `num_envs` n'est pas modifié :
    les tampons du contrôleur restent à la taille de tous les environnements, et `compute` suit la taille des tenseurs reçus.
    
    Args:
        robot: Robot simulé.
        body_index: Indice du corps de la base de la pince.
        joint_ids: Indices des axes du bras.
        target_point: Cible visée, dans la base du robot.
        orientation: Orientation visée du centre de la pince, quaternion (x, y, z, w).
        env_ids: Indices des environnements concernés.
        ik: Contrôleur du bras, déjà créé par `make_ik`.
        command: Tableau des cibles. Le début reçoit cet ordre, les autres lignes ne sont pas touchées.
        write: Fonction qui applique les angles proposés, pour pouvoir lire la pose qui en résulte.

    Returns:
        Angles retenus, masque de réussite, écart de position en mètres
        et écart d'orientation en radians. Une ligne par environnement choisi.
        Si le masque est faux, on renvoie la posture valide la plus proche trouvée, et non une solution.
    """
    count = env_ids.shape[0]
    # Limites angulaires des axes du bras, une ligne par environnement concerné.
    limits = robot.data.soft_joint_pos_limits.torch[env_ids][:, joint_ids]
    lower = limits[..., 0]
    upper = limits[..., 1]
    # Toutes les copies du YuMi ont les mêmes butées, donc la première ligne suffit.
    ik.set_joint_pos_limits(lower[0], upper[0])
    # On ne garde que les environnements avec une cible.
    command[:count, 0:3] = target_point
    command[:count, 3:7] = orientation
    ik.set_command(command)
    desired_position = ik.ee_pos_des
    desired_orientation = ik.ee_quat_des
    ik.ee_pos_des = desired_position[:count]
    ik.ee_quat_des = desired_orientation[:count]
    # Le premier essai part des angles actuels. Les suivants partent des angles relus après l'écriture.
    posture = robot.data.joint_pos.torch[env_ids][:, joint_ids].clone()
    commanded = posture
    # Initialisation de précaution : ces valeurs sont écrasées dès le premier essai.
    position_error = target_point.new_empty(count)
    orientation_error = target_point.new_empty(count)
    success = torch.zeros(count, dtype=torch.bool, device=target_point.device)
    best_commanded = commanded.clone()
    best_position_error = position_error.clone()
    best_orientation_error = orientation_error.clone()
    best_score = position_error.new_full((count,), float("inf"))
    try:
        for _ in range(POSTURE_ATTEMPTS):
            position, current_orientation = center_pose(robot, body_index, env_ids)
            jacobian = center_jacobian(robot, body_index, joint_ids, env_ids)
            proposed = ik.compute(position, current_orientation, jacobian, posture)
            # On borne les angles avant la mesure, car le controleur a quand même la possibilité de dépasser une butée.
            proposed = proposed.clamp(lower, upper)
            # success est celui de l'essai precedent. On conserve le plus précis des deux (le suivant pouvant diverger)
            commanded = torch.where(success.unsqueeze(-1), commanded, proposed)
            write(commanded)
            position, current_orientation = center_pose(robot, body_index, env_ids)
            position_error, orientation_error = pose_gap(position, current_orientation, target_point, orientation)
            posture = robot.data.joint_pos.torch[env_ids][:, joint_ids].clone()
            success = (position_error < POSTURE_TOLERANCE_M) & (orientation_error < ORIENTATION_TOLERANCE_RAD)
            # Parmi les essais ratés, on retient le plus proche. Un essai réussi garde `commanded`.
            score = position_error + ORIENTATION_SCORE_WEIGHT_M_PER_RAD * orientation_error
            improved = score < best_score
            best_commanded = torch.where(improved.unsqueeze(-1), commanded, best_commanded)
            best_position_error = torch.where(improved, position_error, best_position_error)
            best_orientation_error = torch.where(improved, orientation_error, best_orientation_error)
            best_score = torch.where(improved, score, best_score)
            if bool(torch.all(success)):
                break
        chosen = torch.where(success.unsqueeze(-1), commanded, best_commanded)
        chosen_position_error = torch.where(success, position_error, best_position_error)
        chosen_orientation_error = torch.where(success, orientation_error, best_orientation_error)
        return chosen.clone(), success, chosen_position_error, chosen_orientation_error
    finally:
        # Tableau complet. Sans ça, l'ordre suivant lirait un tableau coupé.
        ik.ee_pos_des = desired_position
        ik.ee_quat_des = desired_orientation


def _raise_if_short(env_ids, success, position_error, orientation_error) -> None:
    """TEST : signale que l'IK n'a pas atteint la tolérance.

    Sert à `posture_for_point`, donc au script scripts/tempo/aller_a_un_point.py.
    La voie d'entraînement ne passe pas ici : un ordre raté ne doit pas couper le processus.

    Args:
        env_ids: Indices des environnements soumis à l'IK.
        success: Masque vrai quand l'environnement est sous la tolérance.
        position_error: Écart de position en mètres, une valeur par environnement.
        orientation_error: Écart d'orientation en radians, une valeur par environnement.

    Raises:
        RuntimeError: Si au moins un environnement reste hors tolérance.
            Le message donne le nombre d'échecs et l'écart du plus loin en position.
    """
    if bool(torch.all(success)):
        return
    failed = ~success
    # L'environnement le plus loin parmi ceux qui ont raté, pas le plus loin de tous.
    score = position_error.clone()
    score[~failed] = -1
    worst = int(torch.argmax(score).item())
    count = int(failed.sum())
    raise RuntimeError(
        "L'IK n'a pas convergé. "
        f"{count} environnements restent hors tolérance. "
        f"Le plus loin est l'environnement {int(env_ids[worst])} : "
        f"{float(position_error[worst]) * 1000:.2f} mm, "
        f"{math.degrees(float(orientation_error[worst])):.2f} degrés."
    )
