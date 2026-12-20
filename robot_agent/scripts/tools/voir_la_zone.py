"""TEST : dessine la boîte de travail et fait suivre deux boules rouges par les pinces.

Ce script charge l'environnement d'assemblage et trace le volume
WORKSPACE_MIN_M / WORKSPACE_MAX_M de envs/arm_order.py.
Les traits sont dans le repère de la base du robot, le même que les ordres de l'agent.
Ils n'ont pas de collision.

Deux boules rouges, cible_gauche et cible_droite, sont posées au centre de chaque pince.
Elles ne sont pas attachées aux mains. On les déplace dans les paramètres d'Isaac Lab,
position et orientation. Chaque pas lit cette pose et la donne à l'IK du bras.

À lancer à la main : uv run python scripts/tempo/voir_la_zone.py
Ce dossier (scripts/tempo) est provisoire : les scripts qu'il contient servent à contrôler le code
pendant son écriture et pourront être supprimés ensuite.
"""

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

# Permet d'importer `configs` et `envs` depuis la racine du projet.
PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

parser = argparse.ArgumentParser(description="Dessine la boîte de travail devant le robot.")
add_launcher_args(parser)
args_cli = parser.parse_args()

# Ces imports doivent venir après la lecture des arguments, car Isaac Lab démarre avec eux.
import torch

import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_from_angle_axis, subtract_frame_transforms

from configs.yumi import LEFT_GRIPPER_BODY, RIGHT_GRIPPER_BODY
from envs.arm_order import ARM_ORDER_DIM, ORDER_DIM, WORKSPACE_MAX_M, WORKSPACE_MIN_M
from envs.posture import center_pose
from envs.trajectory import COMMAND_PERIOD_S

# Rayon des arêtes, en mètres. Assez gros pour se voir, assez fin pour ne pas cacher les bras.
EDGE_RADIUS_M = 0.005
# Rayon des sphères aux huit coins, en mètres.
CORNER_RADIUS_M = 0.015
# Rayon des boules rouges, en mètres. Assez gros pour les sélectionner dans la fenêtre.
TARGET_RADIUS_M = 0.015
# Vitesse du centre pendant le suivi, en m/s.
MOVE_SPEED_M_S = 0.15


def main() -> None:
    """Ouvre l'environnement avec un seul robot, trace la boîte, puis suit les deux boules."""
    # Un seul robot : le CPU va plus vite que le GPU, qui attend le retour de chaque pas.
    # Choisir un appareil avec --device garde ce choix.
    if not getattr(args_cli, "device_explicit", False):
        args_cli.device = "cpu"
    sim_cfg = sim_utils.SimulationCfg(dt=COMMAND_PERIOD_S, device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        from isaaclab.envs import ManagerBasedRLEnv

        from envs.assembly import AssemblyEnvCfg

        cfg = AssemblyEnvCfg()
        cfg.sim.device = args_cli.device
        cfg.scene.num_envs = 1
        # L'entraînement coupe un épisode à 20 s et remet la posture de référence.
        # Ici on regarde les boules : sans cette durée, le bras y retourne puis repart.
        cfg.episode_length_s = 3600.0
        # Ordres en mètres. La boîte dessinée n'arrête pas le bras :
        # elle ne borne la cible que si normalize_actions est vrai.
        # Une cible ratée envoie quand même la posture la plus proche.
        cfg.actions.order.normalize_actions = False
        env = ManagerBasedRLEnv(cfg)
        try:
            env.reset()
            corners = _corners_in_world(env.scene["robot"])
            _draw_box(corners)
            _aim_camera(env.sim, corners)
            low = ", ".join(f"{value:.2f}" for value in WORKSPACE_MIN_M)
            high = ", ".join(f"{value:.2f}" for value in WORKSPACE_MAX_M)
            print(f"Boîte verte, en mètres dans la base : ({low}) à ({high}).")
            if env.sim.is_rendering:
                _follow(env)
            else:
                print("Pas de fenêtre. Relance avec --viz kit pour la voir. --viz none la laisse fermée.")
        finally:
            env.close()


def _follow(env) -> None:
    """Pose les deux boules sur les pinces, puis envoie leur pose à l'IK tant que la fenêtre est ouverte.

    Args:
        env: Environnement Isaac Lab, déjà remis à zéro.
    """
    robot = env.scene["robot"]
    left_body, right_body = _bodies(env.scene)
    _place_target("cible_gauche", robot, left_body)
    _place_target("cible_droite", robot, right_body)
    print("Boules rouges : /World/Visuals/cible_gauche et /World/Visuals/cible_droite.")
    print("Change leur position et leur orientation dans les paramètres. Les pinces suivent.")
    print("Ferme la fenêtre pour quitter.")
    missed_before = torch.zeros(2, dtype=torch.bool, device=env.device)
    clock = time.perf_counter()
    simulated = 0.0
    while any(view.is_running() and not view.is_closed for view in env.sim.visualizers):
        if not env.sim.is_running():
            env.sim.render()
            continue
        env.step(_order_from_targets(env, robot))
        missed = env.action_manager.get_term("order").target_missed[0]
        _report_miss(missed, missed_before)
        missed_before = missed.clone()
        simulated += env.step_dt
        ahead = simulated - (time.perf_counter() - clock)
        if ahead > 0:
            time.sleep(ahead)


def _place_target(name: str, robot, body_index: int) -> None:
    """Crée une boule rouge à la pose actuelle du centre de la pince.

    Elle est dans le monde, pas enfant de la main, donc la déplacer ne suit pas le bras.

    Args:
        name: Nom du prim, sous /World/Visuals.
        robot: Robot simulé.
        body_index: Indice de la base de la pince.
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    point, orientation = center_pose(robot, body_index)
    root = robot.data.root_pose_w.torch[0:1]
    position, rotation = combine_frame_transforms(root[:, 0:3], root[:, 3:7], point, orientation)
    stage = omni.usd.get_context().get_stage()
    sphere = UsdGeom.Sphere.Define(stage, f"/World/Visuals/{name}")
    sphere.CreateRadiusAttr(TARGET_RADIUS_M)
    sphere.GetDisplayColorAttr().Set([Gf.Vec3f(1.0, 0.0, 0.0)])
    placed = UsdGeom.Xformable(sphere.GetPrim())
    turn = rotation[0]
    # USD applique la dernière opération en premier sur la forme.
    # La translation est donc déclarée avant l'orientation : la boule tourne sur elle-même,
    # puis son centre est placé dans le monde. L'ordre inverse ferait tourner ce centre
    # autour de l'origine du parent.
    placed.AddTranslateOp().Set(Gf.Vec3d(float(position[0, 0]), float(position[0, 1]), float(position[0, 2])))
    placed.AddOrientOp().Set(Gf.Quatf(float(turn[3]), Gf.Vec3f(float(turn[0]), float(turn[1]), float(turn[2]))))


def _order_from_targets(env, robot) -> torch.Tensor:
    """Lit les deux boules et en fait l'ordre des deux bras, dans la base du robot.

    Args:
        env: Environnement Isaac Lab.
        robot: Robot simulé.

    Returns:
        Tenseur de forme (1, ORDER_DIM).
    """
    root = robot.data.root_pose_w.torch[0:1]
    action = torch.zeros((1, ORDER_DIM), device=env.device)
    _write_arm(action, 0, *_target_in_base("cible_gauche", root))
    _write_arm(action, ARM_ORDER_DIM, *_target_in_base("cible_droite", root))
    return action


def _target_in_base(name: str, root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose d'une boule, ramenée dans la base du robot.

    Args:
        name: Nom du prim, sous /World/Visuals.
        root: Pose de la base dans le monde, forme (1, 7).

    Returns:
        Position en mètres et quaternion (x, y, z, w), formes (1, 3) et (1, 4).
    """
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(f"/World/Visuals/{name}")
    matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    translation = matrix.ExtractTranslation()
    rotation = matrix.ExtractRotationQuat()
    imaginary = rotation.GetImaginary()
    position = root.new_tensor([translation[0], translation[1], translation[2]]).reshape(1, 3)
    orientation = root.new_tensor([imaginary[0], imaginary[1], imaginary[2], rotation.GetReal()]).reshape(1, 4)
    return subtract_frame_transforms(root[:, 0:3], root[:, 3:7], position, orientation)


def _write_arm(action: torch.Tensor, start: int, point: torch.Tensor, orientation: torch.Tensor) -> None:
    """Place le point, le quaternion et la vitesse d'un bras. La pince reste fermée.

    Args:
        action: Vecteur d'action, forme (1, ORDER_DIM).
        start: Indice de la première valeur de ce bras.
        point: Centre visé, en mètres dans la base.
        orientation: Quaternion (x, y, z, w) de la base de la pince.
    """
    action[:, start : start + 3] = point
    action[:, start + 3 : start + 7] = orientation
    action[:, start + 7] = MOVE_SPEED_M_S


def _report_miss(missed: torch.Tensor, missed_before: torch.Tensor) -> None:
    """Annonce un bras dont la cible vient de devenir hors d'atteinte.

    Args:
        missed: Masque actuel, forme (2,). Colonne 0 : bras gauche.
        missed_before: Masque au pas précédent.
    """
    labels = ("Bras gauche", "Bras droit")
    for index, label in enumerate(labels):
        if bool(missed[index]) and not bool(missed_before[index]):
            print(f"{label} : boule non atteinte. Le bras va vers la posture de meilleur score.")


def _bodies(scene) -> tuple[int, int]:
    """Indices des bases de pince gauche et droite.

    Args:
        scene: Scène qui contient le robot.

    Returns:
        Indice gauche, puis indice droit.
    """
    left = SceneEntityCfg("robot", body_names=[LEFT_GRIPPER_BODY])
    right = SceneEntityCfg("robot", body_names=[RIGHT_GRIPPER_BODY])
    left.resolve(scene)
    right.resolve(scene)
    return int(left.body_ids[0]), int(right.body_ids[0])


def _corners_in_world(robot) -> torch.Tensor:
    """Huit coins de la boîte, dans le monde.

    La boîte est définie dans la base du robot. On la place avec la pose de cette base,
    la même que celle des ordres.

    Args:
        robot: Robot simulé.

    Returns:
        Coins en mètres, forme (8, 3). L'ordre est x, puis y, puis z.
    """
    root = robot.data.root_pose_w.torch[0]
    origin = root[0:3]
    orientation = root[3:7]
    low = origin.new_tensor(WORKSPACE_MIN_M)
    high = origin.new_tensor(WORKSPACE_MAX_M)
    local = []
    for x in (low[0], high[0]):
        for y in (low[1], high[1]):
            for z in (low[2], high[2]):
                local.append(torch.stack((x, y, z)))
    local = torch.stack(local)
    return origin + quat_apply(orientation.expand(8, 4), local)


def _draw_box(corners: torch.Tensor) -> None:
    """Trace les douze arêtes et les huit coins. Rien de tout cela n'entre dans la physique.

    Le cylindre USD est fabriqué le long de Z, puis tourné sur l'arête.

    Args:
        corners: Huit coins en mètres dans le monde, forme (8, 3).
    """
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    root = UsdGeom.Xform.Define(stage, "/World/Visuals/zone")
    color = Gf.Vec3f(0.15, 0.85, 0.2)
    for index, (start, end) in enumerate(_edges(corners)):
        _edge(stage, root, index, start, end, color)
    for index in range(corners.shape[0]):
        _corner(stage, root, index, corners[index], color)


def _edge(stage, root, index: int, start: torch.Tensor, end: torch.Tensor, color) -> None:
    """Pose un cylindre fin entre deux coins.

    Args:
        stage: Scène USD ouverte.
        root: Prim parent des traits.
        index: Numéro de l'arête, pour son nom.
        start: Premier coin, en mètres.
        end: Second coin, en mètres.
        color: Couleur d'affichage, trois composantes.
    """
    from pxr import Gf, UsdGeom

    direction = end - start
    length = float(torch.linalg.norm(direction))
    middle = (start + end) / 2.0
    rotation = _align_z(direction)
    cylinder = UsdGeom.Cylinder.Define(stage, root.GetPath().AppendChild(f"arete_{index}"))
    cylinder.CreateRadiusAttr(EDGE_RADIUS_M)
    cylinder.CreateHeightAttr(length)
    cylinder.CreateAxisAttr("Z")
    cylinder.GetDisplayColorAttr().Set([color])
    placed = UsdGeom.Xformable(cylinder.GetPrim())
    # USD applique la dernière opération en premier sur la forme.
    # La translation est donc déclarée avant l'orientation : le cylindre tourne sur lui-même,
    # puis son milieu est placé dans le monde. L'ordre inverse ferait tourner ce milieu
    # autour de l'origine du parent.
    turn = Gf.Quatf(
        float(rotation[3]),
        Gf.Vec3f(float(rotation[0]), float(rotation[1]), float(rotation[2])),
    )
    placed.AddTranslateOp().Set(Gf.Vec3d(float(middle[0]), float(middle[1]), float(middle[2])))
    placed.AddOrientOp().Set(turn)


def _corner(stage, root, index: int, point: torch.Tensor, color) -> None:
    """Pose une sphère sur un coin de la boîte.

    Args:
        stage: Scène USD ouverte.
        root: Prim parent des traits.
        index: Numéro du coin, pour son nom.
        point: Position du coin, en mètres dans le monde.
        color: Couleur d'affichage, trois composantes.
    """
    from pxr import Gf, UsdGeom

    sphere = UsdGeom.Sphere.Define(stage, root.GetPath().AppendChild(f"coin_{index}"))
    sphere.CreateRadiusAttr(CORNER_RADIUS_M)
    sphere.GetDisplayColorAttr().Set([color])
    UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(float(point[0]), float(point[1]), float(point[2]))
    )


def _edges(corners: torch.Tensor):
    """Les douze arêtes, chacune comme deux coins.

    Args:
        corners: Huit coins, forme (8, 3), dans l'ordre x, y, z.

    Returns:
        Liste de paires de coins.
    """
    pairs = []
    for index in range(corners.shape[0]):
        for bit in (1, 2, 4):
            other = index | bit
            if other != index:
                pairs.append((corners[index], corners[other]))
    return pairs


def _align_z(direction: torch.Tensor) -> torch.Tensor:
    """Quaternion qui amène l'axe Z sur le vecteur donné.

    Args:
        direction: Vecteur de l'arête, trois composantes, non nul.

    Returns:
        Quaternion (x, y, z, w).
    """
    upward = direction.new_tensor([0.0, 0.0, 1.0])
    direction = direction / torch.linalg.norm(direction)
    axis = torch.linalg.cross(upward, direction)
    sinus = torch.linalg.norm(axis)
    # Un axe parallèle à Z n'a pas de produit vectoriel : on tourne autour de X, de 0 ou de 180 degrés.
    if float(sinus) < 1e-8:
        axis = direction.new_tensor([1.0, 0.0, 0.0])
    else:
        axis = axis / sinus
    angle = torch.acos(torch.dot(upward, direction).clamp(-1.0, 1.0))
    return quat_from_angle_axis(angle.reshape(1), axis.reshape(1, 3))[0]


def _aim_camera(sim, corners: torch.Tensor) -> None:
    """Place la caméra pour voir la boîte de trois quarts.

    Args:
        sim: Contexte de simulation.
        corners: Huit coins en mètres dans le monde.
    """
    center = corners.mean(dim=0)
    eye = center + center.new_tensor([1.5, -1.4, 0.9])
    sim.set_camera_view(eye.tolist(), center.tolist())


if __name__ == "__main__":
    main()
