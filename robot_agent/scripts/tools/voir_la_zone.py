"""TEST : affiche les deux boîtes de travail et permet de tester l'IK en bougeant les boules rouges.


Deux boules rouges, cible_gauche et cible_droite, sont créées sur les centres des pinces.
À chaque décision (10 Hz), leur écart avec la pose actuelle est converti en action incrémentale
14D envoyée à ArmOrderAction, ce qui permet de tester en direct le suivi et le bornage dans
chaque boîte.

Lancement avec fenêtre : voir_la_zone.py --viz kit
"""

import argparse
import sys
import time
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

parser = argparse.ArgumentParser()
args_cli = parser.parse_args()

# Ces imports doivent venir après le parsing des arguments pour l'initialisation d'Isaac Lab.
import torch
import isaaclab.sim as sim_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import (
    combine_frame_transforms,
    compute_pose_error,
    quat_apply,
    quat_from_angle_axis,
    subtract_frame_transforms,
)

from configs.yumi import (
    LEFT_GRIPPER_BODY,
    LEFT_WORKSPACE_MAX_M,
    LEFT_WORKSPACE_MIN_M,
    RIGHT_GRIPPER_BODY,
    RIGHT_WORKSPACE_MAX_M,
    RIGHT_WORKSPACE_MIN_M,
)
from envs.arm_order import ARM_ORDER_DIM, OPENING_INDEX, ORDER_DIM
from envs.posture import center_pose
from envs.trajectory import COMMAND_PERIOD_S

EDGE_RADIUS_M = 0.004  # Rayon des arêtes des boîtes (m).
CORNER_RADIUS_M = 0.012  # Rayon des sphères aux coins (m).
TARGET_RADIUS_M = 0.015  # Rayon des boules cibles rouges (m).

APPROACH_RAMP_M = 0.05
APPROACH_RAMP_RAD = 0.9
LEFT_BOX_COLOR = (0.15, 0.85, 0.20)
RIGHT_BOX_COLOR = (0.20, 0.55, 0.95)


def main() -> None:
    """Ouvre l'environnement avec un seul robot, trace les deux boîtes et suit les deux boules."""
    if not getattr(args_cli, "device_explicit", False):
        args_cli.device = "cpu"
    sim_cfg = sim_utils.SimulationCfg(dt=COMMAND_PERIOD_S, device=args_cli.device)
    with launch_simulation(sim_cfg, args_cli):
        from isaaclab.envs import ManagerBasedRLEnv

        from envs.assembly import AssemblyEnvCfg

        cfg = AssemblyEnvCfg()
        cfg.sim.device = args_cli.device
        cfg.scene.num_envs = 1
        cfg.episode_length_s = 3600.0
        env = ManagerBasedRLEnv(cfg)
        try:
            env.reset()
            robot = env.scene["robot"]
            left_corners = _corners_in_world(robot, LEFT_WORKSPACE_MIN_M, LEFT_WORKSPACE_MAX_M)
            right_corners = _corners_in_world(robot, RIGHT_WORKSPACE_MIN_M, RIGHT_WORKSPACE_MAX_M)
            _draw_box("zone_gauche", left_corners, LEFT_BOX_COLOR)
            _draw_box("zone_droite", right_corners, RIGHT_BOX_COLOR)
            _aim_camera(env.sim, torch.cat((left_corners, right_corners), dim=0))
            if env.sim.is_rendering:
                _follow(env)
            else:
                print("Pas de fenêtre. Relance avec --viz kit pour l'affichage.")
        finally:
            env.close()


def _follow(env) -> None:
    """Crée les deux boules sur les pinces puis déplace les bras vers elles."""
    robot = env.scene["robot"]
    left_body, right_body = _bodies(env.scene)
    _place_target("cible_gauche", robot, left_body)
    _place_target("cible_droite", robot, right_body)

    order_term = env.action_manager.get_term("order")
    missed_before = torch.zeros(2, dtype=torch.bool, device=env.device)
    clock = time.perf_counter()
    simulated = 0.0
    while any(view.is_running() and not view.is_closed for view in env.sim.visualizers):
        if not env.sim.is_running():
            env.sim.render()
            continue
        env.step(_order_from_targets(env, robot, order_term))
        missed = order_term.target_missed[0]
        _report_miss(missed, missed_before)
        missed_before = missed.clone()
        simulated += env.step_dt
        ahead = simulated - (time.perf_counter() - clock)
        if ahead > 0:
            time.sleep(ahead)


def _place_target(name: str, robot, body_index: int) -> None:
    """Crée une boule rouge dans le monde à la pose actuelle du centre de la pince."""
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
    placed.AddTranslateOp().Set(Gf.Vec3d(float(position[0, 0]), float(position[0, 1]), float(position[0, 2])))
    placed.AddOrientOp().Set(Gf.Quatf(float(turn[3]), Gf.Vec3f(float(turn[0]), float(turn[1]), float(turn[2]))))


def _order_from_targets(env, robot, order_term) -> torch.Tensor:
    """Convertit la pose des deux boules rouges en vecteur d'action (1, 14)."""
    root = robot.data.root_pose_w.torch[0:1]
    action = torch.zeros((1, ORDER_DIM), device=env.device)
    _write_arm(action, 0, order_term, "left", *_target_in_base("cible_gauche", root))
    _write_arm(action, ARM_ORDER_DIM, order_term, "right", *_target_in_base("cible_droite", root))
    return action


def _target_in_base(name: str, root: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pose d'une boule rouge ramenée dans le repère de la base du robot."""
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


def _write_arm(
    action: torch.Tensor,
    start: int,
    order_term,
    side: str,
    target_pos: torch.Tensor,
    target_quat: torch.Tensor,
) -> None:
    """Écrit le delta normalisé (position et axe-angle) pour amener la cible glissante sur la boule."""
    ref_pos, ref_quat = order_term.target_pose(side)
    pos_err, rot_err = compute_pose_error(ref_pos, ref_quat, target_pos, target_quat, rot_error_type="axis_angle")
    action[:, start : start + 3] = pos_err / APPROACH_RAMP_M
    action[:, start + 3 : start + 6] = rot_err / APPROACH_RAMP_RAD
    action[:, start + OPENING_INDEX] = -1.0  # Pince fermée.


def _report_miss(missed: torch.Tensor, missed_before: torch.Tensor) -> None:
    for index, label in enumerate(("Bras gauche", "Bras droit")):
        if bool(missed[index]) and not bool(missed_before[index]):
            print(f"{label} : cible hors d'atteinte, posture la plus proche appliquée.")


def _bodies(scene) -> tuple[int, int]:
    left = SceneEntityCfg("robot", body_names=[LEFT_GRIPPER_BODY])
    right = SceneEntityCfg("robot", body_names=[RIGHT_GRIPPER_BODY])
    left.resolve(scene)
    right.resolve(scene)
    return int(left.body_ids[0]), int(right.body_ids[0])


def _corners_in_world(
    robot, low_m: tuple[float, float, float], high_m: tuple[float, float, float]
) -> torch.Tensor:
    """Huit coins d'une boîte exprimés dans le repère du monde, forme (8, 3)."""
    root = robot.data.root_pose_w.torch[0]
    origin, orientation = root[0:3], root[3:7]
    low = origin.new_tensor(low_m)
    high = origin.new_tensor(high_m)
    local = torch.stack(
        [
            torch.stack((x, y, z))
            for x in (low[0], high[0])
            for y in (low[1], high[1])
            for z in (low[2], high[2])
        ]
    )
    return origin + quat_apply(orientation.expand(8, 4), local)


def _draw_box(name: str, corners: torch.Tensor, color_rgb: tuple[float, float, float]) -> None:
    import omni.usd
    from pxr import Gf, UsdGeom

    stage = omni.usd.get_context().get_stage()
    root = UsdGeom.Xform.Define(stage, f"/World/Visuals/{name}")
    color = Gf.Vec3f(*color_rgb)
    for index, (start, end) in enumerate(_edges(corners)):
        _edge(stage, root, index, start, end, color)
    for index in range(corners.shape[0]):
        _corner(stage, root, index, corners[index], color)


def _edge(stage, root, index: int, start: torch.Tensor, end: torch.Tensor, color) -> None:
    from pxr import Gf, UsdGeom

    direction = end - start
    cylinder = UsdGeom.Cylinder.Define(stage, root.GetPath().AppendChild(f"arete_{index}"))
    cylinder.CreateRadiusAttr(EDGE_RADIUS_M)
    cylinder.CreateHeightAttr(float(torch.linalg.norm(direction)))
    cylinder.CreateAxisAttr("Z")
    cylinder.GetDisplayColorAttr().Set([color])
    placed = UsdGeom.Xformable(cylinder.GetPrim())
    middle = (start + end) / 2.0
    rotation = _align_z(direction)
    turn = Gf.Quatf(float(rotation[3]), Gf.Vec3f(float(rotation[0]), float(rotation[1]), float(rotation[2])))
    placed.AddTranslateOp().Set(Gf.Vec3d(float(middle[0]), float(middle[1]), float(middle[2])))
    placed.AddOrientOp().Set(turn)


def _corner(stage, root, index: int, point: torch.Tensor, color) -> None:
    from pxr import Gf, UsdGeom

    sphere = UsdGeom.Sphere.Define(stage, root.GetPath().AppendChild(f"coin_{index}"))
    sphere.CreateRadiusAttr(CORNER_RADIUS_M)
    sphere.GetDisplayColorAttr().Set([color])
    UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(float(point[0]), float(point[1]), float(point[2]))
    )


def _edges(corners: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    pairs = []
    for index in range(corners.shape[0]):
        for bit in (1, 2, 4):
            other = index | bit
            if other != index:
                pairs.append((corners[index], corners[other]))
    return pairs


def _align_z(direction: torch.Tensor) -> torch.Tensor:
    upward = direction.new_tensor([0.0, 0.0, 1.0])
    direction = direction / torch.linalg.norm(direction)
    axis = torch.linalg.cross(upward, direction)
    sinus = torch.linalg.norm(axis)
    axis = direction.new_tensor([1.0, 0.0, 0.0]) if float(sinus) < 1e-8 else axis / sinus
    angle = torch.acos(torch.dot(upward, direction).clamp(-1.0, 1.0))
    return quat_from_angle_axis(angle.reshape(1), axis.reshape(1, 3))[0]


def _aim_camera(sim, corners: torch.Tensor) -> None:
    center = corners.mean(dim=0)
    eye = center + center.new_tensor([1.4, -1.3, 0.85])
    sim.set_camera_view(eye.tolist(), center.tolist())


if __name__ == "__main__":
    main()
