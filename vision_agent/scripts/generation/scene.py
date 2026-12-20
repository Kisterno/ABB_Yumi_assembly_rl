"""Initialisation et génération aléatoire de la scène Isaac Sim (Replicator).

Ce fichier prépare la scène virtuelle utilisée par `generate_dataset.py` pour produire
les images d'entraînement de YOLO : une table avec plan de collision, une caméra virtuelle
RealSense D435i, des lumières, le robot YuMi (purement visuel pour varier la posture des
bras), des distracteurs et les quatre pièces (`Support`, `Bracket`, `Pin`, `Washer`).

À chaque image, il randomise l'éclairage, la surface de la table, la couleur des pièces,
la pose de la caméra et des bras, puis place les pièces avant leur chute physique (PhysX).
Certaines captures simulent aussi des scènes vides ou des débuts d'assemblage (Pin inséré
dans le Support, rondelle enfilée sur un Pin) appliqués juste après la stabilisation.
"""

import colorsys
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import omni.replicator.core as rep
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from configs.camera import (
    CAMERA_LOOK_AT_IN_BASE_M,
    CAMERA_POSITION_IN_BASE_M,
    HORIZONTAL_APERTURE_MM,
    TABLE_HEIGHT_IN_BASE_M,
    VERTICAL_APERTURE_MM,
    VIRTUAL_CLIPPING_RANGE_M,
    VIRTUAL_FOCAL_LENGTH_MM,
)
from configs.paths import ROBOT_USD_PATH, TABLE_TEXTURES_DIR
from configs.pieces import (PIECE_SLOT_COUNT, PIECES_BY_NAME, REGISTERED_PIECES, PieceSpec, piece_centroid_local)

# Variations aléatoires de la pose caméra dans Replicator (distances en m, roulis en degrés) :
# la plupart des poses restent proches de la fixation nominale, tandis que CAMERA_WIDE_POSE_PROB
# applique une plage plus large pour habituer le modèle aux écarts de montage.
# La plage en X est asymétrique pour éviter d'entrer dans le torse du YuMi en reculant.
CAMERA_LOOK_AT_JITTER_M = (0.03, 0.03, 0.02)
CAMERA_WIDE_POSE_PROB = 0.20
CAMERA_NOMINAL_POS_DELTA_MIN_M = (-0.01, -0.03, -0.02)
CAMERA_NOMINAL_POS_DELTA_MAX_M = (0.02, 0.03, 0.03)
CAMERA_WIDE_POS_DELTA_MIN_M = (-0.01, -0.05, -0.02)
CAMERA_WIDE_POS_DELTA_MAX_M = (0.04, 0.05, 0.08)
CAMERA_WIDE_LOOK_AT_JITTER_M = (0.04, 0.04, 0.02)
CAMERA_NOMINAL_ROLL_MAX_DEG = 4.0
CAMERA_WIDE_ROLL_MAX_DEG = 6.0

# Plateau de la table en mètres (profondeur X, largeur Y, épaisseur Z). Sa face supérieure est à Z = 0.
TABLE_DIMENSIONS_M = (0.90, 1.10, 0.10)
TABLE_CENTER_IN_BASE_M = (0.38, 0.0, TABLE_HEIGHT_IN_BASE_M - 0.5 * TABLE_DIMENSIONS_M[2])

# Réglages PhysX : gravité, fréquence, frottements et amortissements
GRAVITY_MAGNITUDE_M_S2 = 9.81
PHYSICS_STEPS_PER_SECOND = 120  # Hz
PHYSICS_STATIC_FRICTION = 0.80  # Permet de freiner les pièces pour qu'elles se stabilisent rapidement.
PHYSICS_DYNAMIC_FRICTION = 0.70
PHYSICS_RESTITUTION = 0.05  # Faible pour éviter les rebonds.
PHYSICS_LINEAR_DAMPING = 0.50
PHYSICS_ANGULAR_DAMPING = 2.50
PHYSICS_MAX_DEPENETRATION_VELOCITY_M_S = 0.5  # Limite la vitesse de séparation si deux pièces se pénètrent, pour éviter qu'elles ne soient éjectées.

# Grille 4x4 de lâcher centrée dans le champ de vision caméra (évite que les pièces du fond sortent du cadre).
DROP_GRID_X_M = (0.20, 0.27, 0.34, 0.41)
DROP_GRID_Y_M = (-0.16, -0.055, 0.055, 0.16)
DROP_CELL_XY_JITTER_M = 0.020
FREE_DROP_HEIGHT_RANGE_M = (0.09, 0.16)

# Le Support est volumineux (16 x 13 x 13,5 cm) : on le lâche le plus souvent presque droit
# et proche du centre de la caméra, en gardant au moins 22 cm entre deux Supports
SUPPORT_FLAT_DROP_PROB = 0.85
SUPPORT_FLAT_TILT_MAX_DEG = 8.0  # Angle max de basculement du Support.
SUPPORT_FLAT_CLEARANCE_RANGE_M = (0.010, 0.025)  # Hauteur de lâcher au-dessus de la table.
SUPPORT_CENTER_DROP_PROB = 0.70
SUPPORT_CENTER_X_RANGE_M = (0.23, 0.29)
SUPPORT_CENTER_Y_RANGE_M = (-0.08, 0.08)
SUPPORT_MIN_SEPARATION_M = 0.22

# Probabilité que les pièces se superposent.
STACK_ON_EXISTING_PROB = 0.50
STACK_XY_JITTER_M = 0.030  # Décalage horizontal (random entre +/- cette valeur)
STACK_GAP_M = 0.008  # Marge verticale

# Scènes négatives (table + bras + distracteurs, sans aucune pièce) pour réduire les faux positifs.
NEGATIVE_FRAME_PROB = 0.04

# Configurations d'assemblage : après la chute physique (PhysX), on place parfois un Pin dans
# un trou du Support ou une rondelle sur un Pin, puis on fige leur physique pour qu'ils ne
# retombent pas pendant le rendu. Cela permet d'entraîner YOLO sur des pièces déjà partiellement assemblées.
PIN_IN_SUPPORT_PROB = 0.14
WASHER_ON_INSERTED_PIN_PROB = 0.50
WASHER_ON_FREE_PIN_PROB = 0.06
SUPPORT_PILLAR_HOLE_X_M = 0.057
SUPPORT_PILLAR_HOLE_Y_M = 0.030
SUPPORT_PILLAR_HOLE_Z_M = 0.115
SUPPORT_PILLAR_HALF_THICKNESS_M = 0.008
PIN_SHAFT_LENGTH_M = 0.060  # Longueur de la tige du Pin (hors tête carrée).
PIN_HOLE_Z_RANGE_M = (0.018, 0.051)  # Profondeur du Pin emboité dans le support.
PIN_OUTWARD_HEAD_PROB = 0.70
PIN_HOLE_TILT_MAX_DEG = 10.0  # Angle max dans le trou.
WASHER_THICKNESS_M = PIECES_BY_NAME["washer"].bounds_max_m[2] - PIECES_BY_NAME["washer"].bounds_min_m[2]
WASHER_TILT_MAX_DEG = 6.0
WASHER_MIN_TABLE_CLEARANCE_M = 0.0155  # Rayon de la rondelle pour éviter qu'elle ne traverse la table.

# Position derrière la caméra pour cacher les pièces non choisies sans les supprimer.
INACTIVE_OBJECT_X_M = -2.0
INACTIVE_OBJECT_Z_M = 0.20

# Teintes de l'éclairage en kelvins : 2700 K pour une ampoule chaude, 6500 K pour la lumière du jour.
LIGHT_COLOR_TEMPERATURE_RANGE_K = (2700.0, 6500.0)
DOME_INTENSITY_RANGE = (130.0, 580.0)  # Évite les scènes trop sombres.
# Fenêtre : lumière directionnelle présente par moments pour obtenir des scènes contrastées.
WINDOW_LIGHT_PROB = 0.45
WINDOW_LIGHT_INTENSITY_RANGE = (400.0, 3800.0)
WINDOW_LIGHT_TILT_MAX_DEG = 70.0  # La lumière est bloquée par la table à plus de 70 degrés de la verticale.
# Plafonniers : l'intensité est divisée par sqrt(N) selon le nombre de lampes allumées pour éviter la surexposition.
# Le rayon règle la netteté des ombres : petit pour un spot, grand pour une dalle LED.
CEILING_LIGHT_COUNT = 3
CEILING_LIGHT_ON_PROB = 0.6
CEILING_LIGHT_POSITION_MIN_M = (-0.6, -1.2, 0.8)
CEILING_LIGHT_POSITION_MAX_M = (1.4, 1.2, 2.0)
CEILING_LIGHT_RADIUS_RANGE_M = (0.03, 0.40)
CEILING_LIGHT_INTENSITY_RANGE = (3000.0, 15000.0)

# Pièces en PLA : couleurs toutes identiques (monochrome), bicolores, ou indépendantes par pièce.
PLA_ROUGHNESS_RANGE = (0.25, 0.65)  # Rugosité (0 miroir, 1 mat).
COLOR_BRIGHTNESS_RANGE = (0.05, 0.95)  # Luminosité HSV des couleurs.
MONOCHROME_SCENE_PROB = 0.25
BICOLOR_SCENE_PROB = 0.15
MONOCHROME_BRIGHTNESS_RANGE = (0.25, 0.92)  # Évite les pièces quasi noires en mode monochrome.
MONOCHROME_SV_JITTER = 0.03
MONOCHROME_ROUGHNESS_JITTER = 0.05
SRGB_GAMMA = 2.2  # Permet de linéariser les couleurs sRGB pour le rendu RTX (recommandé à 2.2).

# Surface de la table : soit une couleur unie, soit une texture.
TABLE_PLAIN_PROB = 0.20
TABLE_PLAIN_DARK_PROB = 0.50
TABLE_PLAIN_DARK_BRIGHTNESS_RANGE = (0.14, 0.38)
TABLE_PLAIN_LIGHT_BRIGHTNESS_RANGE = (0.38, 0.90)
TABLE_PLAIN_SATURATION_MAX = 0.35
TABLE_PLAIN_ROUGHNESS_RANGE = (0.3, 0.9)
TABLE_TEXTURE_TILING_RANGE_PER_M = (0.5, 2.0)  # Répétitions de la texture par mètre : 0.5 étire l'image sur 2 m.
TABLE_TEXTURE_TINT_MIN = 0.65  # Plus petit facteur RGB multiplié à la texture pour varier les nuances de couleur d'un même matériau.

# Objets distracteurs (sphères, cônes et tores) pour habituer YOLO aux imprévus.
DISTRACTORS_PER_SHAPE = 2
DISTRACTOR_SCALE_RANGE_M = (0.020, 0.038)

# Robot YuMi :
# Deux postures possibles par bras : hors caméra (home) pour les ombres, ou dans le champ de vision (hover).
ROBOT_ROOT_Z_OFFSET_M = -0.10  # Compense le +10 cm de `yumi_base_link` dans l'USD pour poser le support du robot sur la table.
LEFT_ARM_HOME_RAD = (-0.86, -1.58, 1.20, 0.58, 1.10, 1.12, 0.10)
RIGHT_ARM_HOME_RAD = (0.78, -1.42, -1.32, 0.55, -1.00, 1.00, 0.70)
LEFT_ARM_HOVER_RAD = (-1.05, -1.62, 1.44, 0.55, 1.08, 0.98, 0.10)
RIGHT_ARM_HOVER_RAD = (0.96, -1.46, -1.52, 0.52, -1.00, 0.92, 0.70)
ARM_WORKSPACE_HOVER_PROB = 0.45  # Probabilité qu'un des deux bras passe dans le champ de vision.
ARM_HOME_JITTER_RAD = 0.12  # Variation aléatoire des angles en posture hors champ (en rad).
ARM_HOVER_JITTER_RAD = 0.08  # Variation aléatoire des angles dans le champ (en rad).
GRIPPER_MAX_OPENING_M = 0.025  # Ouverture max d'un doigt en m.

# Tracé 3D cyan du champ de vision caméra.
FRUSTUM_CURVE_WIDTH_M = 0.0035
FRUSTUM_CURVE_COLOR_RGB = (0.0, 0.92, 1.0)
FRUSTUM_NEAR_PLANE_DIST_M = 0.06
FRUSTUM_TABLE_OFFSET_Z_M = 0.002


@dataclass
class ReplicatorSceneHandles:
    """Références vers les prims USD, les matériaux et les éventuelles poses d'assemblage en attente."""

    camera_prim: Any
    camera_frustum_prim: Any | None
    last_camera_position_m: tuple[float, float, float]
    last_camera_look_at_m: tuple[float, float, float]
    dome_light_prim: Any
    window_light_prim: Any
    ceiling_light_prims: list[Any]
    table_prim: Any
    table_textured_materials: list[Any]
    table_plain_material: Any
    arm_link_prims_and_rest_quats: list[tuple[Any, Gf.Quatf, float, float]]
    gripper_finger_prims_and_rest_pos: list[tuple[Any, Gf.Vec3d, float]]
    piece_prims: list[tuple[PieceSpec, Any]]
    piece_materials: list[Any]
    distractor_prims: list[tuple[Any, float]]
    is_negative_frame: bool = False
    pending_pin_in_support: tuple[Any, Any, Any | None] | None = None
    pending_washer_on_free_pin: tuple[Any, Any] | None = None


def build_replicator_scene(rng: Any, enable_frustum: bool = False) -> ReplicatorSceneHandles:
    """Construit la scène USD complète avec table, caméra, robot, pièces et distracteurs.

    Args:
        rng: Générateur aléatoire `rep.rng.ReplicatorRNG`.
        enable_frustum: Crée et met à jour le tracé 3D cyan du champ de vision caméra (`--no-headless`).

    Returns:
        Un objet ReplicatorSceneHandles contenant les prims USD de la scène.

    Raises:
        FileNotFoundError: Si le dossier de textures de table est vide ou si un fichier USD (robot ou pièce) est introuvable.
    """
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    for scope_name in ("Lights", "Materials", "Pieces", "Distractors"):
        UsdGeom.Scope.Define(stage, f"/World/SDG/{scope_name}")

    physics_material = _setup_physics_scene_and_material(stage)

    lights_scope = "/World/SDG/Lights"
    dome_light = rep.functional.create.dome_light(enable_color_temperature=True, parent=lights_scope, name="DomeLight")
    window_light = rep.functional.create.distant_light(enable_color_temperature=True, parent=lights_scope, name="WindowLight")
    ceiling_lights = rep.functional.create_batch.sphere_light(
        count=CEILING_LIGHT_COUNT, enable_color_temperature=True, parent=lights_scope, name="CeilingLight"
    )
    # Avec le paramètre `normalize`, le rayon change la netteté des ombres sans changer la luminosité.
    rep.functional.modify.attribute(ceiling_lights, "inputs:normalize", True)

    table_prim = rep.functional.create.cube(
        position=TABLE_CENTER_IN_BASE_M, scale=TABLE_DIMENSIONS_M, parent="/World/SDG", name="WorkTable"
    )
    _create_table_safety_plane(stage, physics_material)
    table_textured_materials = _create_table_textured_materials()
    table_plain_material = _create_pbr_material("TablePlain", {})  # Matériau de couleur unie.

    camera_prim = rep.functional.create.camera(
        position=CAMERA_POSITION_IN_BASE_M,
        look_at=CAMERA_LOOK_AT_IN_BASE_M,
        look_at_up_axis=(0.0, 0.0, 1.0),
        focal_length=VIRTUAL_FOCAL_LENGTH_MM,
        horizontal_aperture=HORIZONTAL_APERTURE_MM,
        clipping_range=VIRTUAL_CLIPPING_RANGE_M,
        parent="/World/SDG",
        name="CameraD435i",
    )
    UsdGeom.Camera(camera_prim).GetVerticalApertureAttr().Set(VERTICAL_APERTURE_MM)
    camera_frustum_prim = None
    if enable_frustum:
        camera_frustum_prim = create_camera_frustum_viz(stage)
        update_camera_frustum_viz(camera_frustum_prim, CAMERA_POSITION_IN_BASE_M, CAMERA_LOOK_AT_IN_BASE_M)

    arm_links, gripper_fingers = load_robot_for_rendering()

    piece_prims: list[tuple[PieceSpec, Any]] = []
    piece_materials: list[Any] = []
    for piece in REGISTERED_PIECES:
        for copy_idx in range(piece.max_instances_on_table):
            prim = rep.functional.create.reference(
                usd_path=str(piece.usd_path),
                parent="/World/SDG/Pieces",
                name=f"{piece.name}_{copy_idx}",
                semantics={"class": piece.name},
            )
            _prepare_prim_ops_and_damping(prim)
            # Chaque pièce a son propre matériau PLA pour faire varier couleur et rugosité à chaque image.
            material = _create_pbr_material(f"{piece.name}_{copy_idx}_PLA", {})
            rep.functional.modify.material(prim, material)
            piece_prims.append((piece, prim))
            piece_materials.append(material)

    raw_distractors: list[Any] = []
    for creator, name in (
        (rep.functional.create_batch.sphere, "DistractorSphere"),
        (rep.functional.create_batch.cone, "DistractorCone"),
        (rep.functional.create_batch.torus, "DistractorTorus"),
    ):
        raw_distractors.extend(creator(count=DISTRACTORS_PER_SHAPE, parent="/World/SDG/Distractors", name=name))

    distractor_prims: list[tuple[Any, float]] = []
    for d_prim in raw_distractors:
        scale_m = rng.generator.uniform(*DISTRACTOR_SCALE_RANGE_M)
        _prepare_prim_ops_and_damping(d_prim, initial_scale_m=scale_m, create_rigid_body=True)
        _apply_collider_to_subtree(d_prim, physics_material, mesh_approximation="convexHull")
        distractor_prims.append((d_prim, scale_m))

    return ReplicatorSceneHandles(
        camera_prim=camera_prim,
        camera_frustum_prim=camera_frustum_prim,
        last_camera_position_m=CAMERA_POSITION_IN_BASE_M,
        last_camera_look_at_m=CAMERA_LOOK_AT_IN_BASE_M,
        dome_light_prim=dome_light,
        window_light_prim=window_light,
        ceiling_light_prims=ceiling_lights,
        table_prim=table_prim,
        table_textured_materials=table_textured_materials,
        table_plain_material=table_plain_material,
        arm_link_prims_and_rest_quats=arm_links,
        gripper_finger_prims_and_rest_pos=gripper_fingers,
        piece_prims=piece_prims,
        piece_materials=piece_materials,
        distractor_prims=distractor_prims,
    )


def randomize_scene_for_capture(
    handles: ReplicatorSceneHandles,
    rng: Any,
    allow_negative: bool = True,
) -> None:
    """Génération aléatoire de la scène avant la chute PhysX.

    Place les pièces, les lumières, le robot, la caméra et change les textures aléatoirement.
    Les pièces réservées à une configuration d'assemblage sont mises de côté ici puis
    positionnées après stabilisation via `apply_post_settle_assembly_poses`.

    Args:
        handles: Références USD de la scène.
        rng: Générateur aléatoire `rep.rng.ReplicatorRNG`.
        allow_negative: Autorise le tirage d'une scène négative (sans pièce).
    """
    sampled_pos, sampled_look_at, sampled_up = _randomize_camera_pose(handles.camera_prim, rng)
    handles.last_camera_position_m = sampled_pos
    handles.last_camera_look_at_m = sampled_look_at
    if handles.camera_frustum_prim is not None:
        update_camera_frustum_viz(handles.camera_frustum_prim, sampled_pos, sampled_look_at, up_axis=sampled_up)
    _randomize_lighting(handles, rng)
    _randomize_table_surface(handles, rng)
    _randomize_piece_plastic(handles.piece_prims, handles.piece_materials, rng)
    randomize_robot_arm_posture(handles.arm_link_prims_and_rest_quats, handles.gripper_finger_prims_and_rest_pos, rng)
    _randomize_pieces_and_distractors(handles, rng, allow_negative=allow_negative)


def load_robot_for_rendering() -> tuple[list[tuple[Any, Gf.Quatf, float, float]], list[tuple[Any, Gf.Vec3d, float]]]:
    """Initialise le robot YuMi dans la scène.

    Ni les articulations ni les collisions du robot ne sont actives, ce qui permet de téléporter 
    ses bras librement tout en gardant sa géométrie visuelle pour les ombres et les occultations.

    Returns:
        Tuple `(arm_links, gripper_fingers)`.

    Raises:
        FileNotFoundError: Si le fichier USD du robot est absent.
    """
    if not ROBOT_USD_PATH.is_file():
        raise FileNotFoundError(f"Fichier USD du robot introuvable dans : {ROBOT_USD_PATH}.")

    robot_prim = rep.functional.create.reference(
        usd_path=str(ROBOT_USD_PATH),
        position=(0.0, 0.0, ROBOT_ROOT_Z_OFFSET_M),
        parent="/World/SDG",
        name="Robot",
    )
    variant_set = robot_prim.GetVariantSets().GetVariantSet("Physics")
    if variant_set.IsValid():
        variant_set.SetVariantSelection("none")

    prims_by_name = {prim.GetName(): prim for prim in Usd.PrimRange(robot_prim)}
    link_names = [f"yumi_link_{i}_{side}" for side in ("l", "r") for i in range(1, 8)]

    arm_links: list[tuple[Any, Gf.Quatf, float, float]] = []
    for name, home_rad, hover_rad in zip(
        link_names,
        LEFT_ARM_HOME_RAD + RIGHT_ARM_HOME_RAD,
        LEFT_ARM_HOVER_RAD + RIGHT_ARM_HOVER_RAD,
    ):
        link_prim = prims_by_name[name]
        rest_quat = Gf.Quatf(link_prim.GetAttribute("xformOp:orient").Get())
        arm_links.append((link_prim, rest_quat, float(home_rad), float(hover_rad)))

    finger_specs = (
        ("gripper_l_finger_r", -1.0),
        ("gripper_l_finger_l", 1.0),
        ("gripper_r_finger_r", -1.0),
        ("gripper_r_finger_l", 1.0),
    )
    gripper_fingers: list[tuple[Any, Gf.Vec3d, float]] = []
    for name, x_sign in finger_specs:
        finger_prim = prims_by_name[name]
        rest_pos = Gf.Vec3d(finger_prim.GetAttribute("xformOp:translate").Get())
        gripper_fingers.append((finger_prim, rest_pos, x_sign))

    return arm_links, gripper_fingers


def randomize_robot_arm_posture(
    arm_links: list[tuple[Any, Gf.Quatf, float, float]],
    gripper_fingers: list[tuple[Any, Gf.Vec3d, float]],
    rng: Any,
) -> None:
    """Fait varier la position des 14 axes des bras et l'ouverture des pinces à chaque image.

    À chaque image, soit les deux bras restent hors champ en posture de repos, soit l'un des
    deux passe au-dessus de la table.

    Args:
        arm_links: Liste des maillons `(link_prim, rest_quat, home_rad, hover_rad)`.
        gripper_fingers: Liste des doigts `(finger_prim, rest_pos, x_sign)`.
        rng: Générateur aléatoire `rep.rng.ReplicatorRNG`.
    """
    draw = rng.generator.uniform(0.0, 1.0)
    hover_arm = "left" if draw < 0.5 * ARM_WORKSPACE_HOVER_PROB else ("right" if draw < ARM_WORKSPACE_HOVER_PROB else "none")

    for idx, (link_prim, rest_quat, home_rad, hover_rad) in enumerate(arm_links):
        use_hover = (idx < 7 and hover_arm == "left") or (idx >= 7 and hover_arm == "right")
        base_angle = hover_rad if use_hover else home_rad
        jitter = ARM_HOVER_JITTER_RAD if use_hover else ARM_HOME_JITTER_RAD
        half_angle = 0.5 * (base_angle + rng.generator.uniform(-jitter, jitter))
        joint_quat = Gf.Quatf(math.cos(half_angle), Gf.Vec3f(0.0, 0.0, math.sin(half_angle)))
        link_prim.GetAttribute("xformOp:orient").Set(rest_quat * joint_quat)

    openings = (
        rng.generator.uniform(0.0, GRIPPER_MAX_OPENING_M),
        rng.generator.uniform(0.0, GRIPPER_MAX_OPENING_M),
    )
    for idx, (finger_prim, rest_pos, x_sign) in enumerate(gripper_fingers):
        opening_m = openings[0 if idx < 2 else 1]
        finger_prim.GetAttribute("xformOp:translate").Set(
            Gf.Vec3d(float(rest_pos[0]) + x_sign * opening_m, float(rest_pos[1]), float(rest_pos[2]))
        )


def create_camera_frustum_viz(stage: Any) -> Any:
    """Trace le champ de vision de la caméra (masqué pendant les rendus).

    Args:
        stage: Scène USD courante.

    Returns:
        Prim USD `BasisCurves` du tracé.
    """
    curves = UsdGeom.BasisCurves.Define(stage, "/World/SDG/CameraFrustumViz")
    curves.CreateTypeAttr().Set(UsdGeom.Tokens.linear)
    curves.CreateWidthsAttr().Set([FRUSTUM_CURVE_WIDTH_M])
    curves.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curves.CreateDisplayColorAttr().Set([Gf.Vec3f(*FRUSTUM_CURVE_COLOR_RGB)])
    UsdGeom.Imageable(curves.GetPrim()).MakeInvisible()
    return curves.GetPrim()


def update_camera_frustum_viz(
    frustum_prim: Any,
    camera_pos_m: tuple[float, float, float],
    look_at_m: tuple[float, float, float],
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> None:
    """Met à jour le tracé du champ de vision caméra.

    Args:
        frustum_prim: Prim `BasisCurves` créé par `create_camera_frustum_viz`.
        camera_pos_m: Position de la caméra dans la base du robot, en mètres.
        look_at_m: Point visé sur la table dans la base du robot, en mètres.
        up_axis: Axe vertical de la caméra (incluant son roulis).
    """
    cam = np.asarray(camera_pos_m, dtype=np.float64)
    target = np.asarray(look_at_m, dtype=np.float64)
    fwd = (target - cam) / np.linalg.norm(target - cam)
    right = np.cross(fwd, np.asarray(up_axis, dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)

    tan_x = HORIZONTAL_APERTURE_MM / (2.0 * VIRTUAL_FOCAL_LENGTH_MM)
    tan_y = VERTICAL_APERTURE_MM / (2.0 * VIRTUAL_FOCAL_LENGTH_MM)
    table_z_m = TABLE_HEIGHT_IN_BASE_M + FRUSTUM_TABLE_OFFSET_Z_M

    near_corners: list[Gf.Vec3f] = []
    table_corners: list[Gf.Vec3f] = []
    for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        ray = fwd + sx * tan_x * right + sy * tan_y * up
        near_pt = cam + FRUSTUM_NEAR_PLANE_DIST_M * ray
        near_corners.append(Gf.Vec3f(*near_pt.astype(float)))
        t_hit = float(np.clip((table_z_m - cam[2]) / ray[2] if ray[2] < -1e-3 else 0.60, 0.10, 1.20))
        far_pt = cam + t_hit * ray
        table_corners.append(Gf.Vec3f(*far_pt.astype(float)))

    cam_gf = Gf.Vec3f(*cam.astype(float))
    target_gf = Gf.Vec3f(float(target[0]), float(target[1]), table_z_m)
    up_tip = cam + FRUSTUM_NEAR_PLANE_DIST_M * (fwd + 1.35 * tan_y * up)
    up_tip_gf = Gf.Vec3f(*up_tip.astype(float))

    points = [pt for corner in table_corners for pt in (cam_gf, corner)]
    points.extend([near_corners[0], near_corners[1], near_corners[2], near_corners[3], near_corners[0]])
    points.extend([near_corners[3], up_tip_gf, near_corners[2]])
    points.extend([table_corners[0], table_corners[1], table_corners[2], table_corners[3], table_corners[0]])
    points.extend([cam_gf, target_gf])

    curves = UsdGeom.BasisCurves(frustum_prim)
    curves.GetPointsAttr().Set(points)
    curves.GetCurveVertexCountsAttr().Set([2, 2, 2, 2, 5, 3, 5, 2])


def set_camera_frustum_visible(handles: ReplicatorSceneHandles, visible: bool) -> None:
    """Affiche ou masque le tracé du champ de vision de la caméra dans la fenêtre graphique."""
    if handles.camera_frustum_prim is not None:
        imageable = UsdGeom.Imageable(handles.camera_frustum_prim)
        if visible:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()


def _setup_physics_scene_and_material(stage: Any) -> UsdShade.Material:
    """Crée la scène PhysX avec gravité, détection continue des collisions (CCD) et frottements.

    La CCD évite que de petites pièces rapides (comme le Pin ou la rondelle) ne traversent la table.

    Returns:
        Le matériau PhysX `UsdShade.Material` partagé par les pièces et la table.
    """
    physics_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    physics_scene.CreateGravityMagnitudeAttr().Set(GRAVITY_MAGNITUDE_M_S2)
    physx_scene_api = PhysxSchema.PhysxSceneAPI.Apply(physics_scene.GetPrim())
    physx_scene_api.CreateEnableCCDAttr().Set(True)
    physx_scene_api.CreateTimeStepsPerSecondAttr().Set(PHYSICS_STEPS_PER_SECOND)

    shade_mat = UsdShade.Material.Define(stage, "/World/SDG/Materials/PhysicsSurfaceMaterial")
    phys_mat = UsdPhysics.MaterialAPI.Apply(shade_mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr().Set(PHYSICS_STATIC_FRICTION)
    phys_mat.CreateDynamicFrictionAttr().Set(PHYSICS_DYNAMIC_FRICTION)
    phys_mat.CreateRestitutionAttr().Set(PHYSICS_RESTITUTION)
    return shade_mat


def _create_table_safety_plane(stage: Any, physics_material: UsdShade.Material) -> None:
    """Ajoute un plan de collision infini à la hauteur de la table pour empêcher les pièces de la traverser."""
    plane = UsdGeom.Plane.Define(stage, "/World/SDG/TableCollisionPlane")
    plane.CreateAxisAttr().Set("Z")
    plane.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0.0, 0.0, float(TABLE_HEIGHT_IN_BASE_M)))
    UsdGeom.Imageable(plane.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(plane.GetPrim()).CreateCollisionEnabledAttr().Set(True)
    UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(physics_material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _apply_collider_to_subtree(root_prim: Any, physics_material: UsdShade.Material, mesh_approximation: str) -> None:
    """Active les collisions PhysX et lie le matériau de frottement sur les géométries de `root_prim`."""
    for prim in Usd.PrimRange(root_prim):
        if prim.IsA(UsdGeom.Gprim):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr().Set(True)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr().Set(mesh_approximation)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics_material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _prepare_prim_ops_and_damping(prim: Any, initial_scale_m: float | None = None, create_rigid_body: bool = False) -> None:
    """Prépare les transformations USD (translation, rotation, échelle) et l'amortissement PhysX de l'objet.

    Quand `create_rigid_body` est vrai (cas des distracteurs créés dynamiquement), ajoute aussi
    le corps rigide PhysX avec des vitesses initiales nulles.
    """
    xformable = UsdGeom.Xformable(prim)
    ops_by_name = {op.GetOpName(): op for op in xformable.GetOrderedXformOps()}
    translate_op = ops_by_name.get("xformOp:translate") or xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble)
    orient_op = ops_by_name.get("xformOp:orient") or xformable.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    scale_op = ops_by_name.get("xformOp:scale")
    if scale_op is None:
        scale_op = xformable.AddScaleOp(UsdGeom.XformOp.PrecisionFloat)
        scale_op.Set(Gf.Vec3f(1.0, 1.0, 1.0))
    if initial_scale_m is not None:
        s = float(initial_scale_m)
        scale_op.Set(Gf.Vec3d(s, s, s) if scale_op.GetAttr().GetTypeName() == "double3" else Gf.Vec3f(s, s, s))
    xformable.SetXformOpOrder([translate_op, orient_op, scale_op])

    if create_rigid_body:
        rb_api = UsdPhysics.RigidBodyAPI.Apply(prim)
        rb_api.CreateRigidBodyEnabledAttr().Set(True)
        rb_api.CreateVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        rb_api.CreateAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    physx_rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    physx_rb_api.CreateEnableCCDAttr().Set(True)
    physx_rb_api.CreateLinearDampingAttr().Set(PHYSICS_LINEAR_DAMPING)
    physx_rb_api.CreateAngularDampingAttr().Set(PHYSICS_ANGULAR_DAMPING)
    physx_rb_api.CreateMaxDepenetrationVelocityAttr().Set(PHYSICS_MAX_DEPENETRATION_VELOCITY_M_S)


def _apply_rigid_body_transform(prim: Any, origin_world: Gf.Vec3d, quat_d: Gf.Quatd, active: bool) -> None:
    """Met un objet à la position, l'orientation et l'état PhysX demandé (en remettant ses vitesses à zéro)."""
    rb_api = UsdPhysics.RigidBodyAPI(prim)
    rb_api.GetRigidBodyEnabledAttr().Set(bool(active))
    rb_api.GetVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    rb_api.GetAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))

    translate_attr = prim.GetAttribute("xformOp:translate")
    translate_attr.Set(Gf.Vec3f(origin_world) if translate_attr.GetTypeName() == "float3" else origin_world)

    orient_attr = prim.GetAttribute("xformOp:orient")
    orient_attr.Set(quat_d if orient_attr.GetTypeName() == "quatd" else Gf.Quatf(quat_d))


def _set_rigid_body_pose(
    prim: Any,
    centroid_position_m: tuple[float, float, float],
    euler_xyz_deg: tuple[float, float, float],
    local_centroid_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    active: bool = True,
) -> None:
    """Positionne une pièce par son centre (en m) et ses angles d'Euler XYZ (en degrés)."""
    rot = (
        Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), float(euler_xyz_deg[0]))
        * Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), float(euler_xyz_deg[1]))
        * Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), float(euler_xyz_deg[2]))
    )
    quat_d = rot.GetQuat()
    origin_world = Gf.Vec3d(*centroid_position_m) - quat_d.Transform(Gf.Vec3d(*local_centroid_m))
    _apply_rigid_body_transform(prim, origin_world, quat_d, active=active)


def _randomize_camera_pose(
    camera_prim: Any,
    rng: Any,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Fait varier la position, le roulis et le point visé de la caméra (avec parfois une plage élargie)."""
    gen = rng.generator
    is_wide = gen.uniform(0.0, 1.0) < CAMERA_WIDE_POSE_PROB
    pos_min = CAMERA_WIDE_POS_DELTA_MIN_M if is_wide else CAMERA_NOMINAL_POS_DELTA_MIN_M
    pos_max = CAMERA_WIDE_POS_DELTA_MAX_M if is_wide else CAMERA_NOMINAL_POS_DELTA_MAX_M
    look_jitter = CAMERA_WIDE_LOOK_AT_JITTER_M if is_wide else CAMERA_LOOK_AT_JITTER_M
    roll_max_deg = CAMERA_WIDE_ROLL_MAX_DEG if is_wide else CAMERA_NOMINAL_ROLL_MAX_DEG

    pos_delta = gen.uniform(list(pos_min), list(pos_max))
    look_delta = gen.uniform([-v for v in look_jitter], list(look_jitter))
    sampled_pos = tuple(float(CAMERA_POSITION_IN_BASE_M[i] + pos_delta[i]) for i in range(3))
    sampled_look = tuple(float(CAMERA_LOOK_AT_IN_BASE_M[i] + look_delta[i]) for i in range(3))

    # Applique un léger roulis autour de l'axe optique en inclinant l'axe "up".
    fwd = np.asarray(sampled_look, dtype=np.float64) - np.asarray(sampled_pos, dtype=np.float64)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    ortho_up = np.cross(right, fwd)
    roll_rad = math.radians(gen.uniform(-roll_max_deg, roll_max_deg))
    rolled_up = math.cos(roll_rad) * ortho_up + math.sin(roll_rad) * right
    sampled_up = tuple(float(v) for v in rolled_up)

    rep.functional.modify.pose(
        camera_prim,
        position_value=sampled_pos,
        look_at_value=sampled_look,
        look_at_up_axis=sampled_up,
        write_to_usd=True,
    )
    return sampled_pos, sampled_look, sampled_up


def _randomize_lighting(handles: ReplicatorSceneHandles, rng: Any) -> None:
    """Choisit aléatoirement une lumière ambiante, une fenêtre et des plafonniers.

    La lumière ambiante est toujours allumée, tandis que la présence et l'orientation de la fenêtre
    sont aléatoires. Au moins un plafonnier reste toujours allumé, et leur intensité est divisée
    par sqrt(N) selon le nombre de plafonniers actifs pour éviter les surexpositions.
    """
    gen = rng.generator
    ceiling = handles.ceiling_light_prims
    all_lights = [handles.dome_light_prim, handles.window_light_prim, *ceiling]
    temperatures_k = gen.uniform(*LIGHT_COLOR_TEMPERATURE_RANGE_K, size=len(all_lights))
    rep.functional.modify.attribute(all_lights, "inputs:colorTemperature", [float(t) for t in temperatures_k])
    dome_intensity = float(gen.uniform(*DOME_INTENSITY_RANGE))
    rep.functional.modify.attribute(handles.dome_light_prim, "inputs:intensity", dome_intensity)

    window_on = gen.uniform() < WINDOW_LIGHT_PROB
    rep.functional.modify.attribute(
        handles.window_light_prim,
        "inputs:intensity",
        float(gen.uniform(*WINDOW_LIGHT_INTENSITY_RANGE)) if window_on else 0.0,
    )
    window_rotation_deg = (float(gen.uniform(0.0, WINDOW_LIGHT_TILT_MAX_DEG)), 0.0, float(gen.uniform(-180.0, 180.0)))
    rep.functional.modify.pose(handles.window_light_prim, rotation_value=window_rotation_deg, write_to_usd=True)

    ceiling_on = gen.uniform(size=len(ceiling)) < CEILING_LIGHT_ON_PROB
    ceiling_on[0] = True
    active_ceiling_count = int(np.sum(ceiling_on))
    intensities = (
        gen.uniform(*CEILING_LIGHT_INTENSITY_RANGE, size=len(ceiling)) / math.sqrt(active_ceiling_count)
    ) * ceiling_on
    rep.functional.modify.attribute(ceiling, "inputs:intensity", [float(i) for i in intensities])
    radii_m = gen.uniform(*CEILING_LIGHT_RADIUS_RANGE_M, size=len(ceiling))
    rep.functional.modify.attribute(ceiling, "inputs:radius", [float(r) for r in radii_m])
    positions_m = gen.uniform(CEILING_LIGHT_POSITION_MIN_M, CEILING_LIGHT_POSITION_MAX_M, size=(len(ceiling), 3))
    rep.functional.modify.pose(ceiling, position_value=[tuple(map(float, p)) for p in positions_m], write_to_usd=True)


def _create_pbr_material(name: str, inputs: dict[str, Any]) -> Any:
    """Crée un matériau dans `/World/SDG/Materials`.

    Les images de relief et de rugosité sont déclarées en espace de couleur `raw`.
    Sans cela, RTX les lit comme une image sRGB.

    Args:
        name: Nom du prim du matériau.
        inputs: Paramètres du matériau, par exemple `{"diffuse_texture": chemin}`.

    Returns:
        Prim USD du matériau.
    """
    material = rep.functional.create.material(mdl="OmniPBR.mdl", name=name, parent="/World/SDG/Materials")
    for input_name, value in inputs.items():
        rep.functional.modify.attribute(material, input_name, value)
    shader = material.GetChild("Shader")
    for input_name in ("normalmap_texture", "reflectionroughness_texture"):
        if input_name in inputs:
            shader.GetAttribute(f"inputs:{input_name}").SetColorSpace("raw")
    return material


def _create_table_textured_materials() -> list[Any]:
    """Initialise l'ensemble des matériaux de la table (dans le dossier `TABLE_TEXTURES_DIR`).

    Définit la couleur, la normale et la rugosité de chaque texture.

    Returns:
        Prims USD des matériaux, un par texture du dossier `TABLE_TEXTURES_DIR`.

    Raises:
        FileNotFoundError: Si aucune texture n'a été trouvée dans le dossier `TABLE_TEXTURES_DIR`.
    """
    texture_dirs = sorted(path.parent for path in TABLE_TEXTURES_DIR.glob("*/color.jpg"))
    if not texture_dirs:
        raise FileNotFoundError(
            f"Aucune texture de table dans {TABLE_TEXTURES_DIR}."
        )
    return [
        _create_pbr_material(
            f"Table_{texture_dir.name}",
            {
                "diffuse_texture": str(texture_dir / "color.jpg"),
                "normalmap_texture": str(texture_dir / "normal.jpg"),
                "reflectionroughness_texture": str(texture_dir / "roughness.jpg"),
                "reflection_roughness_texture_influence": 1.0,
                "project_uvw": True,
                "world_or_object": True,
            },
        )
        for texture_dir in texture_dirs
    ]


def _hsv_to_linear_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    """Convertit un triplet HSV (sRGB) en RGB linéaire pour OmniPBR."""
    return tuple(float(c**SRGB_GAMMA) for c in colorsys.hsv_to_rgb(h, s, v))


def _sample_linear_colors(
    rng: Any,
    count: int,
    saturation_max: float = 1.0,
    brightness_range: tuple[float, float] = COLOR_BRIGHTNESS_RANGE,
) -> list[tuple[float, float, float]]:
    """Choisit des couleurs aléatoires en HSV et les linéarise pour RTX."""
    hsv = rng.generator.uniform(
        (0.0, 0.0, brightness_range[0]), (1.0, saturation_max, brightness_range[1]), size=(count, 3)
    )
    return [_hsv_to_linear_rgb(float(row[0]), float(row[1]), float(row[2])) for row in hsv]


def _randomize_table_surface(handles: ReplicatorSceneHandles, rng: Any) -> None:
    """Assigne une texture ou une couleur unie à la table."""
    gen = rng.generator
    if gen.uniform() < TABLE_PLAIN_PROB:
        material = handles.table_plain_material
        brightness_range = (
            TABLE_PLAIN_DARK_BRIGHTNESS_RANGE
            if gen.uniform() < TABLE_PLAIN_DARK_PROB
            else TABLE_PLAIN_LIGHT_BRIGHTNESS_RANGE
        )
        rep.functional.modify.attribute(
            material,
            "diffuse_color_constant",
            _sample_linear_colors(rng, 1, TABLE_PLAIN_SATURATION_MAX, brightness_range=brightness_range)[0],
        )
        rep.functional.modify.attribute(
            material, "reflection_roughness_constant", float(gen.uniform(*TABLE_PLAIN_ROUGHNESS_RANGE))
        )
    else:
        material = handles.table_textured_materials[int(gen.integers(0, len(handles.table_textured_materials)))]
        tiling = float(gen.uniform(*TABLE_TEXTURE_TILING_RANGE_PER_M))
        rep.functional.modify.attribute(material, "texture_scale", (tiling, tiling))
        rep.functional.modify.attribute(material, "texture_rotate", float(gen.uniform(0.0, 360.0)))
        rep.functional.modify.attribute(material, "texture_translate", tuple(float(t) for t in gen.uniform(size=2)))
        rep.functional.modify.attribute(
            material, "diffuse_tint", tuple(float(t) for t in gen.uniform(TABLE_TEXTURE_TINT_MIN, 1.0, size=3))
        )
    rep.functional.modify.material(handles.table_prim, material)


def _randomize_piece_plastic(
    piece_prims: list[tuple[PieceSpec, Any]],
    piece_materials: list[Any],
    rng: Any,
) -> None:
    """Assigne couleur et rugosité PLA en monochrome, bicolore ou indépendantes."""
    gen = rng.generator
    count = len(piece_materials)
    mode_draw = gen.uniform(0.0, 1.0)

    def _jittered_pla_color(bh: float, bs: float, bv: float) -> tuple[float, float, float]:
        return _hsv_to_linear_rgb(
            (bh + gen.uniform(-0.01, 0.01)) % 1.0,
            float(np.clip(bs + gen.uniform(-MONOCHROME_SV_JITTER, MONOCHROME_SV_JITTER), 0.0, 1.0)),
            float(np.clip(bv + gen.uniform(-MONOCHROME_SV_JITTER, MONOCHROME_SV_JITTER), MONOCHROME_BRIGHTNESS_RANGE[0], 0.95)),
        )

    if mode_draw < MONOCHROME_SCENE_PROB:
        base_h = gen.uniform(0.0, 1.0)
        base_s = gen.uniform(0.0, 1.0)
        base_v = gen.uniform(*MONOCHROME_BRIGHTNESS_RANGE)
        base_r = gen.uniform(*PLA_ROUGHNESS_RANGE)
        colors = [_jittered_pla_color(base_h, base_s, base_v) for _ in range(count)]
        roughness = np.clip(
            base_r + gen.uniform(-MONOCHROME_ROUGHNESS_JITTER, MONOCHROME_ROUGHNESS_JITTER, size=count),
            *PLA_ROUGHNESS_RANGE,
        )
    elif mode_draw < MONOCHROME_SCENE_PROB + BICOLOR_SCENE_PROB:
        # Mode bicolore (2 PLA) : le plus souvent le Support d'une couleur et les petites pièces d'une autre.
        hsv_pair = gen.uniform(
            (0.0, 0.0, MONOCHROME_BRIGHTNESS_RANGE[0]),
            (1.0, 1.0, MONOCHROME_BRIGHTNESS_RANGE[1]),
            size=(2, 3),
        )
        r_pair = gen.uniform(*PLA_ROUGHNESS_RANGE, size=2)
        split_by_support = gen.uniform(0.0, 1.0) < 0.70
        colors = []
        roughness_list: list[float] = []
        for piece, _ in piece_prims:
            grp = (0 if piece.name == "support" else 1) if split_by_support else int(gen.integers(0, 2))
            colors.append(_jittered_pla_color(float(hsv_pair[grp, 0]), float(hsv_pair[grp, 1]), float(hsv_pair[grp, 2])))
            roughness_list.append(
                float(np.clip(r_pair[grp] + gen.uniform(-MONOCHROME_ROUGHNESS_JITTER, MONOCHROME_ROUGHNESS_JITTER), *PLA_ROUGHNESS_RANGE))
            )
        roughness = np.asarray(roughness_list, dtype=np.float64)
    else:
        colors = _sample_linear_colors(rng, count)
        roughness = gen.uniform(*PLA_ROUGHNESS_RANGE, size=count)

    rep.functional.modify.attribute(piece_materials, "diffuse_color_constant", colors)
    rep.functional.modify.attribute(piece_materials, "reflection_roughness_constant", [float(r) for r in roughness])


def _select_balanced_active_piece_indices(
    piece_prims: list[tuple[PieceSpec, Any]],
    rng: Any,
) -> set[int]:
    """Choisit les pièces actives de l'image en prenant d'abord une pièce par classe avant d'ajouter des doublons.

    La plupart du temps on garde au moins 3 pièces (jusqu'à `PIECE_SLOT_COUNT`), mais quelques scènes
    restent volontairement peu chargées (1 à 3 pièces).
    """
    if rng.generator.uniform(0.0, 1.0) < 0.10:
        target_count = int(rng.generator.integers(1, 4))
    else:
        target_count = int(rng.generator.integers(3, PIECE_SLOT_COUNT + 1))

    by_class: dict[int, list[int]] = {}
    for idx, (piece, _) in enumerate(piece_prims):
        by_class.setdefault(piece.class_id, []).append(idx)

    class_ids = [int(cid) for cid in rng.generator.permutation(list(by_class.keys()))]
    chosen: set[int] = set()

    for cid in class_ids[:target_count]:
        chosen.add(by_class[cid].pop(0))

    while len(chosen) < target_count:
        available = [cid for cid in class_ids if by_class[cid]]
        cid = available[int(rng.generator.integers(0, len(available)))]
        chosen.add(by_class[cid].pop(0))

    return chosen


def _largest_half_extent_m(piece: PieceSpec) -> float:
    """Plus grande demi-taille de la pièce, en mètres, quelle que soit son orientation.

    On s'en sert pour facilement placer la pièce suivante au-dessus.

    Args:
        piece: Pièce concernée.

    Returns:
        Demi-taille en mètres.
    """
    half_extents_m = 0.5 * (
        np.asarray(piece.bounds_max_m, dtype=np.float64) - np.asarray(piece.bounds_min_m, dtype=np.float64)
    )
    return float(np.max(half_extents_m))


def _pick_free_drop_cell(
    cells: list[tuple[float, float]],
    cell_order: Any,
    used_cell_indices: set[int],
) -> tuple[float, float]:
    """Choisit une case encore libre de la grille 4x4 (ou la première tirée si toutes sont prises)."""
    for candidate_idx in cell_order:
        c_idx = int(candidate_idx)
        if c_idx not in used_cell_indices:
            used_cell_indices.add(c_idx)
            return cells[c_idx]
    return cells[int(cell_order[0])]


def _sample_non_overlapping_support_xy(
    cells: list[tuple[float, float]],
    cell_order: Any,
    used_cell_indices: set[int],
    placed_supports_xy: list[tuple[float, float]],
    prefer_center: bool,
    rng: Any,
) -> tuple[float, float] | None:
    """Choisit une position `(x, y)` pour un Support à au moins `SUPPORT_MIN_SEPARATION_M` des autres Supports."""
    gen = rng.generator

    def _is_clear(cx: float, cy: float) -> bool:
        return all(math.hypot(cx - sx, cy - sy) >= SUPPORT_MIN_SEPARATION_M for sx, sy in placed_supports_xy)

    if prefer_center:
        for _ in range(12):
            cx = float(gen.uniform(*SUPPORT_CENTER_X_RANGE_M))
            cy = float(gen.uniform(*SUPPORT_CENTER_Y_RANGE_M))
            if _is_clear(cx, cy):
                return cx, cy

    jitter = 0.5 * DROP_CELL_XY_JITTER_M
    for candidate_idx in cell_order:
        c_idx = int(candidate_idx)
        if c_idx in used_cell_indices:
            continue
        base_x, base_y = cells[c_idx]
        cx = float(base_x + gen.uniform(-jitter, jitter))
        cy = float(base_y + gen.uniform(-jitter, jitter))
        if _is_clear(cx, cy):
            used_cell_indices.add(c_idx)
            return cx, cy

    return None


def _drop_above_existing(
    placed_tops: list[tuple[float, float, float]],
    rng: Any,
) -> tuple[float, float, float] | None:
    """Choisit aléatoirement si la pièce doit être posée au-dessus d'un objet déjà placé.

    Dans le cas où elle est posée au-dessus d'un objet déjà placé, 
    on la déplace légèrement horizontalement de l'objet choisi.

    Args:
        placed_tops: Objets déjà posés, chaque triplet est `(x, y, z)` en mètres.
        rng: Générateur aléatoire `rep.rng.ReplicatorRNG`.

    Returns:
        `(x, y, z)` en mètres, ou `None` si on ne superpose pas.
    """
    if not placed_tops or rng.generator.uniform(0.0, 1.0) >= STACK_ON_EXISTING_PROB:
        return None
    base_x, base_y, top_z = placed_tops[int(rng.generator.integers(0, len(placed_tops)))]
    x_pos = base_x + rng.generator.uniform(-STACK_XY_JITTER_M, STACK_XY_JITTER_M)
    y_pos = base_y + rng.generator.uniform(-STACK_XY_JITTER_M, STACK_XY_JITTER_M)
    return x_pos, y_pos, float(top_z)


def _set_prim_world_pose(
    prim: Any,
    origin_world_m: np.ndarray,
    rotation_col: np.ndarray,
    active: bool = False,
) -> None:
    """Place une pièce directement par sa position monde (en m) et sa matrice de rotation 3x3."""
    origin_vec = Gf.Vec3d(float(origin_world_m[0]), float(origin_world_m[1]), float(origin_world_m[2]))
    # scipy renvoie (x, y, z, w) alors que Gf.Quatd attend (w, x, y, z).
    q_xyzw = Rotation.from_matrix(rotation_col).as_quat()
    quat_d = Gf.Quatd(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]))
    _apply_rigid_body_transform(prim, origin_vec, quat_d, active=active)


def _read_prim_world_pose(prim: Any) -> tuple[np.ndarray, np.ndarray]:
    """Lit la position monde (en m) et la matrice de rotation 3x3 d'une pièce après la chute PhysX."""
    world_mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    origin = np.array([world_mat[3][0], world_mat[3][1], world_mat[3][2]], dtype=np.float64)
    rot_col = np.array([[world_mat[c][r] for c in range(3)] for r in range(3)], dtype=np.float64)
    return origin, rot_col


def _compute_pin_in_support_local_pose(rng: Any) -> tuple[np.ndarray, np.ndarray, float]:
    """Choisi aléatoirement une pose réaliste d'un Pin inséré dans l'un des deux piliers du Support (dans le repère du Support).

    Returns:
        Tuple `(pin_origin_in_support, pin_rot_in_support, z_hole)` avec la position et l'orientation
        locales du Pin et la cote `z_hole` le long de sa tige située au milieu du trou.
    """
    gen = rng.generator
    pillar_sign = -1.0 if gen.uniform(0.0, 1.0) < 0.5 else 1.0
    head_dir_x = pillar_sign if gen.uniform(0.0, 1.0) < PIN_OUTWARD_HEAD_PROB else -pillar_sign
    hole_center = np.array(
        [pillar_sign * SUPPORT_PILLAR_HOLE_X_M, SUPPORT_PILLAR_HOLE_Y_M, SUPPORT_PILLAR_HOLE_Z_M],
        dtype=np.float64,
    )
    z_hole = gen.uniform(*PIN_HOLE_Z_RANGE_M)

    # Aligne la tige (+Z local du Pin) dans le trou, avec un léger jeu angulaire et une rotation autour de l'axe.
    base_align = Rotation.from_euler("y", 90.0 if head_dir_x > 0.0 else -90.0, degrees=True)
    tilt_rot = Rotation.from_euler(
        "yz",
        [gen.uniform(-PIN_HOLE_TILT_MAX_DEG, PIN_HOLE_TILT_MAX_DEG),
         gen.uniform(-PIN_HOLE_TILT_MAX_DEG, PIN_HOLE_TILT_MAX_DEG)],
        degrees=True,
    )
    roll_rot = Rotation.from_euler("z", gen.uniform(-180.0, 180.0), degrees=True)

    pin_rot_in_support = (tilt_rot * base_align * roll_rot).as_matrix()
    pin_origin_in_support = hole_center - pin_rot_in_support @ np.array([0.0, 0.0, z_hole], dtype=np.float64)
    return pin_origin_in_support, pin_rot_in_support, z_hole


def _place_washer_on_pin(
    washer_prim: Any,
    pin_origin_world: np.ndarray,
    pin_rot_world: np.ndarray,
    valid_z_intervals: list[tuple[float, float]],
    rng: Any,
) -> None:
    """Enfile la rondelle sur un le Pin, avec un léger jeu angulaire.

    Args:
        washer_prim: Prim USD de la rondelle à placer.
        pin_origin_world: Position monde de l'origine du Pin, en mètres.
        pin_rot_world: Matrice de rotation monde 3x3 du Pin.
        valid_z_intervals: Plages `(z_min, z_max)` disponibles le long de la tige, en mètres.
        rng: Générateur aléatoire `rep.rng.ReplicatorRNG`.
    """
    non_empty = [(lo, hi) for lo, hi in valid_z_intervals if hi > lo + 1e-4]
    if not non_empty:
        return

    gen = rng.generator
    lo, hi = non_empty[int(gen.integers(0, len(non_empty)))]
    z_w = float(gen.uniform(lo, hi))
    washer_rot_in_pin = Rotation.from_euler(
        "xyz",
        [float(gen.uniform(-WASHER_TILT_MAX_DEG, WASHER_TILT_MAX_DEG)),
         float(gen.uniform(-WASHER_TILT_MAX_DEG, WASHER_TILT_MAX_DEG)),
         float(gen.uniform(-180.0, 180.0))],
        degrees=True,
    ).as_matrix()

    # Aligne la rondelle avec le Pin.
    half_h = np.array([0.0, 0.0, 0.5 * WASHER_THICKNESS_M], dtype=np.float64)
    washer_origin_in_pin = np.array([0.0, 0.0, z_w + 0.5 * WASHER_THICKNESS_M], dtype=np.float64) - washer_rot_in_pin @ half_h
    _set_prim_world_pose(
        washer_prim,
        pin_origin_world + pin_rot_world @ washer_origin_in_pin,
        pin_rot_world @ washer_rot_in_pin,
        active=False,
    )


def apply_post_settle_assembly_poses(handles: ReplicatorSceneHandles, rng: Any) -> None:
    """Place le Pin dans le Support ou la rondelle une fois la chute PhysX terminée."""
    if handles.pending_pin_in_support is not None:
        support_prim, pin_prim, washer_prim = handles.pending_pin_in_support
        sup_origin, sup_rot = _read_prim_world_pose(support_prim)
        pin_origin_sup, pin_rot_sup, z_hole = _compute_pin_in_support_local_pose(rng)
        pin_origin_world = sup_origin + sup_rot @ pin_origin_sup
        pin_rot_world = sup_rot @ pin_rot_sup
        _set_prim_world_pose(pin_prim, pin_origin_world, pin_rot_world, active=False)

        if washer_prim is not None:
            # Deux zones libres possibles sur la tige : côté pointe ou côté tête, sans toucher le pilier.
            tip_segment = (0.001, z_hole - SUPPORT_PILLAR_HALF_THICKNESS_M - WASHER_THICKNESS_M - 0.001)
            head_segment = (
                z_hole + SUPPORT_PILLAR_HALF_THICKNESS_M + 0.001,
                PIN_SHAFT_LENGTH_M - WASHER_THICKNESS_M - 0.001,
            )
            _place_washer_on_pin(washer_prim, pin_origin_world, pin_rot_world, [tip_segment, head_segment], rng)

    if handles.pending_washer_on_free_pin is not None:
        pin_prim, washer_prim = handles.pending_washer_on_free_pin
        pin_origin_world, pin_rot_world = _read_prim_world_pose(pin_prim)
        # Garde la portion de tige assez haute pour que la rondelle ne traverse pas la table.
        z_candidates = np.linspace(0.002, PIN_SHAFT_LENGTH_M - WASHER_THICKNESS_M - 0.002, 12)
        valid_z = [
            float(z_val)
            for z_val in z_candidates
            if float((pin_origin_world + pin_rot_world @ np.array([0.0, 0.0, z_val + 0.5 * WASHER_THICKNESS_M]))[2])
            >= TABLE_HEIGHT_IN_BASE_M + WASHER_MIN_TABLE_CLEARANCE_M
        ]
        if valid_z:
            _place_washer_on_pin(washer_prim, pin_origin_world, pin_rot_world, [(min(valid_z), max(valid_z) + 1e-3)], rng)


def _randomize_pieces_and_distractors(
    handles: ReplicatorSceneHandles,
    rng: Any,
    allow_negative: bool = True,
) -> None:
    """Prépare les pièces et les distracteurs pour la chute PhysX.

    Selon le tirage, la scène peut être vide (image négative) ou contenir un ensemble équilibré
    de pièces. Lorsqu'un Pin doit être inséré dans le Support, lui et l'éventuelle rondelle
    associée sont mis de côté derrière la caméra pendant la chute puis placés après stabilisation
    par `apply_post_settle_assembly_poses`. Les autres pièces sont posées sur la grille ou
    empilées au-dessus d'une pièce déjà placée.
    """
    piece_prims = handles.piece_prims
    distractor_prims = handles.distractor_prims
    gen = rng.generator

    handles.is_negative_frame = False
    handles.pending_pin_in_support = None
    handles.pending_washer_on_free_pin = None

    cells = [(gx, gy) for gx in DROP_GRID_X_M for gy in DROP_GRID_Y_M]
    cell_order = gen.permutation(len(cells))
    used_cell_indices: set[int] = set()
    placed_tops: list[tuple[float, float, float]] = []
    placed_supports_xy: list[tuple[float, float]] = []

    if allow_negative and gen.uniform(0.0, 1.0) < NEGATIVE_FRAME_PROB:
        handles.is_negative_frame = True
        chosen_indices: set[int] = set()
    else:
        chosen_indices = _select_balanced_active_piece_indices(piece_prims, rng)

    # Planifie les pièces posées en assemblage après la chute PhysX (mises de côté pendant la chute).
    active_by_name: dict[str, list[int]] = {}
    for idx, (piece, _) in enumerate(piece_prims):
        if idx in chosen_indices:
            active_by_name.setdefault(piece.name, []).append(idx)

    parked_for_assembly: set[int] = set()
    flat_support_idx: int | None = None
    if ("support" in active_by_name and "pin" in active_by_name and gen.uniform(0.0, 1.0) < PIN_IN_SUPPORT_PROB):
        flat_support_idx = active_by_name["support"][0]
        pin_idx = active_by_name["pin"][0]
        parked_for_assembly.add(pin_idx)
        washer_prim = None
        if "washer" in active_by_name and gen.uniform(0.0, 1.0) < WASHER_ON_INSERTED_PIN_PROB:
            washer_idx = active_by_name["washer"][0]
            parked_for_assembly.add(washer_idx)
            washer_prim = piece_prims[washer_idx][1]
        handles.pending_pin_in_support = (piece_prims[flat_support_idx][1], piece_prims[pin_idx][1], washer_prim)
    elif ("pin" in active_by_name and "washer" in active_by_name and gen.uniform(0.0, 1.0) < WASHER_ON_FREE_PIN_PROB):
        pin_idx = active_by_name["pin"][0]
        washer_idx = active_by_name["washer"][0]
        # On laisse la rondelle tomber normalement :
        # si le Pin est assez haut pour que la rondelle ne traverse pas la table, elle sera enfilée dessus.
        handles.pending_washer_on_free_pin = (piece_prims[pin_idx][1], piece_prims[washer_idx][1])

    def _park_piece(prim: Any, idx: int, local_centroid: tuple[float, float, float]) -> None:
        _set_rigid_body_pose(
            prim,
            (INACTIVE_OBJECT_X_M, float(idx) * 0.20, INACTIVE_OBJECT_Z_M),
            (0.0, 0.0, 0.0),
            local_centroid_m=local_centroid,
            active=False,
        )

    for idx, (piece, prim) in enumerate(piece_prims):
        local_centroid = tuple(float(c) for c in piece_centroid_local(piece))
        if idx not in chosen_indices or idx in parked_for_assembly:
            _park_piece(prim, idx, local_centroid)
            continue

        half_extent_m = _largest_half_extent_m(piece)
        # On empile pas les supports sur les autres pièces.
        stacked_on = None if piece.name == "support" else _drop_above_existing(placed_tops, rng)
        if stacked_on is not None:
            x_pos, y_pos, top_z = stacked_on
            z_pos = top_z + half_extent_m + STACK_GAP_M
            euler_deg = tuple(float(a) for a in gen.uniform(-180.0, 180.0, size=3))
        else:
            if piece.name == "support":
                support_xy = _sample_non_overlapping_support_xy(
                    cells=cells,
                    cell_order=cell_order,
                    used_cell_indices=used_cell_indices,
                    placed_supports_xy=placed_supports_xy,
                    prefer_center=(idx == flat_support_idx or gen.uniform(0.0, 1.0) < SUPPORT_CENTER_DROP_PROB),
                    rng=rng,
                )
                if support_xy is None:
                    _park_piece(prim, idx, local_centroid)
                    continue
                x_pos, y_pos = support_xy
                placed_supports_xy.append((x_pos, y_pos))
            else:
                base_x, base_y = _pick_free_drop_cell(cells, cell_order, used_cell_indices)
                x_pos = base_x + gen.uniform(-DROP_CELL_XY_JITTER_M, DROP_CELL_XY_JITTER_M)
                y_pos = base_y + gen.uniform(-DROP_CELL_XY_JITTER_M, DROP_CELL_XY_JITTER_M)

            force_flat = idx == flat_support_idx
            if piece.name == "support" and (force_flat or gen.uniform(0.0, 1.0) < SUPPORT_FLAT_DROP_PROB):
                z_pos = (
                    TABLE_HEIGHT_IN_BASE_M
                    + local_centroid[2]
                    + gen.uniform(*SUPPORT_FLAT_CLEARANCE_RANGE_M)
                )
                euler_deg = (
                    gen.uniform(-SUPPORT_FLAT_TILT_MAX_DEG, SUPPORT_FLAT_TILT_MAX_DEG),
                    gen.uniform(-SUPPORT_FLAT_TILT_MAX_DEG, SUPPORT_FLAT_TILT_MAX_DEG),
                    gen.uniform(-180.0, 180.0),
                )
            else:
                z_pos = gen.uniform(*FREE_DROP_HEIGHT_RANGE_M)
                euler_deg = tuple(float(a) for a in gen.uniform(-180.0, 180.0, size=3))

        _set_rigid_body_pose(prim, (x_pos, y_pos, z_pos), euler_deg, local_centroid_m=local_centroid, active=True)
        placed_tops.append((x_pos, y_pos, z_pos + half_extent_m))

    active_distractors = int(gen.integers(0, len(distractor_prims) + 1))
    for rank, d_idx in enumerate(gen.permutation(len(distractor_prims))):
        d_prim, half_extent_m = distractor_prims[int(d_idx)]
        if rank < active_distractors:
            stacked_on = _drop_above_existing(placed_tops, rng)
            if stacked_on is not None:
                x_pos, y_pos, top_z = stacked_on
                z_pos = top_z + half_extent_m + STACK_GAP_M
            else:
                base_x, base_y = _pick_free_drop_cell(cells, cell_order, used_cell_indices)
                x_pos = base_x + gen.uniform(-DROP_CELL_XY_JITTER_M, DROP_CELL_XY_JITTER_M)
                y_pos = base_y + gen.uniform(-DROP_CELL_XY_JITTER_M, DROP_CELL_XY_JITTER_M)
                z_pos = gen.uniform(*FREE_DROP_HEIGHT_RANGE_M)
            euler_deg = tuple(float(a) for a in gen.uniform(-180.0, 180.0, size=3))
            _set_rigid_body_pose(d_prim, (x_pos, y_pos, z_pos), euler_deg, active=True)
            placed_tops.append((x_pos, y_pos, z_pos + half_extent_m))
        else:
            _set_rigid_body_pose(
                d_prim,
                (INACTIVE_OBJECT_X_M, -0.20 - float(rank) * 0.15, INACTIVE_OBJECT_Z_M),
                (0.0, 0.0, 0.0),
                active=False,
            )

    rep.functional.randomizer.display_color([d_prim for d_prim, _ in distractor_prims], rng=rng)
