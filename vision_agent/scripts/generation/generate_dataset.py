"""Génération du jeu de données synthétique pour YOLO26-Pose dans Isaac Sim.

Ce script démarre Isaac Sim, construit la scène avec la table, le robot et les pièces (`scene.py`), 
puis utilise Replicator et `YoloPoseWriter` (`yolo_writer.py`) pour produire les images et les
étiquettes des ensembles `train` et `val`, suivis du fichier `dataset.yaml`.

À chaque image, la scène est tirée au hasard (caméra, éclairage, posture du robot,
textures et position des pièces), PhysX laisse tomber les pièces pour qu'elles se
stabilisent naturellement, quelques configurations partiellement assemblées peuvent être
placées après la chute, puis il enregistre une image avec du Path Tracing. 
On peut reprendre une génération interrompue (`--resume`) ou d'ouvrir Isaac Sim en
mode fenêtré (`--no-headless`).
"""

import argparse
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

VISION_ROOT = Path(__file__).resolve().parents[2]
if str(VISION_ROOT) not in sys.path:
    sys.path.insert(0, str(VISION_ROOT))

from configs.camera import CAMERA_HEIGHT_PX, CAMERA_WIDTH_PX
from configs.paths import DEFAULT_DATASET_DIR
from configs.pieces import KEYPOINT_COUNT, REGISTERED_PIECES, YOLO_KEYPOINT_VALUES

# Pas de physique à 60 Hz : fait tomber les pièces.
PHYSICS_SETTLE_STEP_DT_S = 1.0 / 60.0
# Réglages du rendu : DLSS Quality (2) sert surtout pour l'aperçu interactif (--no-headless),
# les captures finales étant faites en Path Tracing.
DLSS_QUALITY_MODE = 2
PATHTRACING_SPP_PER_SUBFRAME = 4
# Mises à jour à vide au démarrage pour laisser le moteur de rendu s'initialiser.
RENDERER_WARMUP_UPDATES = 4
# Nombre d'essaie de génération s'il n'y a pas de pièce visible.
MAX_STEP_ATTEMPTS_MULTIPLIER = 3


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--train-frames", type=int, default=2000, help="Nombre d'images train.")
    parser.add_argument("--val-frames", type=int, default=300, help="Nombre d'images val.")
    parser.add_argument("--rt-subframes", type=int, default=16, help="Sous-trames RTX par capture.")
    parser.add_argument("--physics-steps", type=int, default=20, help="Pas PhysX par capture.")
    parser.add_argument("--seed", type=int, default=42, help="Seed pour l'aléatoire.")
    parser.add_argument("--resume", action="store_true", help="Reprend la génération sans effacer les images existantes.")
    parser.add_argument("--no-headless", action="store_true", help="Ouvre Isaac Sim en mode interactif.")
    return parser.parse_args()


def _count_existing_split_frames(output_dir: Path, split_name: str) -> int:
    """Compte les images et étiquettes déjà présentes dans `split_name`."""
    img_dir = output_dir / "images" / split_name
    lbl_dir = output_dir / "labels" / split_name
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return 0
    return min(sum(1 for _ in img_dir.glob("*.png")), sum(1 for _ in lbl_dir.glob("*.txt")))


def _clean_previous_dataset_files(output_dir: Path, train_frames: int, val_frames: int) -> None:
    """Supprime les images, étiquettes, caches Ultralytics et aperçus des sous-ensembles qui vont être régénérés."""
    splits = [name for name, count in (("train", train_frames), ("val", val_frames)) if count > 0]
    for split_name in splits:
        for subdir in (output_dir / "images" / split_name, output_dir / "labels" / split_name):
            if subdir.is_dir():
                shutil.rmtree(subdir)
        cache_file = output_dir / "labels" / f"{split_name}.cache"
        if cache_file.is_file():
            cache_file.unlink()

    preview_dir = output_dir / "preview"
    if preview_dir.is_dir() and splits:
        shutil.rmtree(preview_dir)


def write_ultralytics_dataset_yaml(output_dir: Path) -> Path:
    """Crée le fichier `dataset.yaml` attendu par Ultralytics (chemins, classes et format 9x3 des points clés).

    Args:
        output_dir: Dossier racine du jeu de données.

    Returns:
        Chemin vers le fichier `dataset.yaml` créé.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / "dataset.yaml"
    names_lines = "\n".join(f"  {piece.class_id}: {piece.name}" for piece in REGISTERED_PIECES)
    content = (
        f"path: {output_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"kpt_shape:\n"
        f"- {KEYPOINT_COUNT}\n"
        f"- {YOLO_KEYPOINT_VALUES}\n"
        f"names:\n"
        f"{names_lines}\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
    return yaml_path


def _format_clock(duration_s: float) -> str:
    """Met une durée en secondes au format `HH:MM:SS`."""
    total_seconds = max(0, int(duration_s))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _print_generation_stats(
    split_name: str,
    written: int,
    frame_count: int,
    elapsed_s: float,
    session_written: int,
) -> None:
    """Affiche l'avancement, le temps écoulé et l'estimation restante du sous-ensemble en cours.

    Args:
        split_name: Nom du sous-ensemble (`train` ou `val`).
        written: Nombre total d'images déjà écrites (images reprises incluses).
        frame_count: Objectif total d'images pour ce sous-ensemble.
        elapsed_s: Temps écoulé depuis le début de la session sur ce sous-ensemble, en secondes.
        session_written: Images générées pendant cette session uniquement (pour estimer la vitesse réelle).
    """
    seconds_per_frame = elapsed_s / max(1, session_written)
    remaining_s = seconds_per_frame * max(0, frame_count - written)
    print(
        f"{split_name.capitalize()} :\n"
        f"Images générées : {written} / {frame_count}\n"
        f"Temps écoulé : {_format_clock(elapsed_s)}\n"
        f"Temps restant : {_format_clock(remaining_s)}\n"
        f"Temps moyen par image : {seconds_per_frame:.1f} s\n",
        flush=True,
    )


def _randomize_and_settle_scene(
    simulation_app: Any,
    timeline: Any,
    selection: Any,
    physx: Any,
    scene_handles: Any,
    rng: Any,
    physics_steps: int,
    allow_negative: bool = True,
    render_physics_steps: bool = False,
) -> None:
    """Tire une nouvelle scène au hasard, stabilise les pièces avec PhysX puis place les assemblages.

    En mode sans fenêtre, la simulation physique avance directement par pas de 60 Hz sans
    déclencher de rendu RTX à chaque étape, ce qui accélère nettement la génération. En mode
    fenêtré, on laisse le rendu pendant les pas de physique pour pouvoir voir la chute.
    """
    from scripts.generation import scene

    if not timeline.is_stopped():
        timeline.stop()
        if render_physics_steps:
            simulation_app.update()

    if not render_physics_steps:
        physx.reset_simulation()

    scene.randomize_scene_for_capture(scene_handles, rng, allow_negative=allow_negative)
    selection.clear_selected_prim_paths()  # Évite les contours orange de sélection

    if render_physics_steps:
        timeline.play()
        for _ in range(max(0, physics_steps)):
            simulation_app.update()
        timeline.pause()
    elif physics_steps > 0:
        physx.start_simulation()
        for step_idx in range(physics_steps):
            physx.update_simulation(PHYSICS_SETTLE_STEP_DT_S, step_idx * PHYSICS_SETTLE_STEP_DT_S)
        physx.update_transformations(True, True, False, False)

    # Les assemblages partiels (Pin dans un trou du Support, rondelle sur un Pin) sont placés
    # après PhysX pour garantir un emboîtement propre sans que la physique ne les éjecte.
    scene.apply_post_settle_assembly_poses(scene_handles, rng)


def _run_interactive_inspection_loop(
    simulation_app: Any,
    timeline: Any,
    selection: Any,
    scene_handles: Any,
    rng: Any,
    physics_steps: int,
    need_initial_scene: bool,
) -> None:
    """Mode interactife en `--no-headless`.

    Permet de générer de nouvelles scènes aléatoires avec `ESPACE` ou `R` et de quitter avec `ÉCHAP` (après la génération d'image).
    """
    import carb.input
    import omni.appwindow
    from scripts.generation import scene

    scene.set_camera_frustum_visible(scene_handles, True)
    state = {"pending_step": need_initial_scene, "should_exit": False, "scene_count": 0}

    def _on_keyboard_event(event: Any, *_args: Any, **_kwargs: Any) -> bool:
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input in (carb.input.KeyboardInput.SPACE, carb.input.KeyboardInput.R):
                state["pending_step"] = True
            elif event.input == carb.input.KeyboardInput.ESCAPE:
                state["should_exit"] = True
        return True

    app_window = omni.appwindow.get_default_app_window()
    keyboard = app_window.get_keyboard() if app_window is not None else None
    input_iface = carb.input.acquire_input_interface()
    keyboard_sub = input_iface.subscribe_to_keyboard_events(keyboard, _on_keyboard_event) if keyboard else None

    print(
        "\n[Mode interactife (--no-headless)]\n"
        "Lorsque la fenêtre est sélectionnée :\n"
        "  - Appuyez sur [ESPACE] ou [R] pour générer une nouvelle scène.\n"
        "  - Appuyez sur [ÉCHAP] ou fermez la fenêtre pour quitter.\n"
    )

    try:
        while simulation_app.is_running() and not state["should_exit"]:
            if state["pending_step"]:
                state["pending_step"] = False
                state["scene_count"] += 1
                _randomize_and_settle_scene(
                    simulation_app=simulation_app,
                    timeline=timeline,
                    selection=selection,
                    physx=None,
                    scene_handles=scene_handles,
                    rng=rng,
                    physics_steps=physics_steps,
                    render_physics_steps=True,
                )
                scene.set_camera_frustum_visible(scene_handles, True)
                pos = scene_handles.last_camera_position_m
                look = scene_handles.last_camera_look_at_m
                horiz = math.hypot(look[0] - pos[0], look[1] - pos[1])
                pitch_deg = math.degrees(math.atan2(horiz, max(1e-6, pos[2] - look[2])))
                print(
                    f"Scène {state['scene_count']} :\n"
                    f"Caméra : ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) m\n"
                    f"Cible : ({look[0]:.3f}, {look[1]:.3f}, {look[2]:.3f}) m\n"
                    f"Inclinaison Caméra : {pitch_deg:.1f} deg\n",
                    flush=True,
                )
            simulation_app.update()
    finally:
        if keyboard_sub is not None and keyboard is not None:
            input_iface.unsubscribe_to_keyboard_events(keyboard, keyboard_sub)


def main() -> None:
    """Lance Isaac Sim, génère les ensembles `train` et `val`, puis ferme l'application.

    Si `--no-headless` est actif, ouvre le mode interactif une fois la génération terminée.
    """
    args = parse_arguments()

    from isaacsim import SimulationApp

    simulation_app = SimulationApp(
        launch_config={"headless": not args.no_headless, "renderer": "RealTimePathTracing"}
    )

    try:
        import carb.settings
        import omni.kit.viewport.utility as vp_utils
        import omni.physx
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd

        from scripts.generation import scene
        from scripts.generation.yolo_writer import YoloPoseWriter

        usd_context = omni.usd.get_context()
        usd_context.new_stage()
        selection = usd_context.get_selection()
        physx = omni.physx.get_physx_interface()

        rep.orchestrator.set_capture_on_play(False)
        settings = carb.settings.get_settings()
        settings.set("rtx/post/dlss/execMode", DLSS_QUALITY_MODE)
        settings.set("/rtx/pathtracing/spp", PATHTRACING_SPP_PER_SUBFRAME)
        settings.set("/rtx/pathtracing/totalSpp", PATHTRACING_SPP_PER_SUBFRAME * (max(1, args.rt_subframes) + 2))
        timeline = omni.timeline.get_timeline_interface()

        if args.resume:
            for split_name in ("train", "val"):
                cache_file = args.output_dir / "labels" / f"{split_name}.cache"
                if cache_file.is_file():
                    cache_file.unlink()
        existing_train = _count_existing_split_frames(args.output_dir, "train") if args.resume else 0
        existing_val = _count_existing_split_frames(args.output_dir, "val") if args.resume else 0
        # En reprise (--resume), on décale la seed selon les images déjà produites pour ne pas créer les mêmes scènes.
        rng = rep.rng.ReplicatorRNG(seed=args.seed + existing_train + existing_val)
        scene_handles = scene.build_replicator_scene(rng=rng, enable_frustum=args.no_headless)

        selection.clear_selected_prim_paths()  # Évite les contours orange de sélection
        for _ in range(RENDERER_WARMUP_UPDATES):
            simulation_app.update()

        viewport = vp_utils.get_active_viewport() if args.no_headless else None
        viewport_window = vp_utils.get_active_viewport_window()
        settings.set("/rtx/rendermode", "RayTracedLighting" if args.no_headless else "PathTracing")

        total_requested = max(0, args.train_frames) + max(0, args.val_frames)
        if total_requested > 0:
            # En mode sans fenêtre, supprime le viewport par défaut inutile pour éviter une double consommation de performances.
            if not args.no_headless and viewport_window is not None:
                viewport_window.destroy()
                simulation_app.update()

            render_product = rep.create.render_product(
                scene_handles.camera_prim,
                (CAMERA_WIDTH_PX, CAMERA_HEIGHT_PX),
                name="D435iRenderProduct",
            )

            rep.WriterRegistry.register(YoloPoseWriter)
            if not args.resume:
                _clean_previous_dataset_files(args.output_dir, args.train_frames, args.val_frames)
            writer: YoloPoseWriter = rep.writers.get("YoloPoseWriter")
            writer.initialize(output_dir=str(args.output_dir.resolve()), split_name="train")
            writer.attach([render_product])

            generation_started_s = time.perf_counter()
            for split_name, frame_count, existing_count in (
                ("train", args.train_frames, existing_train),
                ("val", args.val_frames, existing_val),
            ):
                if frame_count <= 0:
                    continue
                if existing_count >= frame_count:
                    print(f"{split_name.capitalize()} : déjà complet ({existing_count}/{frame_count}).\n", flush=True)
                    continue
                writer.set_split(split_name, start_frame_id=existing_count)
                split_started_s = time.perf_counter()
                reported_count = existing_count
                remaining_to_generate = frame_count - existing_count
                if existing_count > 0:
                    print(
                        f"{split_name.capitalize()} : Reprise en {existing_count} / {frame_count} "
                        f"({remaining_to_generate} images restantes).\n",
                        flush=True,
                    )
                else:
                    print(f"{split_name.capitalize()} : Génération de {frame_count} images.\n", flush=True)
                max_attempts = remaining_to_generate * MAX_STEP_ATTEMPTS_MULTIPLIER
                attempts = 0
                while writer.written_frame_count < frame_count and attempts < max_attempts:
                    attempts += 1
                    _randomize_and_settle_scene(
                        simulation_app=simulation_app,
                        timeline=timeline,
                        selection=selection,
                        physx=physx,
                        scene_handles=scene_handles,
                        rng=rng,
                        physics_steps=args.physics_steps,
                        # Les scènes sans pièce ne servent qu'à l'entraînement.
                        allow_negative=(split_name == "train"),
                        render_physics_steps=args.no_headless,
                    )

                    # En mode fenêtré, masque le cône de caméra et bascule temporairement en Path Tracing pour la capture.
                    if args.no_headless:
                        scene.set_camera_frustum_visible(scene_handles, False)
                        if viewport is not None:
                            viewport.updates_enabled = False
                        settings.set("/rtx/rendermode", "PathTracing")

                    # Chaque image étant une scène distincte, on réinitialise l'historique DLSS pour éviter les traînées.
                    settings.set("/rtx-transient/post/dlss/forceParamReset", True)
                    simulation_app.update()  # Synchronise les positions des pièces avec les tampons GPU

                    writer.arm_next_capture(allow_empty=scene_handles.is_negative_frame)
                    rep.orchestrator.step(rt_subframes=args.rt_subframes, delta_time=0.0, pause_timeline=True)

                    if args.no_headless:
                        settings.set("/rtx/rendermode", "RayTracedLighting")
                        if viewport is not None:
                            viewport.updates_enabled = True
                        scene.set_camera_frustum_visible(scene_handles, True)

                    written = writer.written_frame_count
                    if written > reported_count:
                        reported_count = written
                        _print_generation_stats(
                            split_name,
                            written,
                            frame_count,
                            time.perf_counter() - split_started_s,
                            session_written=written - existing_count,
                        )

                if writer.written_frame_count < frame_count:
                    raise RuntimeError(
                        f"Génération incomplète ({split_name}) : {writer.written_frame_count}/{frame_count} après {attempts} essais."
                    )

            rep.orchestrator.wait_until_complete()
            writer.detach()
            render_product.destroy()

            yaml_path = write_ultralytics_dataset_yaml(args.output_dir)
            total_elapsed_s = time.perf_counter() - generation_started_s
            print(f"Génération terminée : {yaml_path} (Temps de calcul : {_format_clock(total_elapsed_s)})")

        if args.no_headless:
            _run_interactive_inspection_loop(
                simulation_app=simulation_app,
                timeline=timeline,
                selection=selection,
                scene_handles=scene_handles,
                rng=rng,
                physics_steps=args.physics_steps,
                need_initial_scene=(total_requested == 0),
            )
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
