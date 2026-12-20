"""Enregistre les images de la caméra et leurs étiquettes au format YOLO26-Pose.

Ce programme est un writer personnalisé d'Omniverse Replicator pour la
génération du jeu de données synthétique. À chaque image générée, il récupère
les pièces visibles dans la scène, résout leurs symétries dans le repère caméra,
projette leurs 9 points clés 3D avec une précision sub-pixel puis écrit
`images/<split>/000000.png` et `labels/<split>/000000.txt` (pour `train` ou `val`).
"""

from typing import Any

import numpy as np
import omni.replicator.core as rep

from configs.pieces import (PIECES_BY_NAME, PieceSpec, canonicalize_piece_pose, piece_keypoints_local)

# Seuils de filtrage et d'annotation d'une pièce dans l'image
DEFAULT_MIN_VISIBILITY = 0.12  # Fraction visible minimale (filtre les objets quasi invisibles)
FULLY_VISIBLE_OBJECT_RATIO = 0.65  # Seuil de visibilité à partir duquel les points reçoivent le flag 2 (pleinement visible) au lieu de 1
MIN_BOX_SIDE_PX = 14.0  # Largeur et hauteur minimales de la boîte 2D en pixels
MIN_IN_FRAME_KEYPOINTS = 4  # Minimum requis par SQPnP pour reconstruire une pose 6D

# Nombre de chiffres des noms de fichiers (ex. 000000.png)
FRAME_PADDING = 6
# Seuil sur W pour ne garder que les points devant la caméra et éviter la division par zéro
CLIP_W_EPSILON = 1e-6


def project_keypoints_subpixel_normalized(
    keypoints_local: np.ndarray,
    local_to_camera_tf: np.ndarray,
    projection_matrix: np.ndarray,
    object_visibility: float,
) -> np.ndarray:
    """Projette les 9 points clés 3D d'une pièce en coordonnées 2D normalisées.

    La fonction `project_point_to_screen` d'Isaac Sim arrondit au pixel entier,
    alors que le solveur PnP a besoin d'une précision sub-pixel donc on ne l'utilise pas. 
    Les points situés derrière la caméra ou hors du cadre sont nuls `(0, 0, 0)`.

    Args:
        keypoints_local: Points clés 3D CAO dans le repère de la pièce, en mètres, forme (9, 3).
        local_to_camera_tf: Matrice row-major 4x4 de passage du repère pièce au repère caméra USD.
        projection_matrix: Matrice row-major 4x4 de projection de la caméra.
        object_visibility: Fraction visible de la pièce, comprise entre 0 et 1.

    Returns:
        Tableau de forme (9, 3) contenant `(u_norm, v_norm, visibility_flag)` dans `[0, 1]`
        pour chaque point clé (`visibility_flag` vaut 0 hors cadre, 1 si la pièce est
        partiellement cachée, 2 au-delà de `FULLY_VISIBLE_OBJECT_RATIO`).
    """
    points_h = np.column_stack((keypoints_local.astype(np.float64), np.ones(len(keypoints_local), dtype=np.float64)))
    clip = points_h @ local_to_camera_tf.astype(np.float64) @ projection_matrix.astype(np.float64)

    w = clip[:, 3]
    in_front = w > CLIP_W_EPSILON
    safe_w = np.where(in_front, w, 1.0)  # Empêche la division par zéro
    u_norm = 0.5 * (clip[:, 0] / safe_w + 1.0)
    v_norm = 0.5 * (1.0 - clip[:, 1] / safe_w)
    in_frame = in_front & (u_norm >= 0.0) & (u_norm <= 1.0) & (v_norm >= 0.0) & (v_norm <= 1.0)

    vis_flag = 2.0 if object_visibility >= FULLY_VISIBLE_OBJECT_RATIO else 1.0
    result = np.zeros((len(keypoints_local), 3), dtype=np.float64)
    result[in_frame, 0] = u_norm[in_frame]
    result[in_frame, 1] = v_norm[in_frame]
    result[in_frame, 2] = vis_flag
    return result


class YoloPoseWriter(rep.Writer):
    """Écrit les images `.png` et les étiquettes `.txt` à 9 points clés pour YOLO26-Pose.

    Comme Replicator appelle `write()` à chaque pas d'orchestration, même pendant
    la stabilisation physique PhysX, l'écriture reste bloquée tant qu'une capture
    n'a pas été armée explicitement avec `arm_next_capture()`.
    """

    RGB_ANNOTATOR = "rgb"
    BBOX_2D_ANNOTATOR = "bounding_box_2d_tight_fast"
    BBOX_3D_ANNOTATOR = "bounding_box_3d_fast"
    CAM_PARAMS_ANNOTATOR = "camera_params"

    def __init__(self, output_dir: str, split_name: str = "train") -> None:
        self.version = "1.0.0"  # Évite un avertissement de Replicator
        self.data_structure = "renderProduct"
        self.backend = rep.backends.get("DiskBackend")
        self.backend.initialize(output_dir=output_dir)

        self._split_name = split_name
        self._frame_id = 0
        self._capture_armed = False
        self._allow_empty_capture = False

        # Annotateurs activés à chaque rendu : image RGB, boîtes 2D/3D filtrées sur les prims
        # portant le type sémantique "class" (nos pièces) et paramètres de la caméra.
        self.annotators = [
            rep.AnnotatorRegistry.get_annotator(self.RGB_ANNOTATOR),
            rep.AnnotatorRegistry.get_annotator(self.BBOX_2D_ANNOTATOR, init_params={"semanticTypes": ["class"]}),
            rep.AnnotatorRegistry.get_annotator(self.BBOX_3D_ANNOTATOR, init_params={"semanticTypes": ["class"]}),
            rep.AnnotatorRegistry.get_annotator(self.CAM_PARAMS_ANNOTATOR),
        ]

    @property
    def written_frame_count(self) -> int:
        """Nombre d'images écrites dans le sous-dossier actuel."""
        return self._frame_id

    def arm_next_capture(self, allow_empty: bool = False) -> None:
        """Autorise l'écriture d'une image au prochain appel à `write()`.

        Args:
            allow_empty: Si vrai, enregistre aussi l'image lorsqu'aucune pièce valide
                n'est visible (utile pour générer des vues négatives sans étiquettes).
        """
        self._capture_armed = True
        self._allow_empty_capture = allow_empty

    def set_split(self, split_name: str, start_frame_id: int = 0) -> None:
        """Change le sous-dossier de sortie (`"train"` ou `"val"`) et règle le compteur d'images.

        Args:
            split_name: Nom du sous-dossier cible (`"train"` ou `"val"`).
            start_frame_id: Premier indice de fichier utilisé pour la numérotation.
        """
        self._split_name = split_name
        self._frame_id = start_frame_id

    def write(self, data: dict) -> None:
        """Écrit l'image et son fichier `.txt` quand une capture est armée."""
        if not self._capture_armed:
            return

        allow_empty = self._allow_empty_capture
        self._capture_armed = False
        self._allow_empty_capture = False

        for rp_data in data.get("renderProducts", {}).values():
            label_lines = self._build_yolo_lines(
                rp_data[self.BBOX_3D_ANNOTATOR],
                rp_data[self.BBOX_2D_ANNOTATOR],
                rp_data[self.CAM_PARAMS_ANNOTATOR],
            )
            if not label_lines and not allow_empty:
                continue

            stem = f"{self._frame_id:0{FRAME_PADDING}d}"
            self.backend.schedule(
                rep.functional.write_image,
                path=f"images/{self._split_name}/{stem}.png",
                data=rp_data[self.RGB_ANNOTATOR]["data"],
            )
            label_text = ("\n".join(label_lines) + "\n") if label_lines else ""
            self.backend.schedule(
                self.backend.write_blob,
                path=f"labels/{self._split_name}/{stem}.txt",
                data=label_text.encode("utf-8"),
            )
            self._frame_id += 1

    def _build_yolo_lines(
        self,
        bbox_3d_payload: dict[str, Any],
        bbox_2d_payload: dict[str, Any],
        cam_params: dict[str, Any],
    ) -> list[str]:
        """Formate les annotations des objets de l'image en lignes YOLO26-Pose.

        Chaque ligne suit le format `class_id cx cy w h u0 v0 vis0 ... u8 v8 vis8`,
        avec des coordonnées normalisées dans `[0, 1]`. Les pièces trop cachées,
        trop petites en pixels ou ayant moins de `MIN_IN_FRAME_KEYPOINTS` points
        dans le cadre sont ignorées.

        Args:
            bbox_3d_payload: Sortie de l'annotateur 3D contenant les poses et taux d'occlusion.
            bbox_2d_payload: Sortie de l'annotateur 2D fournissant les boîtes.
            cam_params: Paramètres et matrices de vue/projection de la caméra.

        Returns:
            Liste contenant une ligne d'annotation formatée par pièce retenue.
        """
        prim_paths_3d = bbox_3d_payload.get("primPaths", [])
        prim_paths_2d = bbox_2d_payload.get("primPaths", [])
        box_2d_by_prim = {
            str(prim_path): (float(row["x_min"]), float(row["y_min"]), float(row["x_max"]), float(row["y_max"]))
            for prim_path, row in zip(prim_paths_2d, bbox_2d_payload.get("data", []))
        }

        img_w, img_h = (float(cam_params["renderProductResolution"][0]), float(cam_params["renderProductResolution"][1]))
        world_to_cam_tf = np.asarray(cam_params["cameraViewTransform"], dtype=np.float64).reshape(4, 4)
        proj_matrix = np.asarray(cam_params["cameraProjection"], dtype=np.float64).reshape(4, 4)

        lines: list[str] = []
        for prim_path_raw, bbox_3d in zip(prim_paths_3d, bbox_3d_payload["data"]):
            visibility = 1.0 - abs(float(bbox_3d["occlusionRatio"]))
            if visibility < DEFAULT_MIN_VISIBILITY:
                continue

            # Les prims sont nommées sous la forme .../support_0 : on retire l'indice final.
            prim_path = str(prim_path_raw)
            piece_name = prim_path.rsplit("/", 1)[-1].rsplit("_", 1)[0].lower()
            piece_spec = PIECES_BY_NAME.get(piece_name)
            if piece_spec is None:
                continue

            # Les matrices USD étant en row-major, la composition suit l'ordre local->monde @ monde->caméra.
            local_to_world_tf = np.asarray(bbox_3d["transform"], dtype=np.float64).reshape(4, 4)
            local_to_cam_tf = _canonicalize_usd_row_major_transform(
                local_to_world_tf @ world_to_cam_tf,
                piece_spec,
            )
            keypoints_norm = project_keypoints_subpixel_normalized(
                keypoints_local=piece_keypoints_local(piece_spec),
                local_to_camera_tf=local_to_cam_tf,
                projection_matrix=proj_matrix,
                object_visibility=visibility,
            )
            if int(np.sum(keypoints_norm[:, 2] > 0.0)) < MIN_IN_FRAME_KEYPOINTS:
                continue
            box_2d_norm = _compute_normalized_2d_box(prim_path, box_2d_by_prim, keypoints_norm, img_w, img_h)
            if box_2d_norm is None:
                continue

            cx_n, cy_n, w_n, h_n = box_2d_norm
            kpt_tokens = " ".join(
                f"{keypoints_norm[k, 0]:.6f} {keypoints_norm[k, 1]:.6f} {int(keypoints_norm[k, 2])}"
                for k in range(keypoints_norm.shape[0])
            )
            lines.append(f"{piece_spec.class_id} {cx_n:.6f} {cy_n:.6f} {w_n:.6f} {h_n:.6f} {kpt_tokens}")

        return lines


def _canonicalize_usd_row_major_transform(local_to_cam_row_tf: np.ndarray, piece: PieceSpec) -> np.ndarray:
    """Résout les symétries d'une pièce dans le repère caméra USD.

    USD et Replicator stockent les matrices 4x4 en row-major (translation sur la
    dernière ligne), alors que `canonicalize_piece_pose` travaille avec une matrice
    de rotation standard en column-major. On transpose donc la rotation au début
    puis à la fin pour garder la bonne orientation avant de projeter les points clés.

    Args:
        local_to_cam_row_tf: Matrice row-major 4x4 de la pièce dans le repère caméra.
        piece: Définition de la pièce et de sa symétrie.

    Returns:
        Matrice row-major 4x4 canonique dans le même repère.
    """
    canonical_pos, canonical_rot_col = canonicalize_piece_pose(
        position_m=local_to_cam_row_tf[3, :3],
        rotation_matrix=local_to_cam_row_tf[:3, :3].T,  # Passage row-major vers column-major
        piece=piece,
    )
    canonical_row_tf = local_to_cam_row_tf.copy()
    canonical_row_tf[:3, :3] = canonical_rot_col.T  # Retour au format row-major USD
    canonical_row_tf[3, :3] = canonical_pos
    return canonical_row_tf


def _compute_normalized_2d_box(
    prim_path: str,
    box_2d_by_prim: dict[str, tuple[float, float, float, float]],
    keypoints_norm: np.ndarray,
    img_w: float,
    img_h: float,
) -> tuple[float, float, float, float] | None:
    """Calcule la boîte 2D normalisée `(cx, cy, w, h)` dans `[0, 1]`.

    Utilise en priorité la boîte 2D fournie par l'annotateur 2D de Replicator,
    ou se rabat sur l'enveloppe des points clés visibles si elle est absente.
    Retourne `None` si la boîte est plus petite que `MIN_BOX_SIDE_PX` sur un côté.

    Args:
        prim_path: Chemin USD de la pièce dans la scène.
        box_2d_by_prim: Boîtes 2D en pixels `(x_min, y_min, x_max, y_max)` indexées par `prim_path`.
        keypoints_norm: Points clés projetés, forme (9, 3).
        img_w: Largeur de l'image en pixels.
        img_h: Hauteur de l'image en pixels.

    Returns:
        Tuple `(cx, cy, w, h)` normalisé, ou `None` si la détection est trop petite ou invalide.
    """
    if prim_path in box_2d_by_prim:
        x_min, y_min, x_max, y_max = box_2d_by_prim[prim_path]
        u_min, u_max = float(np.clip(x_min / img_w, 0.0, 1.0)), float(np.clip(x_max / img_w, 0.0, 1.0))
        v_min, v_max = float(np.clip(y_min / img_h, 0.0, 1.0)), float(np.clip(y_max / img_h, 0.0, 1.0))
    else:
        visible = keypoints_norm[:, 2] > 0.0
        u_min, u_max = float(np.min(keypoints_norm[visible, 0])), float(np.max(keypoints_norm[visible, 0]))
        v_min, v_max = float(np.min(keypoints_norm[visible, 1])), float(np.max(keypoints_norm[visible, 1]))

    width_n = u_max - u_min
    height_n = v_max - v_min
    if width_n * img_w < MIN_BOX_SIDE_PX or height_n * img_h < MIN_BOX_SIDE_PX:
        return None
    return 0.5 * (u_min + u_max), 0.5 * (v_min + v_max), width_n, height_n
