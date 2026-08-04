#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


LOCKED_PAD_FRAC = 0.22
LOCKED_CONTEXT_PX = 12
LOCKED_OUTLINE_PX = 3
LOCKED_OUTLINE_GAP_PX = 2
LOCKED_MIN_PAD_PX = 12
LOCKED_OUTLINE_ALPHA = 0.85
LOCKED_REJECT_SAME_MASK_IOU = 0.95
LOCKED_MIN_OUTLINE_PIXELS = 20

LOCKED_TAG = "outline_pad022_ctx012_edge03"
LOCKED_CROP_NAME = (
    "crop_outline_nobg_outline_pad022_ctx012_edge03.jpg"
)
OUTLINED_MODE = "outlined_pair_v1"
FULL_IMAGE_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FULL_IMAGE_FALLBACK_MODES = {FULL_IMAGE_FALLBACK_MODE, VISUAL_USABILITY_FALLBACK_MODE}
SUPPORTED_VERIFICATION_MODES = {OUTLINED_MODE, *FULL_IMAGE_FALLBACK_MODES}


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            value = json.loads(line)

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected JSON object at {path}:{line_number}"
                )

            rows.append(value)

    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def normalized_text(value: Any) -> str:
    text = str(value or "").lower().strip()
    return re.sub(r"\s+", " ", text)


def load_bool_mask(path_value: Any) -> np.ndarray:
    path = Path(str(path_value)).resolve()

    if not path.exists():
        raise FileNotFoundError(path)

    value = np.load(path, allow_pickle=True)

    # Unwrap zero-dimensional object arrays if necessary.
    while (
        isinstance(value, np.ndarray)
        and value.dtype == object
        and value.ndim == 0
    ):
        value = value.item()

    if isinstance(value, dict):
        for key in ("segmentation", "mask", "masks"):
            if key in value:
                value = value[key]
                break

    mask = np.asarray(value).squeeze().astype(bool)

    if mask.ndim != 2:
        raise ValueError(
            f"Expected 2-D mask at {path}; shape={mask.shape}"
        )

    if not mask.any():
        raise ValueError(f"Empty mask: {path}")

    return mask


def mask_digest(mask: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(mask.shape).encode("utf-8"))
    digest.update(mask.tobytes())
    return digest.hexdigest()


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_renderer(builder_path: Path):
    spec = importlib.util.spec_from_file_location(
        "relcf_51_locked_renderer",
        builder_path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not import renderer from {builder_path}"
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    required = (
        "union_crop_box",
        "crop_outline_pixel_counts",
        "make_clean_nobg_crop",
        "make_boxes_only_crop",
        "make_nobg_outline_crop",
        "iou",
    )

    missing = [
        name
        for name in required
        if not hasattr(module, name)
    ]

    if missing:
        raise RuntimeError(
            f"Renderer is missing required functions: {missing}"
        )

    return module


def row_sort_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        int(row.get("manifest_index", 10**9)),
        int(row.get("candidate_rank", 10**9)),
        str(row.get("candidate_uid", "")),
    )


def make_equivalence_key(
    row: Dict[str, Any],
    subject_hash: str,
    object_hash: str,
) -> Tuple[str, ...]:
    relation_text = (
        row.get("relation")
        or row.get("predicate")
        or ""
    )

    return (
        str(Path(row["image_path"]).resolve()),
        subject_hash,
        object_hash,
        normalized_text(row.get("caption")),
        normalized_text(row.get("subject")),
        normalized_text(relation_text),
        normalized_text(row.get("object")),
        normalized_text(row.get("relation_family")),
        normalized_text(row.get("question")),
        f"pad={LOCKED_PAD_FRAC}",
        f"context={LOCKED_CONTEXT_PX}",
        f"outline={LOCKED_OUTLINE_PX}",
        f"gap={LOCKED_OUTLINE_GAP_PX}",
        f"alpha={LOCKED_OUTLINE_ALPHA}",
    )


def verification_mode(row: Dict[str, Any]) -> str:
    mode = str(row.get("verification_mode") or OUTLINED_MODE)
    if mode not in SUPPORTED_VERIFICATION_MODES:
        raise ValueError(f"Unsupported verification_mode: {mode!r}")
    return mode


def image_dimensions(path: Path) -> Tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def prepare_compatibility_fields(
    row: Dict[str, Any],
) -> Dict[str, Any]:
    prepared = dict(row)

    original_relation_id = prepared.get("relation_id")
    candidate_uid = str(prepared["candidate_uid"])

    prepared["source_dataset_relation_id"] = (
        original_relation_id
    )
    prepared["relation_id"] = candidate_uid

    prepared["predicate"] = (
        prepared.get("relation")
        or prepared.get("predicate")
    )

    prepared["subject_candidate_score"] = float(
        prepared.get(
            "subject_candidate_score",
            prepared.get("subject_entity_score", 0.0),
        )
    )
    prepared["object_candidate_score"] = float(
        prepared.get(
            "object_candidate_score",
            prepared.get("object_entity_score", 0.0),
        )
    )

    prepared["subject_grounding_source"] = str(
        prepared.get(
            "subject_grounding_source",
            prepared.get(
                "subject_source_kind",
                prepared.get("subject_source", ""),
            ),
        )
    )
    prepared["object_grounding_source"] = str(
        prepared.get(
            "object_grounding_source",
            prepared.get(
                "object_source_kind",
                prepared.get("object_source", ""),
            ),
        )
    )

    prepared["grounding_mode"] = (
        "glip_independent_sam_oneformer_exclusive_roles"
    )
    prepared["grounding_provenance_mode"] = (
        "independent_glip_supported_exact_cleaned_masks"
    )

    depth_path = (
        prepared.get("depth_path")
        or prepared.get("depth_map_path")
    )

    prepared["depth_pair_reliable"] = bool(
        depth_path
        and Path(str(depth_path)).exists()
        and math.isfinite(
            float(
                prepared.get(
                    "normalized_depth_difference",
                    0.0,
                )
            )
        )
    )

    prepared["score_reliable"] = True
    prepared["low_confidence_grounding"] = False
    prepared["grounding_warnings"] = []

    return prepared


def render_candidate(
    row: Dict[str, Any],
    crop_root: Path,
    renderer: Any,
) -> Dict[str, Any]:
    if verification_mode(row) in FULL_IMAGE_FALLBACK_MODES:
        return render_full_image_fallback_candidate(row, crop_root)

    prepared = prepare_compatibility_fields(row)

    candidate_uid = str(prepared["candidate_uid"])
    output_dir = crop_root / candidate_uid
    output_dir.mkdir(parents=True, exist_ok=True)

    image_path = Path(
        str(prepared["image_path"])
    ).resolve()

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    original_subject_path = Path(
        str(prepared["subject_mask_path"])
    ).resolve()
    original_object_path = Path(
        str(prepared["object_mask_path"])
    ).resolve()

    subject_mask = load_bool_mask(original_subject_path)
    object_mask = load_bool_mask(original_object_path)

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    expected_shape = (height, width)

    if subject_mask.shape != expected_shape:
        raise ValueError(
            f"Subject-mask shape mismatch for {candidate_uid}: "
            f"mask={subject_mask.shape}, image={expected_shape}"
        )

    if object_mask.shape != expected_shape:
        raise ValueError(
            f"Object-mask shape mismatch for {candidate_uid}: "
            f"mask={object_mask.shape}, image={expected_shape}"
        )

    subject_object_iou = float(
        renderer.iou(subject_mask, object_mask)
    )

    if subject_object_iou >= LOCKED_REJECT_SAME_MASK_IOU:
        raise ValueError(
            f"Subject and object masks are nearly identical: "
            f"IoU={subject_object_iou:.6f}"
        )

    crop_box = renderer.union_crop_box(
        subject_mask,
        object_mask,
        width,
        height,
        pad_frac=LOCKED_PAD_FRAC,
        min_pad_px=LOCKED_MIN_PAD_PX,
    )

    (
        subject_outline_pixels,
        object_outline_pixels,
    ) = renderer.crop_outline_pixel_counts(
        subject_mask,
        object_mask,
        crop_box,
        outline_px=LOCKED_OUTLINE_PX,
        gap_px=LOCKED_OUTLINE_GAP_PX,
    )

    if subject_outline_pixels < LOCKED_MIN_OUTLINE_PIXELS:
        raise ValueError(
            f"Subject outline too small: "
            f"{subject_outline_pixels} pixels"
        )

    if object_outline_pixels < LOCKED_MIN_OUTLINE_PIXELS:
        raise ValueError(
            f"Object outline too small: "
            f"{object_outline_pixels} pixels"
        )

    clean_jpg = renderer.make_clean_nobg_crop(
        image,
        subject_mask,
        object_mask,
        crop_box,
        context_px=LOCKED_CONTEXT_PX,
        transparent=False,
    )

    clean_png = renderer.make_clean_nobg_crop(
        image,
        subject_mask,
        object_mask,
        crop_box,
        context_px=LOCKED_CONTEXT_PX,
        transparent=True,
    )

    boxes_only = renderer.make_boxes_only_crop(
        image,
        subject_mask,
        object_mask,
        crop_box,
        context_px=LOCKED_CONTEXT_PX,
    )

    outline = renderer.make_nobg_outline_crop(
        image,
        subject_mask,
        object_mask,
        crop_box,
        context_px=LOCKED_CONTEXT_PX,
        outline_px=LOCKED_OUTLINE_PX,
        outline_gap_px=LOCKED_OUTLINE_GAP_PX,
        outline_alpha=LOCKED_OUTLINE_ALPHA,
    )

    clean_jpg_path = output_dir / "crop_clean_nobg.jpg"
    clean_png_path = output_dir / "crop_clean_nobg.png"
    boxes_path = output_dir / "crop_boxes_only.jpg"

    clean_outline_path = (
        output_dir
        / "crop_clean_nobg_outline_pad022_ctx012_edge03.jpg"
    )
    outline_path = output_dir / LOCKED_CROP_NAME
    alias_path = output_dir / "crop.jpg"

    local_subject_path = output_dir / "subject_mask.npy"
    local_object_path = output_dir / "object_mask.npy"
    metadata_path = output_dir / "metadata.json"

    clean_jpg.save(clean_jpg_path, quality=95)
    clean_png.save(clean_png_path)
    boxes_only.save(boxes_path, quality=95)
    outline.save(clean_outline_path, quality=95)
    outline.save(outline_path, quality=95)

    np.save(local_subject_path, subject_mask.astype(bool))
    np.save(local_object_path, object_mask.astype(bool))

    shutil.copy2(outline_path, alias_path)

    copied_subject = load_bool_mask(local_subject_path)
    copied_object = load_bool_mask(local_object_path)

    if not np.array_equal(subject_mask, copied_subject):
        raise RuntimeError(
            f"Copied subject mask differs: {candidate_uid}"
        )

    if not np.array_equal(object_mask, copied_object):
        raise RuntimeError(
            f"Copied object mask differs: {candidate_uid}"
        )

    prepared.update(
        {
            "candidate_output_dir": str(output_dir),
            "image_path_resolved": str(image_path),

            "original_subject_mask_path": str(
                original_subject_path
            ),
            "original_object_mask_path": str(
                original_object_path
            ),

            "subject_mask_path": str(local_subject_path),
            "object_mask_path": str(local_object_path),

            "crop_clean_path": str(clean_jpg_path),
            "crop_clean_transparent_path": str(
                clean_png_path
            ),
            "crop_boxes_only_path": str(boxes_path),
            "crop_mask_overlay_path": str(boxes_path),
            "crop_clean_outline_path": str(
                clean_outline_path
            ),
            "crop_path": str(outline_path),
            "crop_alias_path": str(alias_path),
            "metadata_path": str(metadata_path),

            "crop_box_px": [int(x) for x in crop_box],
            "crop_visualization_style": (
                "background_removed_mask_outline_only"
            ),
            "crop_generation_method": (
                "relcf_51_locked_style_direct_exact_cleaned_masks"
            ),
            "crop_generation_reference": (
                "relcf_51_build_standard_benchmark_"
                "outline_crops_v3.py"
            ),
            "mask_source": (
                "exact_cleaned_glip_independent_"
                "sam_oneformer_role_masks_no_resnap"
            ),

            "pad_frac": LOCKED_PAD_FRAC,
            "minimum_padding_px": LOCKED_MIN_PAD_PX,
            "mask_context_px": LOCKED_CONTEXT_PX,
            "outline_px": LOCKED_OUTLINE_PX,
            "outline_gap_px": LOCKED_OUTLINE_GAP_PX,
            "outline_alpha": LOCKED_OUTLINE_ALPHA,

            "verifier_subject_marker": (
                "red outside-only outline"
            ),
            "verifier_object_marker": (
                "blue outside-only outline"
            ),

            "subject_object_mask_iou": (
                subject_object_iou
            ),
            "subject_outline_pixels": int(
                subject_outline_pixels
            ),
            "object_outline_pixels": int(
                object_outline_pixels
            ),

            "subject_mask_sha256": mask_digest(
                subject_mask
            ),
            "object_mask_sha256": mask_digest(
                object_mask
            ),
            "locked_crop_sha256": file_digest(
                outline_path
            ),
            "direct_mask_identity_verified": True,
        }
    )

    metadata_path.write_text(
        json.dumps(
            prepared,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    return prepared


def render_full_image_fallback_candidate(
    row: Dict[str, Any],
    crop_root: Path,
) -> Dict[str, Any]:
    prepared = dict(row)
    candidate_uid = str(prepared["candidate_uid"])
    relation_id = str(prepared.get("relation_id") or prepared.get("pipeline_item_id") or "")
    mode = verification_mode(prepared)
    if mode not in FULL_IMAGE_FALLBACK_MODES:
        raise ValueError(f"Unsupported full-image fallback mode: {mode!r}")
    expected_uid = f"{relation_id}__{mode}"
    if candidate_uid != expected_uid:
        raise ValueError(f"Unexpected fallback candidate_uid: {candidate_uid!r} != {expected_uid!r}")
    if prepared.get("duplicate_pair_fabricated") is not False:
        raise ValueError(f"Fallback row must prove duplicate_pair_fabricated=false: {candidate_uid}")
    for key in ("subject_mask_path", "object_mask_path"):
        value = prepared.get(key)
        if value not in (None, "", "not_applicable"):
            raise ValueError(f"Fallback row must not claim {key}: {candidate_uid}")

    original_image_path = Path(str(prepared.get("original_image_path") or "")).resolve()
    if not original_image_path.is_file():
        raise FileNotFoundError(original_image_path)
    original_sha = str(prepared.get("original_image_sha256") or "")
    actual_original_sha = file_digest(original_image_path)
    if actual_original_sha != original_sha:
        raise ValueError(
            f"Original image SHA mismatch for {candidate_uid}: "
            f"{actual_original_sha} != {original_sha}"
        )

    stage05_root = crop_root.parent.resolve()
    extension = original_image_path.suffix or ".jpg"
    output_dir = crop_root / candidate_uid
    output_dir.mkdir(parents=True, exist_ok=True)
    fallback_dir = stage05_root / "full_image_fallback" / relation_id
    fallback_dir.mkdir(parents=True, exist_ok=True)
    copied_image_path = fallback_dir / f"{candidate_uid}{extension}"
    metadata_path = output_dir / "metadata.json"

    shutil.copy2(original_image_path, copied_image_path)
    copied_sha = file_digest(copied_image_path)
    if copied_sha != original_sha:
        raise RuntimeError(f"Copied fallback image differs from source: {candidate_uid}")

    source_width, source_height = image_dimensions(original_image_path)
    output_width, output_height = image_dimensions(copied_image_path)
    if (source_width, source_height) != (output_width, output_height):
        raise RuntimeError(f"Fallback image dimension mismatch: {candidate_uid}")

    prepared.update(
        {
            "candidate_output_dir": str(output_dir),
            "verification_mode": mode,
            "fallback_mode": True,
            "no_distinct_pair_fallback": mode == FULL_IMAGE_FALLBACK_MODE,
            "visual_usability_fallback": mode == VISUAL_USABILITY_FALLBACK_MODE,
            "rendering_applied": False,
            "full_image_copy": True,
            "subject_mask_applicable": False,
            "object_mask_applicable": False,
            "subject_mask_path": None,
            "object_mask_path": None,
            "original_subject_mask_path": None,
            "original_object_mask_path": None,
            "image_path": str(copied_image_path),
            "image_path_resolved": str(copied_image_path),
            "original_image_path": str(original_image_path),
            "original_image_sha256": original_sha,
            "rendered_or_copied_image_path": str(copied_image_path),
            "rendered_or_copied_image_sha256": copied_sha,
            "crop_path": str(copied_image_path),
            "crop_alias_path": str(copied_image_path),
            "crop_clean_path": None,
            "crop_clean_transparent_path": None,
            "crop_boxes_only_path": None,
            "crop_mask_overlay_path": None,
            "crop_clean_outline_path": None,
            "metadata_path": str(metadata_path),
            "crop_box_px": [0, 0, source_width, source_height],
            "source_width": source_width,
            "source_height": source_height,
            "output_width": output_width,
            "output_height": output_height,
            "crop_generation_method": mode,
            "crop_visualization_style": "full_image_byte_copy_no_rendering",
            "mask_source": (
                "not_applicable_visual_usability_fallback"
                if mode == VISUAL_USABILITY_FALLBACK_MODE
                else "not_applicable_no_distinct_pair_fallback"
            ),
            "verifier_subject_marker": None,
            "verifier_object_marker": None,
            "subject_object_mask_iou": None,
            "subject_outline_pixels": None,
            "object_outline_pixels": None,
            "subject_mask_sha256": None,
            "object_mask_sha256": None,
            "locked_crop_sha256": copied_sha,
            "direct_mask_identity_verified": None,
            "renderer_sha256": file_digest(Path(__file__).resolve()),
        }
    )
    metadata_path.write_text(
        json.dumps(prepared, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return prepared


def make_contact_sheet(
    rows: Sequence[Dict[str, Any]],
    output_path: Path,
) -> None:
    if not rows:
        return

    cell_width = 380
    image_height = 300
    text_height = 90
    cell_height = image_height + text_height
    columns = 4
    rows_count = math.ceil(len(rows) / columns)

    canvas = Image.new(
        "RGB",
        (columns * cell_width, rows_count * cell_height),
        "white",
    )

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    resampling = getattr(Image, "Resampling", Image)

    for index, row in enumerate(rows):
        column = index % columns
        row_index = index // columns

        left = column * cell_width
        top = row_index * cell_height

        crop = Image.open(row["crop_path"]).convert("RGB")
        crop.thumbnail(
            (cell_width - 20, image_height - 20),
            resampling.LANCZOS,
        )

        image_left = left + (cell_width - crop.width) // 2
        image_top = top + 10

        canvas.paste(crop, (image_left, image_top))

        label = (
            f"rank={row.get('candidate_rank')}  "
            f"{row.get('pair_key')}\n"
            f"{row.get('subject')} "
            f"{row.get('relation')} "
            f"{row.get('object')}\n"
            f"{row.get('candidate_uid')}"
        )

        draw.multiline_text(
            (left + 8, top + image_height + 4),
            label,
            fill="black",
            font=font,
            spacing=3,
        )

        draw.rectangle(
            [
                left,
                top,
                left + cell_width - 1,
                top + cell_height - 1,
            ],
            outline="black",
            width=1,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--builder_script", required=True)

    parser.add_argument(
        "--item_id",
        action="append",
        default=[],
        help=(
            "Optional pipeline_item_id filter. "
            "May be supplied more than once."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--contact_sheet_limit",
        type=int,
        default=80,
        help=(
            "Maximum canonical crops included in the diagnostic "
            "contact sheet. Use 0 to disable it or a negative "
            "value to include every crop."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input_jsonl).resolve()
    output_root = Path(args.output_root).resolve()
    builder_path = Path(args.builder_script).resolve()

    if output_root.exists() and args.force:
        shutil.rmtree(output_root)

    output_root.mkdir(parents=True, exist_ok=True)

    crop_root = output_root / "locked_crops"
    crop_root.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(input_path)

    requested_items = {
        str(value)
        for value in args.item_id
        if str(value).strip()
    }

    if requested_items:
        rows = [
            row
            for row in rows
            if str(row.get("pipeline_item_id"))
            in requested_items
        ]

    rows.sort(key=row_sort_key)

    if args.limit > 0:
        rows = rows[: args.limit]

    if not rows:
        raise RuntimeError("No input rows selected")

    renderer = load_renderer(builder_path)

    mask_cache: Dict[str, Tuple[np.ndarray, str]] = {}

    def cached_mask(path_value: Any) -> Tuple[np.ndarray, str]:
        resolved = str(Path(str(path_value)).resolve())

        if resolved not in mask_cache:
            mask = load_bool_mask(resolved)
            mask_cache[resolved] = (
                mask,
                mask_digest(mask),
            )

        return mask_cache[resolved]

    equivalence_groups: Dict[
        Tuple[str, ...],
        List[Dict[str, Any]],
    ] = defaultdict(list)
    fallback_groups: List[List[Dict[str, Any]]] = []

    row_hashes: Dict[str, Tuple[str, str]] = {}

    for row in rows:
        candidate_uid = str(row["candidate_uid"])
        mode = verification_mode(row)

        if mode in FULL_IMAGE_FALLBACK_MODES:
            row_hashes[candidate_uid] = ("not_applicable", "not_applicable")
            fallback_groups.append([row])
            continue

        _, subject_hash = cached_mask(
            row["subject_mask_path"]
        )
        _, object_hash = cached_mask(
            row["object_mask_path"]
        )

        row_hashes[candidate_uid] = (
            subject_hash,
            object_hash,
        )

        key = make_equivalence_key(
            row,
            subject_hash,
            object_hash,
        )

        equivalence_groups[key].append(row)

    canonical_rows: List[Dict[str, Any]] = []
    alias_rows: List[Dict[str, Any]] = []
    group_rows: List[Dict[str, Any]] = []

    sorted_groups = sorted(
        equivalence_groups.values(),
        key=lambda group: row_sort_key(
            sorted(group, key=row_sort_key)[0]
        ),
    )
    sorted_groups.extend(
        sorted(
            fallback_groups,
            key=lambda group: row_sort_key(
                sorted(group, key=row_sort_key)[0]
            ),
        )
    )

    for group_index, group in enumerate(sorted_groups):
        ordered_group = sorted(group, key=row_sort_key)
        canonical = dict(ordered_group[0])

        canonical_uid = str(canonical["candidate_uid"])
        canonical["canonical_candidate_uid"] = canonical_uid
        canonical["is_canonical_candidate"] = True
        canonical["equivalence_group_index"] = group_index
        canonical["logical_alias_count"] = len(group)

        canonical_rows.append(canonical)

        member_uids = []

        for member in ordered_group:
            logical_uid = str(member["candidate_uid"])
            member_uids.append(logical_uid)

            alias_rows.append(
                {
                    "logical_candidate_uid": logical_uid,
                    "canonical_candidate_uid": canonical_uid,
                    "pipeline_item_id": str(
                        member["pipeline_item_id"]
                    ),
                    "candidate_rank": int(
                        member["candidate_rank"]
                    ),
                    "pair_key": str(member["pair_key"]),
                    "logical_relation_id": logical_uid,
                    "is_canonical": (
                        logical_uid == canonical_uid
                    ),
                }
            )

        subject_hash, object_hash = row_hashes[
            canonical_uid
        ]

        group_rows.append(
            {
                "equivalence_group_index": group_index,
                "canonical_candidate_uid": canonical_uid,
                "logical_row_count": len(group),
                "logical_candidate_uids": member_uids,
                "verification_mode": verification_mode(canonical),
                "image_path": str(
                    Path(canonical["image_path"]).resolve()
                ),
                "subject_mask_sha256": subject_hash,
                "object_mask_sha256": object_hash,
                "caption": canonical.get("caption"),
                "subject": canonical.get("subject"),
                "relation": (
                    canonical.get("relation")
                    or canonical.get("predicate")
                ),
                "object": canonical.get("object"),
                "relation_family": canonical.get(
                    "relation_family"
                ),
            }
        )

    rendered_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for index, row in enumerate(canonical_rows, start=1):
        try:
            rendered = render_candidate(
                row=row,
                crop_root=crop_root,
                renderer=renderer,
            )
            rendered_rows.append(rendered)

        except Exception as exc:
            failures.append(
                {
                    "candidate_uid": row.get(
                        "candidate_uid"
                    ),
                    "pipeline_item_id": row.get(
                        "pipeline_item_id"
                    ),
                    "candidate_rank": row.get(
                        "candidate_rank"
                    ),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )

        if index % 25 == 0 or index == len(canonical_rows):
            print(
                f"processed {index}/{len(canonical_rows)}",
                flush=True,
            )

    rendered_by_uid = {
        str(row["candidate_uid"]): row
        for row in rendered_rows
    }

    final_alias_rows = []

    for alias in alias_rows:
        canonical_uid = alias["canonical_candidate_uid"]
        canonical_rendered = rendered_by_uid.get(
            canonical_uid
        )

        prepared_alias = dict(alias)

        if canonical_rendered is None:
            prepared_alias["canonical_render_succeeded"] = False
            prepared_alias["canonical_crop_path"] = None
        else:
            prepared_alias["canonical_render_succeeded"] = True
            prepared_alias["canonical_crop_path"] = (
                canonical_rendered["crop_path"]
            )
            prepared_alias["canonical_metadata_path"] = (
                canonical_rendered["metadata_path"]
            )
            prepared_alias["canonical_locked_crop_sha256"] = (
                canonical_rendered[
                    "locked_crop_sha256"
                ]
            )

        final_alias_rows.append(prepared_alias)

    canonical_output = (
        output_root / "canonical_verifier_input.jsonl"
    )
    alias_output = (
        output_root / "logical_to_canonical_aliases.jsonl"
    )
    groups_output = (
        output_root / "canonical_equivalence_groups.jsonl"
    )
    failures_output = (
        output_root / "crop_generation_failures.jsonl"
    )
    summary_output = (
        output_root / "crop_generation_summary.json"
    )
    contact_sheet_output = (
        output_root / "locked_crop_contact_sheet.jpg"
    )

    write_jsonl(canonical_output, rendered_rows)
    write_jsonl(alias_output, final_alias_rows)
    write_jsonl(groups_output, group_rows)
    write_jsonl(failures_output, failures)

    if args.contact_sheet_limit == 0:
        contact_sheet_rows = []
    elif args.contact_sheet_limit < 0:
        contact_sheet_rows = rendered_rows
    else:
        contact_sheet_rows = rendered_rows[
            :args.contact_sheet_limit
        ]

    if contact_sheet_rows:
        make_contact_sheet(
            contact_sheet_rows,
            contact_sheet_output,
        )

    crop_hash_groups: Dict[str, List[str]] = defaultdict(list)

    for row in rendered_rows:
        crop_hash_groups[
            str(row["locked_crop_sha256"])
        ].append(str(row["candidate_uid"]))

    repeated_crop_hashes = {
        digest: uids
        for digest, uids in crop_hash_groups.items()
        if len(uids) > 1
    }
    verification_mode_counts = Counter(
        verification_mode(row)
        for row in rendered_rows
    )

    summary = {
        "input_jsonl": str(input_path),
        "output_root": str(output_root),
        "selected_logical_rows": len(rows),
        "equivalence_groups": len(equivalence_groups),
        "canonical_rows_expected": len(canonical_rows),
        "canonical_rows_rendered": len(rendered_rows),
        "render_failures": len(failures),
        "verification_mode_counts": dict(sorted(verification_mode_counts.items())),
        "outlined_pair_rows": verification_mode_counts.get(OUTLINED_MODE, 0),
        "full_image_fallback_rows": sum(verification_mode_counts.get(mode, 0) for mode in FULL_IMAGE_FALLBACK_MODES),
        "visual_usability_fallback_rows": verification_mode_counts.get(VISUAL_USABILITY_FALLBACK_MODE, 0),
        "logical_alias_rows": len(final_alias_rows),
        "redundant_qwen_calls_avoided": (
            len(rows) - len(canonical_rows)
        ),
        "unique_locked_crop_hashes": len(
            crop_hash_groups
        ),
        "repeated_locked_crop_hash_groups": len(
            repeated_crop_hashes
        ),
        "repeated_locked_crop_hashes": (
            repeated_crop_hashes
        ),
        "contact_sheet_limit": args.contact_sheet_limit,
        "contact_sheet_rows": len(contact_sheet_rows),
        "output_files": {
            "canonical_verifier_input": str(
                canonical_output
            ),
            "logical_to_canonical_aliases": str(
                alias_output
            ),
            "canonical_equivalence_groups": str(
                groups_output
            ),
            "crop_generation_failures": str(
                failures_output
            ),
            "locked_crop_contact_sheet": str(
                contact_sheet_output
            ),
        },
        "locked_style": {
            "pad_frac": LOCKED_PAD_FRAC,
            "minimum_padding_px": LOCKED_MIN_PAD_PX,
            "mask_context_px": LOCKED_CONTEXT_PX,
            "outline_px": LOCKED_OUTLINE_PX,
            "outline_gap_px": LOCKED_OUTLINE_GAP_PX,
            "outline_alpha": LOCKED_OUTLINE_ALPHA,
            "crop_filename": LOCKED_CROP_NAME,
        },
    }

    summary_output.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(json.dumps(summary, indent=2))

    if failures:
        raise SystemExit(
            f"Crop generation failed for {len(failures)} "
            f"canonical candidates"
        )


if __name__ == "__main__":
    main()
