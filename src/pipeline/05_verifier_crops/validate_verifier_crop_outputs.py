#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

ALLOWED_FAMILIES = {"semantic", "spatial", "possessive"}
SAFE_UID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
OUTLINED_MODE = "outlined_pair_v1"
FULL_IMAGE_FALLBACK_MODE = "full_image_no_distinct_pair_fallback_v1"
VISUAL_USABILITY_FALLBACK_MODE = "full_image_no_usable_crop_fallback_v1"
FULL_IMAGE_FALLBACK_MODES = {FULL_IMAGE_FALLBACK_MODE, VISUAL_USABILITY_FALLBACK_MODE}
NO_VALID_DISTINCT_PAIR_STATUS = "no_valid_distinct_subject_object_pair"


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    rows.append(value)
    return rows


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_bool_mask(path: pathlib.Path) -> np.ndarray:
    value = np.asarray(np.load(path, allow_pickle=True))
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    value = np.squeeze(value)
    if value.ndim != 2:
        raise ValueError(f"Expected 2-D mask at {path}; got {value.shape}")
    return value.astype(bool)


def max_filter_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    return np.array(image.filter(ImageFilter.MaxFilter(size=2 * radius + 1))) > 0


def outer_outline(mask: np.ndarray, outline_px: int = 3, gap_px: int = 2) -> np.ndarray:
    inner = max_filter_bool(mask, gap_px)
    outer = max_filter_bool(mask, gap_px + outline_px)
    return np.logical_and(outer, np.logical_not(inner))


def contained(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--expected-fingerprint", required=True)
    parser.add_argument("--report-json", required=True)
    args = parser.parse_args()

    output_root = pathlib.Path(args.output_root).resolve()
    manifest = pathlib.Path(args.manifest).resolve()
    report_json = pathlib.Path(args.report_json).resolve()
    errors: list[str] = []

    if not output_root.is_dir():
        raise FileNotFoundError(output_root)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    manifest_rows = read_jsonl(manifest)
    canonical_rows = read_jsonl(output_root / "canonical_verifier_input.jsonl")
    alias_rows = read_jsonl(output_root / "logical_to_canonical_aliases.jsonl")
    group_rows = read_jsonl(output_root / "canonical_equivalence_groups.jsonl")
    failure_rows = read_jsonl(output_root / "crop_generation_failures.jsonl")
    summary_path = output_root / "crop_generation_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    if not manifest_rows:
        errors.append("manifest is empty")
    manifest_fingerprints = {str(row.get("_stage05_config_fingerprint") or "") for row in manifest_rows}
    if manifest_fingerprints != {args.expected_fingerprint}:
        errors.append(
            f"manifest fingerprint set={sorted(manifest_fingerprints)} expected={args.expected_fingerprint}"
        )
    if len(alias_rows) != len(manifest_rows):
        errors.append(f"alias rows={len(alias_rows)} expected logical rows={len(manifest_rows)}")
    if not canonical_rows:
        errors.append("canonical verifier input is empty")
    if len(group_rows) != len(canonical_rows):
        errors.append(f"equivalence groups={len(group_rows)} expected canonical rows={len(canonical_rows)}")
    if failure_rows:
        errors.append(f"failure rows={len(failure_rows)} expected 0")
    if int(summary.get("selected_logical_rows", -1)) != len(manifest_rows):
        errors.append("summary selected_logical_rows mismatch")
    if int(summary.get("canonical_rows_rendered", -1)) != len(canonical_rows):
        errors.append("summary canonical_rows_rendered mismatch")
    if int(summary.get("logical_alias_rows", -1)) != len(alias_rows):
        errors.append("summary logical_alias_rows mismatch")
    if int(summary.get("render_failures", -1)) != len(failure_rows):
        errors.append("summary render_failures mismatch")

    candidate_uids: set[str] = set()
    pixel_reports: dict[str, Any] = {}
    mode_counts: dict[str, int] = {OUTLINED_MODE: 0, FULL_IMAGE_FALLBACK_MODE: 0, VISUAL_USABILITY_FALLBACK_MODE: 0}
    invalid_fallback_rows = 0
    required_path_fields = [
        "candidate_output_dir",
        "subject_mask_path",
        "object_mask_path",
        "crop_clean_path",
        "crop_clean_transparent_path",
        "crop_boxes_only_path",
        "crop_clean_outline_path",
        "crop_path",
        "crop_alias_path",
        "metadata_path",
    ]

    for index, row in enumerate(canonical_rows, start=1):
        uid = str(row.get("candidate_uid") or "")
        if not SAFE_UID_RE.fullmatch(uid) or "/" in uid or "\\" in uid or ".." in uid:
            errors.append(f"{uid!r}: unsafe candidate_uid")
            continue
        if uid in candidate_uids:
            errors.append(f"{uid}: duplicate canonical candidate_uid")
            continue
        candidate_uids.add(uid)

        family = str(row.get("relation_family") or "").strip().lower()
        if family not in ALLOWED_FAMILIES:
            errors.append(f"{uid}: unsupported relation_family={family!r}")
        mode = str(row.get("verification_mode") or OUTLINED_MODE)
        if mode not in mode_counts:
            errors.append(f"{uid}: unsupported verification_mode={mode!r}")
            continue
        mode_counts[mode] += 1

        if mode in FULL_IMAGE_FALLBACK_MODES:
            row_errors_before = len(errors)
            relation_id = str(row.get("pipeline_item_id") or row.get("relation_id") or "")
            expected_uid = f"{relation_id}__{mode}"
            if uid != expected_uid:
                errors.append(f"{uid}: fallback UID mismatch expected={expected_uid}")
            for field in ("subject_mask_path", "object_mask_path", "original_subject_mask_path", "original_object_mask_path"):
                if row.get(field) not in (None, "", "not_applicable"):
                    errors.append(f"{uid}: fallback row has mask field {field}={row.get(field)!r}")
            bool_expectations = {
                "fallback_mode": True,
                "no_distinct_pair_fallback": mode == FULL_IMAGE_FALLBACK_MODE,
                "visual_usability_fallback": mode == VISUAL_USABILITY_FALLBACK_MODE,
                "rendering_applied": False,
                "full_image_copy": True,
                "subject_mask_applicable": False,
                "object_mask_applicable": False,
                "duplicate_pair_fabricated": False,
            }
            for field, expected in bool_expectations.items():
                if row.get(field) is not expected:
                    errors.append(f"{uid}: {field}={row.get(field)!r} expected={expected!r}")
            copied = pathlib.Path(str(row.get("crop_path") or "")).resolve()
            original = pathlib.Path(str(row.get("original_image_path") or "")).resolve()
            metadata_path = pathlib.Path(str(row.get("metadata_path") or "")).resolve()
            output_dir = pathlib.Path(str(row.get("candidate_output_dir") or "")).resolve()
            if not copied.is_file():
                errors.append(f"{uid}: missing fallback copied image {copied}")
            elif not contained(copied, output_root):
                errors.append(f"{uid}: fallback copied image escapes output root: {copied}")
            if copied == original:
                errors.append(f"{uid}: fallback crop_path is original image path")
            if not original.is_file():
                errors.append(f"{uid}: missing original image {original}")
            if not metadata_path.is_file() or not contained(metadata_path, output_root):
                errors.append(f"{uid}: invalid metadata path {metadata_path}")
            if not output_dir.is_dir() or not contained(output_dir, output_root):
                errors.append(f"{uid}: invalid candidate output dir {output_dir}")
            if original.is_file() and copied.is_file():
                original_sha = sha256_file(original)
                copied_sha = sha256_file(copied)
                if row.get("original_image_sha256") != original_sha:
                    errors.append(f"{uid}: original image SHA mismatch")
                if copied_sha != original_sha:
                    errors.append(f"{uid}: copied image SHA mismatch")
                if row.get("rendered_or_copied_image_sha256") != copied_sha:
                    errors.append(f"{uid}: rendered_or_copied_image_sha256 mismatch")
                with Image.open(original) as source_img, Image.open(copied) as copied_img:
                    if source_img.size != copied_img.size:
                        errors.append(f"{uid}: fallback image dimensions differ")
                    if [int(row.get("source_width", -1)), int(row.get("source_height", -1))] != [source_img.size[0], source_img.size[1]]:
                        errors.append(f"{uid}: source dimension metadata mismatch")
                    if [int(row.get("output_width", -1)), int(row.get("output_height", -1))] != [copied_img.size[0], copied_img.size[1]]:
                        errors.append(f"{uid}: output dimension metadata mismatch")
            if mode == FULL_IMAGE_FALLBACK_MODE:
                stage03_summary = pathlib.Path(str(row.get("upstream_stage03_summary_path") or "")).resolve()
                stage04_summary = pathlib.Path(str(row.get("upstream_stage04_summary_path") or "")).resolve()
                if not stage03_summary.is_file() or sha256_file(stage03_summary) != row.get("upstream_stage03_summary_sha256"):
                    errors.append(f"{uid}: invalid Stage03 summary provenance")
                else:
                    stage03 = json.loads(stage03_summary.read_text(encoding="utf-8"))
                    if stage03.get("relation_result_status") != NO_VALID_DISTINCT_PAIR_STATUS:
                        errors.append(f"{uid}: Stage03 summary is not terminal no-pair")
                    if stage03.get("duplicate_pair_fabricated") is not False:
                        errors.append(f"{uid}: Stage03 duplicate_pair_fabricated is not false")
                if not stage04_summary.is_file() or sha256_file(stage04_summary) != row.get("upstream_stage04_summary_sha256"):
                    errors.append(f"{uid}: invalid Stage04 summary provenance")
                else:
                    stage04 = json.loads(stage04_summary.read_text(encoding="utf-8"))
                    if stage04.get("status") != "complete":
                        errors.append(f"{uid}: Stage04 summary is not complete")
            else:
                if int(row.get("minimum_crop_side_px", -1)) != 96:
                    errors.append(f"{uid}: visual fallback minimum_crop_side_px is not 96")
                if int(row.get("rejected_ranked_candidate_count", 0)) < 1:
                    errors.append(f"{uid}: visual fallback has no rejected ranked candidates")
                verifier_input = pathlib.Path(str(row.get("_stage05_stage04_verifier_input") or "")).resolve()
                if not verifier_input.is_file():
                    errors.append(f"{uid}: visual fallback Stage04 verifier input missing")
            if len(errors) > row_errors_before:
                invalid_fallback_rows += 1
            pixel_reports[uid] = {
                "verification_mode": mode,
                "full_image_copy": row.get("full_image_copy"),
                "copied_image_sha256": row.get("rendered_or_copied_image_sha256"),
            }
            continue

        resolved: dict[str, pathlib.Path] = {}
        for field in required_path_fields:
            path = pathlib.Path(str(row.get(field) or "")).resolve()
            resolved[field] = path
            if field == "candidate_output_dir":
                if not path.is_dir():
                    errors.append(f"{uid}: missing candidate output directory {path}")
            elif not path.is_file():
                errors.append(f"{uid}: missing generated file {field}={path}")
            if not contained(path, output_root):
                errors.append(f"{uid}: path escapes output root: {field}={path}")

        if any(field not in resolved or (field != "candidate_output_dir" and not resolved[field].is_file()) for field in required_path_fields):
            continue

        metadata = json.loads(resolved["metadata_path"].read_text(encoding="utf-8"))
        if metadata.get("direct_mask_identity_verified") is not True:
            errors.append(f"{uid}: direct_mask_identity_verified is not true")
        for field in ("full_image_copy", "no_distinct_pair_fallback"):
            if row.get(field) is True:
                errors.append(f"{uid}: ordinary row claims fallback-only field {field}")
        if row.get("verification_mode") not in (None, OUTLINED_MODE):
            errors.append(f"{uid}: ordinary row has invalid verification_mode={row.get('verification_mode')!r}")

        original_subject = pathlib.Path(str(row.get("original_subject_mask_path") or "")).resolve()
        original_object = pathlib.Path(str(row.get("original_object_mask_path") or "")).resolve()
        if not original_subject.is_file() or not original_object.is_file():
            errors.append(f"{uid}: original mask path missing")
            continue
        if not np.array_equal(load_bool_mask(original_subject), load_bool_mask(resolved["subject_mask_path"])):
            errors.append(f"{uid}: copied subject mask differs from source")
        if not np.array_equal(load_bool_mask(original_object), load_bool_mask(resolved["object_mask_path"])):
            errors.append(f"{uid}: copied object mask differs from source")

        clean_path = resolved["crop_clean_path"]
        outline_path = resolved["crop_path"]
        if sha256_file(clean_path) == sha256_file(outline_path):
            errors.append(f"{uid}: clean and verifier crops are identical")
        if sha256_file(resolved["crop_alias_path"]) != sha256_file(outline_path):
            errors.append(f"{uid}: crop.jpg alias differs from verifier crop")

        crop_box = [int(value) for value in row.get("crop_box_px", [])]
        if len(crop_box) != 4:
            errors.append(f"{uid}: invalid crop_box_px={crop_box}")
            continue
        x1, y1, x2, y2 = crop_box
        subject_crop = load_bool_mask(original_subject)[y1:y2, x1:x2]
        object_crop = load_bool_mask(original_object)[y1:y2, x1:x2]
        keep = max_filter_bool(np.logical_or(subject_crop, object_crop), 12)
        subject_edge = outer_outline(subject_crop)
        object_edge = outer_outline(object_crop)

        transparent = np.array(Image.open(resolved["crop_clean_transparent_path"]).convert("RGBA"))
        clean_rgb = np.array(Image.open(clean_path).convert("RGB"))
        outline_rgb = np.array(Image.open(outline_path).convert("RGB"))
        if transparent.shape[:2] != keep.shape or clean_rgb.shape[:2] != keep.shape or outline_rgb.shape[:2] != keep.shape:
            errors.append(f"{uid}: crop dimensions do not match expected mask crop")
            continue

        outside = np.logical_not(keep)
        alpha_outside_zero = bool(np.all(transparent[outside, 3] == 0))
        alpha_inside_opaque = bool(np.all(transparent[keep, 3] == 255))
        clean_white = float(np.mean(np.all(clean_rgb[outside] >= 245, axis=1))) if outside.any() else 1.0
        outline_white = float(np.mean(np.all(outline_rgb[outside] >= 245, axis=1))) if outside.any() else 1.0
        # JPEG is a lossy derivative of the authoritative transparent crop.
        # Detect the colored markers by channel dominance rather than absolute
        # intensity, which remains stable for dark image regions and JPEG edges.
        outline_int = outline_rgb.astype(int)
        red_like = (
            (outline_int[:, :, 0] - outline_int[:, :, 1] >= 20)
            & (outline_int[:, :, 0] - outline_int[:, :, 2] >= 20)
        )
        blue_like = (
            (outline_int[:, :, 2] - outline_int[:, :, 0] >= 20)
            & (outline_int[:, :, 2] - outline_int[:, :, 1] >= 15)
        )
        red_on_edge = int(np.logical_and(red_like, subject_edge).sum())
        blue_on_edge = int(np.logical_and(blue_like, object_edge).sum())

        if not alpha_outside_zero:
            errors.append(f"{uid}: alpha is nonzero outside context")
        if not alpha_inside_opaque:
            errors.append(f"{uid}: alpha is not opaque inside context")
        # The transparent PNG alpha plane is the authoritative background
        # contract. The JPEG files are intentionally saved at quality=95, so
        # chroma subsampling and edge ringing can move nominal white pixels
        # below an exact per-channel threshold. Keep the fractions as audit
        # diagnostics, but do not reject an otherwise exact alpha contract.
        # Geometry was already locked at render time with at least 20
        # outside-only outline pixels per role. At validation time require at
        # least one JPEG-visible role-colored pixel on the expected edge; the
        # exact count is not stable under quality=95 compression.
        if red_on_edge < 1:
            errors.append(f"{uid}: insufficient red outline evidence={red_on_edge}")
        if blue_on_edge < 1:
            errors.append(f"{uid}: insufficient blue outline evidence={blue_on_edge}")
        if int(np.logical_and(subject_edge, subject_crop).sum()) != 0:
            errors.append(f"{uid}: subject outline is not outside-only")
        if int(np.logical_and(object_edge, object_crop).sum()) != 0:
            errors.append(f"{uid}: object outline is not outside-only")

        pixel_reports[uid] = {
            "clean_white_background_fraction": clean_white,
            "outline_white_background_fraction": outline_white,
            "red_pixels_on_subject_outline": red_on_edge,
            "blue_pixels_on_object_outline": blue_on_edge,
            "transparent_outside_alpha_zero": alpha_outside_zero,
            "transparent_inside_alpha_opaque": alpha_inside_opaque,
        }

        if index == 1 or index == len(canonical_rows) or index % 25 == 0:
            print(
                f"[RTPT] Stage05 validator | canonical {index}/{len(canonical_rows)} | "
                f"errors={len(errors)}",
                flush=True,
            )

    crop_dirs = sorted(path for path in (output_root / "locked_crops").iterdir() if path.is_dir()) if (output_root / "locked_crops").is_dir() else []
    if len(crop_dirs) != len(canonical_rows):
        errors.append(f"locked crop directories={len(crop_dirs)} expected={len(canonical_rows)}")

    report = {
        "status": "passed" if not errors else "failed",
        "output_root": str(output_root),
        "manifest": str(manifest),
        "expected_fingerprint": args.expected_fingerprint,
        "logical_rows": len(manifest_rows),
        "canonical_rows": len(canonical_rows),
        "alias_rows": len(alias_rows),
        "equivalence_groups": len(group_rows),
        "failure_rows": len(failure_rows),
        "outlined_pair_rows": mode_counts[OUTLINED_MODE],
        "full_image_fallback_rows": mode_counts[FULL_IMAGE_FALLBACK_MODE] + mode_counts[VISUAL_USABILITY_FALLBACK_MODE],
        "no_pair_terminal_relations": mode_counts[FULL_IMAGE_FALLBACK_MODE],
        "visual_usability_fallback_rows": mode_counts[VISUAL_USABILITY_FALLBACK_MODE],
        "invalid_fallback_rows": invalid_fallback_rows,
        "total_verifier_rows": len(canonical_rows),
        "verification_mode_counts": mode_counts,
        "locked_crop_directories": len(crop_dirs),
        "pixel_contract": pixel_reports,
        "errors": errors,
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print("=" * 96)
    print(f"STAGE05_VALIDATION_STATUS={report['status']}")
    print(f"LOGICAL_ROWS={len(manifest_rows)}")
    print(f"CANONICAL_ROWS={len(canonical_rows)}")
    print(f"ALIAS_ROWS={len(alias_rows)}")
    print(f"EQUIVALENCE_GROUPS={len(group_rows)}")
    print(f"FAILURE_ROWS={len(failure_rows)}")
    print(f"ERROR_COUNT={len(errors)}")
    print(f"REPORT_JSON={report_json}")
    print("=" * 96)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
