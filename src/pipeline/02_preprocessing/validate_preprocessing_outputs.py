#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np


def norm(x):
    return " ".join(str(x).split())


def source_row_limit() -> int:
    values = {}

    for name in (
        "TEXT_HSG_LIMIT_SOURCE_ROWS",
        "RELATION_LIMIT_SOURCE_ROWS",
    ):
        raw_value = os.environ.get(name, "0").strip() or "0"
        value = int(raw_value)

        if value < 0:
            raise ValueError(f"{name} must be non-negative")

        values[name] = value

    bounded = {
        name: value
        for name, value in values.items()
        if value > 0
    }

    if len(set(bounded.values())) > 1:
        raise ValueError(
            "Bounded source-row limits must agree: "
            + ", ".join(
                f"{name}={value}"
                for name, value in sorted(bounded.items())
            )
        )

    return next(iter(bounded.values()), 0)


def load_env_file(path: Path):
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if k.strip() == "GPUS":
            continue
        env[k.strip()] = v
    return env


_ENV_REFERENCE_RE = re.compile(
    r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))"
)


def expand_config_variables(values):
    expanded = {
        key: str(value)
        for key, value in values.items()
    }
    os.environ.update(expanded)

    max_passes = max(2, len(expanded) + 1)

    for _ in range(max_passes):
        next_values = {
            key: os.path.expandvars(value)
            for key, value in expanded.items()
        }
        os.environ.update(next_values)

        if next_values == expanded:
            unresolved = {}

            for key, value in next_values.items():
                references = sorted({
                    first or second
                    for first, second in _ENV_REFERENCE_RE.findall(value)
                })

                if references:
                    unresolved[key] = references

            if unresolved:
                raise RuntimeError(
                    "Unresolved or cyclic config variable references: "
                    + json.dumps(unresolved, sort_keys=True)
                )

            return next_values

        expanded = next_values

    raise RuntimeError(
        "Config variable expansion did not converge after "
        f"{max_passes} passes"
    )


def read_manifest(path: Path):
    image_keys = (
        "image_path",
        "image",
        "img_path",
        "img",
        "file_name",
        "filename",
        "image_id",
    )
    images = []

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith("{"):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Invalid JSON object at {path}:{line_no}: {exc}"
                    ) from exc

                if not isinstance(record, dict):
                    raise RuntimeError(
                        f"Expected a JSON object at {path}:{line_no}"
                    )

                image_value = first_nonempty(record, image_keys)
                if image_value is None:
                    raise RuntimeError(
                        "Image manifest row lacks a supported image field "
                        f"at {path}:{line_no}. Keys: {sorted(record.keys())}"
                    )
                images.append(Path(str(image_value)))
                continue

            if line.startswith("[") or line.startswith('"') or line in {
                "null",
                "true",
                "false",
            } or line[:1].isdigit() or line[:1] == "-":
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    images.append(Path(line))
                    continue
                else:
                    if isinstance(parsed, dict):
                        raise RuntimeError(
                            f"Expected a JSON object at {path}:{line_no}"
                        )
                    raise RuntimeError(
                        f"Expected a JSON object at {path}:{line_no}, "
                        f"got {type(parsed).__name__}"
                    )

            images.append(Path(line))

    only_image = os.environ.get("ONLY_IMAGE", "").strip()
    limit_images = int(os.environ.get("LIMIT_IMAGES", "0") or "0")

    if only_image:
        images = [p for p in images if p.name == only_image]
        if not images:
            raise RuntimeError(f"ONLY_IMAGE={only_image!r} not found in manifest {path}")
    elif limit_images > 0:
        images = images[:limit_images]

    return images



def first_nonempty(record, keys):
    for key in keys:
        value = record.get(key)
        if value is not None and norm(value):
            return value
    return None


def read_caption_manifest(
    path: Path,
    *,
    source_row_limit_value: int = 0,
):
    """
    Return unique (image_name, normalized_caption) pairs from a JSONL
    caption manifest without requiring registration in dataset.py.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Caption manifest does not exist: {path}"
        )

    pairs = []
    seen = set()
    accepted_source_rows = 0

    image_keys = (
        "image",
        "image_path",
        "img",
        "img_path",
        "file_name",
        "filename",
    )
    caption_keys = (
        "caption",
        "candidate",
        "text",
        "sentence",
        "description",
    )

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue

            if (
                source_row_limit_value > 0
                and accepted_source_rows >= source_row_limit_value
            ):
                break

            accepted_source_rows += 1

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON at {path}:{line_no}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise RuntimeError(
                    f"Expected a JSON object at {path}:{line_no}"
                )

            image_value = first_nonempty(record, image_keys)
            caption_value = first_nonempty(record, caption_keys)

            if image_value is None or caption_value is None:
                raise RuntimeError(
                    "Caption manifest row lacks a supported image or "
                    f"caption field at {path}:{line_no}. "
                    f"Keys: {sorted(record.keys())}"
                )

            image_name = Path(str(image_value)).name
            caption = norm(caption_value)
            key = (image_name, caption)

            if key in seen:
                continue

            seen.add(key)
            pairs.append(key)

    if not pairs:
        raise RuntimeError(
            f"No image-caption pairs found in {path}"
        )

    return pairs


def expected_paths(out_root: Path, img: Path):
    image_name = img.name
    stem = img.stem
    return {
        "sam": out_root / "SAM" / f"{image_name}_sam_result.npy",
        "oneformer": out_root / "OneFormer" / f"{stem}.npy",
        "saliency": out_root / "Saliency" / f"{stem}.npy",
        "img_feats": out_root / "img_feats" / f"{image_name}.npy",
        "depth": out_root / "depth_maps" / f"{stem}.npy",
        "glip_raw": out_root / "GLIP" / f"{stem}.npy",
        "glip_with_sam": out_root / "GLIP_with_SAM" / f"{stem}.npy",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=os.environ.get(
            "PREPROCESS_CONFIG",
            str(
                Path(__file__).resolve().parent
                / "config"
                / "config_openimages_relations_450_reference.env"
            ),
        ),
    )
    ap.add_argument("--stages", default="sam,oneformer,saliency,img_feats,depth,glip_raw,glip_with_sam")
    ap.add_argument("--load_check", type=int, default=1)
    args = ap.parse_args()

    cfg = expand_config_variables(
        load_env_file(Path(args.config))
    )

    caption_source_row_limit = source_row_limit()

    # Allow smoke-test overrides from the current shell.
    for k in ["ONLY_IMAGE", "LIMIT_IMAGES"]:
        if os.environ.get(k, ""):
            cfg[k] = os.environ[k]

    dataset = cfg["DATASET"]
    out_root = Path(cfg["OUT_ROOT"])
    manifest = Path(cfg["IMG_MANIFEST"])
    caption_manifest_value = cfg.get("CAPTION_MANIFEST", "").strip()
    caption_manifest = (
        Path(caption_manifest_value)
        if caption_manifest_value
        else None
    )
    hifi_score_root = Path(cfg["HIFI_SCORE_ROOT"])
    hifi_hpg_root = Path(cfg["HIFI_HPG_ROOT"])
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]

    for p in [str(hifi_score_root), str(hifi_hpg_root)]:
        if p not in sys.path:
            sys.path.insert(0, p)

    images = read_manifest(manifest)
    missing = defaultdict(list)
    existing = defaultdict(int)

    for img in images:
        paths = expected_paths(out_root, img)
        for st in stages:
            p = paths[st]
            if p.exists():
                existing[st] += 1
            else:
                missing[st].append(str(p))

    print("dataset:", dataset)
    print("unique images:", len(images))
    print("stages:", stages)

    any_missing = False
    for st in stages:
        print(f"{st}: existing={existing[st]} missing={len(missing[st])}")
        if missing[st]:
            any_missing = True
            for p in missing[st][:5]:
                print("  missing:", p)

    load_errors = []

    if args.load_check and not any_missing:
        first = images[0]
        pmap = expected_paths(out_root, first)

        for st in stages:
            try:
                obj = np.load(pmap[st], allow_pickle=True)
                if obj.shape == ():
                    obj = obj.item()
                print(f"load_check {st}: OK -> {pmap[st].name}")
            except Exception as e:
                load_errors.append({"stage": st, "path": str(pmap[st]), "error": str(e)})

    # GLIP_with_SAM caption coverage check.
    #
    # Primary path: read image-caption expectations directly from the
    # configured JSONL caption manifest. This keeps preprocessing
    # validation independent of dataset.py registrations.
    #
    # Compatibility fallback: use the historical dataset loaders only
    # when CAPTION_MANIFEST is absent.
    missing_cands = []
    caption_source = None
    by_image = defaultdict(list)

    if "glip_with_sam" in stages and not missing["glip_with_sam"]:
        if caption_manifest is not None:
            caption_source = "caption_manifest"

            for image_name, candidate in read_caption_manifest(
                caption_manifest,
                source_row_limit_value=caption_source_row_limit,
            ):
                by_image[image_name].append(candidate)

        else:
            caption_source = "legacy_dataset_loader"

            try:
                from dataset import annot_loader, gpt_loader

                (
                    ds_images,
                    candidates,
                    refs,
                    human_scores,
                    human_scores_list,
                    categories,
                ) = annot_loader(dataset)

                gpt = {
                    norm(key): value
                    for key, value in gpt_loader(dataset).items()
                }

            except Exception as exc:
                raise RuntimeError(
                    "CAPTION_MANIFEST is not configured and the "
                    f"legacy dataset loader failed for {dataset!r}: "
                    f"{exc}"
                ) from exc

            seen = set()

            for img_path, candidate in zip(
                ds_images,
                candidates,
            ):
                image_name = Path(img_path).name
                candidate = norm(candidate)
                key = (image_name, candidate)

                if key in seen:
                    continue

                seen.add(key)
                by_image[image_name].append(candidate)

                if candidate not in gpt:
                    missing_cands.append({
                        "type": "missing_in_gpt_txt",
                        "image_name": image_name,
                        "candidate": candidate,
                    })

        selected_image_names = {
            image.name
            for image in images
        }

        unexpected_manifest_images = sorted(
            image_name
            for image_name in by_image
            if image_name not in selected_image_names
        )

        if unexpected_manifest_images:
            print(
                "caption manifest contains additional images not "
                "selected by IMG_MANIFEST:",
                len(unexpected_manifest_images),
            )

        for img in images:
            glip_ws_path = (
                out_root
                / "GLIP_with_SAM"
                / f"{img.stem}.npy"
            )

            if not glip_ws_path.exists():
                continue

            try:
                loaded = np.load(
                    glip_ws_path,
                    allow_pickle=True,
                )

                if loaded.shape == ():
                    glip_ws = loaded.item()
                else:
                    raise TypeError(
                        "Expected scalar object-array dictionary, "
                        f"received shape={loaded.shape}"
                    )

                if not isinstance(glip_ws, dict):
                    raise TypeError(
                        "Expected GLIP+SAM artifact to contain a "
                        f"dictionary, got {type(glip_ws).__name__}"
                    )

            except Exception as exc:
                missing_cands.append({
                    "type": "cannot_load_glip_with_sam",
                    "path": str(glip_ws_path),
                    "error": str(exc),
                })
                continue

            normalized_glip_keys = {
                norm(key)
                for key in glip_ws.keys()
            }

            expected_candidates = by_image.get(
                img.name,
                [],
            )

            if not expected_candidates:
                missing_cands.append({
                    "type": "image_missing_in_caption_source",
                    "image_name": img.name,
                    "caption_source": caption_source,
                })
                continue

            for candidate in expected_candidates:
                if candidate not in normalized_glip_keys:
                    missing_cands.append({
                        "type": (
                            "candidate_missing_in_glip_with_sam"
                        ),
                        "image_name": img.name,
                        "candidate": candidate,
                        "file": str(glip_ws_path),
                        "caption_source": caption_source,
                    })

        print(
            "glip_with_sam caption source:",
            caption_source,
        )
        print(
            "glip_with_sam caption source-row limit:",
            caption_source_row_limit,
        )
        print(
            "glip_with_sam expected image-caption pairs:",
            sum(len(values) for values in by_image.values()),
        )
        print(
            "glip_with_sam missing candidate entries:",
            len(missing_cands),
        )

        for item in missing_cands[:10]:
            print("  ", item)

    report = {
        "dataset": dataset,
        "out_root": str(out_root),
        "n_unique_images": len(images),
        "stages": stages,
        "existing_counts": dict(existing),
        "missing_counts": {k: len(v) for k, v in missing.items()},
        "missing_preview": {k: v[:20] for k, v in missing.items()},
        "load_errors": load_errors,
        "caption_manifest": (
            str(caption_manifest)
            if caption_manifest is not None
            else None
        ),
        "glip_with_sam_caption_source": caption_source,
        "glip_with_sam_caption_source_row_limit": (
            caption_source_row_limit
        ),
        "glip_with_sam_expected_candidate_count": (
            sum(len(values) for values in by_image.values())
        ),
        "missing_glip_with_sam_candidates_preview": missing_cands[:50],
        "missing_glip_with_sam_candidates_count": len(missing_cands),
    }

    report_path = out_root / "logs" / "real_preprocess_validation_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("report:", report_path)

    if any_missing or load_errors or missing_cands:
        raise SystemExit(1)

    print("[OK] Real preprocessing outputs are complete and loadable.")


if __name__ == "__main__":
    main()
