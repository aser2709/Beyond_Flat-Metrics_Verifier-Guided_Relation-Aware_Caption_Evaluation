#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from rtpt.rtpt import RTPT


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DATASET = os.environ.get("DATASET", os.environ.get("HIFI_DATASET", "unknown_dataset")).strip()
IMAGES_DIR = Path(
    os.environ.get(
        "PREPROCESS_IMAGE_DIR",
        os.environ.get(
            "IMAGE_DIR",
            os.environ.get("PASCAL_IMAGES_DIR", "."),
        ),
    )
).expanduser()
OUT_DIR = Path(
    os.environ.get(
        "GLIP_RAW_OUT_DIR",
        os.environ.get("GLIP_OUT_DIR", "./GLIP"),
    )
).expanduser()

CAPTION_MANIFEST_VALUE = os.environ.get("CAPTION_MANIFEST", "").strip()
TEXT_HSG_JSONL_VALUE = os.environ.get("TEXT_HSG_JSONL", "").strip()
CAPTION_MANIFEST = Path(CAPTION_MANIFEST_VALUE).expanduser() if CAPTION_MANIFEST_VALUE else None
TEXT_HSG_JSONL = Path(TEXT_HSG_JSONL_VALUE).expanduser() if TEXT_HSG_JSONL_VALUE else None
LEGACY_DATASET_FALLBACK = os.environ.get("GLIP_ALLOW_LEGACY_DATASET_FALLBACK", "1").strip().lower() not in {"0", "false", "no", "off"}

REPO_ROOT = Path(__file__).resolve().parents[4]
HIFI_SCORE_ROOT = Path(
    os.environ.get(
        "HIFI_SCORE_ROOT",
        os.environ.get("HIFI_RUNTIME_ROOT", str(REPO_ROOT / "src" / "hifi_runtime")),
    )
).expanduser()
HIFI_HPG_ROOT = Path(os.environ.get("HIFI_HPG_ROOT", str(HIFI_SCORE_ROOT))).expanduser()
HIFI_MOD_ROOT = Path(os.environ.get("HIFI_MOD_ROOT", os.environ.get("MODIFIED_LAVIS_ROOT", str(REPO_ROOT / "third_party" / "lavis_patch")))).expanduser()

DEFAULT_GLIP_REPO = Path("/opt/GLIP") if Path("/opt/GLIP").exists() else Path(os.environ.get("GLIP_ASSET_ROOT", "third_party/GLIP"))
GLIP_REPO = Path(os.environ.get("GLIP_REPO", str(DEFAULT_GLIP_REPO))).expanduser()
CONFIG_FILE = Path(os.environ.get("GLIP_CONFIG", str(Path(os.environ.get("GLIP_ASSET_ROOT", "assets/glip")) / "glip_Swin_L.yaml"))).expanduser()
WEIGHT_FILE = Path(os.environ.get("GLIP_WEIGHT", str(Path(os.environ.get("HIFI_CHECKPOINT_ROOT", "checkpoints")) / "glip_large_model.pth"))).expanduser()

ONLY_IMAGE = os.environ.get("ONLY_IMAGE", "").strip()
LIMIT_IMAGES = int(os.environ.get("LIMIT_IMAGES", "0"))


def source_row_limit() -> int:
    values: dict[str, int] = {}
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


SOURCE_ROW_LIMIT = source_row_limit()
SHARD_COUNT = int(os.environ.get("PREPROCESS_SHARD_COUNT", os.environ.get("TOTAL_PARTS", "1")))
SHARD_INDEX = int(os.environ.get("PREPROCESS_SHARD_INDEX", os.environ.get("CUR_PART", "0")))
USE_INTERNAL_SHARDING = os.environ.get("PREPROCESS_USE_INTERNAL_SHARDING", "0").strip().lower() in {"1", "true", "yes", "on"}
RUN_ID = os.environ.get("PREPROCESS_RUN_ID", os.environ.get("RUN_ID", "manual")).strip()
RTPT_INITIALS = os.environ.get("RTPT_INITIALS", "AH").strip()
DRY_RUN = os.environ.get("PREPROCESS_GENERATOR_DRY_RUN", "0").strip().lower() in {"1", "true", "yes", "on"}
FAIL_FAST = os.environ.get("PREPROCESS_FAIL_FAST", "1").strip().lower() not in {"0", "false", "no", "off"}

DEVICE = os.environ.get("GLIP_DEVICE", "cuda")
MIN_IMAGE_SIZE = int(os.environ.get("GLIP_MIN_IMAGE_SIZE", "800"))
GLIPDEMO_CONFIDENCE_THRESHOLD = float(os.environ.get("GLIP_CONFIDENCE_THRESHOLD", "0.7"))
POSTPROCESS_THRESHOLD = float(os.environ.get("GLIP_POSTPROCESS_THRESHOLD", "0.5"))

torch: Any = None
Textual_HSG_new: Any = None


def sanitize_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned or "manual"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_save_numpy(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, value, allow_pickle=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def unwrap_numpy_object(value: Any) -> Any:
    if isinstance(value, np.ndarray) and value.shape == ():
        return value.item()
    return value


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        try:
            return np.asarray(value.numpy())
        except Exception:
            pass
    return np.asarray(value)


def init_runtime_imports() -> None:
    global torch, Textual_HSG_new
    ordered_paths = (HIFI_HPG_ROOT, HIFI_SCORE_ROOT, HIFI_MOD_ROOT)
    for path in reversed(ordered_paths):
        path_text = str(path.resolve(strict=False))
        while path_text in sys.path:
            sys.path.remove(path_text)
        sys.path.insert(0, path_text)
    import torch as torch_module
    from text_hsg import Textual_HSG_new as textual_hsg_new
    torch = torch_module
    Textual_HSG_new = textual_hsg_new


def init_glip_demo():
    repo_text = str(GLIP_REPO.resolve(strict=False))
    if repo_text not in sys.path:
        sys.path.insert(0, repo_text)
    from maskrcnn_benchmark.config import cfg
    from maskrcnn_benchmark.engine.predictor_glip import GLIPDemo
    cfg.local_rank = 0
    cfg.num_gpus = 1
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.merge_from_list(["MODEL.WEIGHT", str(WEIGHT_FILE)])
    cfg.merge_from_list(["MODEL.DEVICE", DEVICE])
    return GLIPDemo(
        cfg,
        min_image_size=MIN_IMAGE_SIZE,
        confidence_threshold=GLIPDEMO_CONFIDENCE_THRESHOLD,
        show_mask_heatmaps=False,
    )

def normalize_text(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_caption_key(text: str) -> str:
    return " ".join(str(text).split())


def init_glip_demo():
    sys.path.insert(0, str(GLIP_REPO))

    from maskrcnn_benchmark.config import cfg
    from maskrcnn_benchmark.engine.predictor_glip import GLIPDemo

    cfg.local_rank = 0
    cfg.num_gpus = 1
    cfg.merge_from_file(str(CONFIG_FILE))
    cfg.merge_from_list(["MODEL.WEIGHT", str(WEIGHT_FILE)])
    cfg.merge_from_list(["MODEL.DEVICE", DEVICE])

    demo = GLIPDemo(
        cfg,
        min_image_size=MIN_IMAGE_SIZE,
        confidence_threshold=GLIPDEMO_CONFIDENCE_THRESHOLD,
        show_mask_heatmaps=False,
    )
    return demo


def empty_prediction_record(phrase_caption: str, entities: Sequence[str]) -> Dict[str, Any]:
    return {
        "caption": phrase_caption,
        "entities": list(entities),
        "bboxes": torch.empty((0, 4), dtype=torch.float32),
        "labels": torch.empty((0,), dtype=torch.int64),
        "scores": torch.empty((0,), dtype=torch.float32),
    }


def get_native_noun_phrases(phrase_caption: str) -> List[str]:
    from maskrcnn_benchmark.engine.predictor_glip import find_noun_phrases, remove_punctuation

    noun_phrases = [remove_punctuation(x) for x in find_noun_phrases(phrase_caption)]
    noun_phrases = [normalize_text(x) for x in noun_phrases if normalize_text(x)]
    return noun_phrases


def find_entity_occurrences(phrase_caption: str, entities: Sequence[str]) -> Optional[List[Dict[str, Any]]]:
    phrase = normalize_text(phrase_caption)
    custom_entities: List[Dict[str, Any]] = []
    used_until = 0

    for ent in entities:
        ent_norm = normalize_text(ent)
        if not ent_norm:
            continue

        match = re.search(re.escape(ent_norm), phrase[used_until:])
        if match is not None:
            start = used_until + match.start()
            end = used_until + match.end()
            custom_entities.append({"span": ent_norm, "char_bounds": (start, end)})
            used_until = end
            continue

        match = re.search(re.escape(ent_norm), phrase)
        if match is not None:
            custom_entities.append({"span": ent_norm, "char_bounds": (match.start(), match.end())})
        else:
            return None

    return custom_entities


def run_glip_native(demo, image_bgr: np.ndarray, phrase_caption: str):
    predictions = demo.compute_prediction(
        image_bgr,
        phrase_caption,
        custom_entity=None,
    )
    return demo._post_process(predictions, POSTPROCESS_THRESHOLD)


def run_glip_custom(demo, image_bgr: np.ndarray, phrase_caption: str, entities: Sequence[str]):
    custom_entities = find_entity_occurrences(phrase_caption, entities)
    if custom_entities is None:
        return None

    predictions = demo.compute_prediction(
        image_bgr,
        phrase_caption,
        custom_entity=custom_entities,
    )
    return demo._post_process(predictions, POSTPROCESS_THRESHOLD)


def prediction_to_record(top_predictions, phrase_caption: str, entities: Sequence[str]) -> Dict[str, Any]:
    boxes = top_predictions.bbox.detach().cpu()
    labels = top_predictions.get_field("labels").detach().cpu()
    scores = top_predictions.get_field("scores").detach().cpu()

    return {
        "caption": phrase_caption,
        "entities": list(entities),
        "bboxes": boxes,
        "labels": labels,
        "scores": scores,
    }


def dedupe_keep_order(items: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        k = normalize_text(x)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def literal_pos(text: str, sub: str) -> int:
    m = re.search(rf"(?<!\w){re.escape(sub)}(?!\w)", text)
    return m.start() if m else 10**9


def build_root_object_map(phrases: Sequence[str], phrase_ids: Sequence[int]) -> Dict[int, str]:
    root_object_by_pid: Dict[int, str] = {}
    for phrase, pid in zip(phrases, phrase_ids):
        if pid not in root_object_by_pid:
            root_object_by_pid[pid] = normalize_caption_key(phrase)
    return root_object_by_pid


def infer_entities_for_phrase(
    phrase_caption: str,
    phrase_id: int,
    root_object_by_phrase_id: Dict[int, str],
    all_root_objects: List[str],
) -> List[str]:
    phrase_norm = normalize_text(phrase_caption)
    owner_root = normalize_text(root_object_by_phrase_id[phrase_id])

    native_nps = get_native_noun_phrases(phrase_caption)
    candidates: List[str] = []

    for np_text in native_nps:
        matched_root = None
        matched_len = -1

        for root in all_root_objects:
            root_norm = normalize_text(root)
            if not root_norm:
                continue

            if re.search(rf"(?<!\w){re.escape(root_norm)}(?!\w)", np_text):
                if len(root_norm) > matched_len:
                    matched_root = root_norm
                    matched_len = len(root_norm)

        candidates.append(matched_root if matched_root else np_text)

    if not candidates:
        literal_roots = []
        for root in all_root_objects:
            root_norm = normalize_text(root)
            if re.search(rf"(?<!\w){re.escape(root_norm)}(?!\w)", phrase_norm):
                literal_roots.append(root_norm)
        candidates = literal_roots

    if owner_root and owner_root not in candidates:
        if re.search(rf"(?<!\w){re.escape(owner_root)}(?!\w)", phrase_norm):
            candidates.insert(0, owner_root)
        elif not candidates:
            candidates = [owner_root]

    candidates = dedupe_keep_order(candidates)
    candidates.sort(key=lambda x: literal_pos(phrase_norm, x))

    if not candidates:
        candidates = [owner_root] if owner_root else [phrase_norm]

    return candidates


def should_use_native_glip_mode(phrase_caption: str, entities: Sequence[str]) -> bool:
    native_nps = get_native_noun_phrases(phrase_caption)
    return len(native_nps) != len(set(native_nps))


def ground_entities_separately(demo, image_bgr: np.ndarray, phrase_caption: str, entities: Sequence[str]) -> Dict[str, Any]:
    """
    Fallback for very long/problematic phrases.

    Instead of dropping the whole phrase, ground each entity separately with GLIP,
    then merge the boxes back into one phrase record.

    The returned record still keeps:
      caption = original phrase_caption
      entities = original entity list

    Labels are remapped so entity 1 -> label 1, entity 2 -> label 2, etc.
    This keeps the downstream GLIP_with_SAM format unchanged.
    """
    all_boxes = []
    all_labels = []
    all_scores = []

    for ent_idx, ent in enumerate(entities, start=1):
        ent = normalize_caption_key(ent)
        if not ent:
            continue

        try:
            pred = run_glip_custom(demo, image_bgr, ent, [ent])
            if pred is None:
                pred = run_glip_native(demo, image_bgr, ent)

            boxes = pred.bbox.detach().cpu()
            labels = pred.get_field("labels").detach().cpu()
            scores = pred.get_field("scores").detach().cpu()

            # For a single-entity GLIP query, useful detections normally have label 1.
            if len(labels) == boxes.shape[0]:
                keep = labels == 1
                if keep.any():
                    boxes = boxes[keep]
                    scores = scores[keep]
                else:
                    # If GLIP returns boxes but labels are unusual, keep them as entity detections.
                    pass

            if boxes.numel() > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_labels.append(torch.full((boxes.shape[0],), ent_idx, dtype=torch.int64))

        except Exception as e:
            print(f"    [WARN] entity-level GLIP failed for entity={ent!r} in phrase={phrase_caption[:120]!r}: {type(e).__name__}: {e}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if all_boxes:
        return {
            "caption": phrase_caption,
            "entities": list(entities),
            "bboxes": torch.cat(all_boxes, dim=0),
            "labels": torch.cat(all_labels, dim=0),
            "scores": torch.cat(all_scores, dim=0),
        }

    return empty_prediction_record(phrase_caption, entities)


def choose_best_prediction(demo, image_bgr: np.ndarray, phrase_caption: str, entities: Sequence[str]):
    """
    Robust phrase grounding.

    Normal path:
      1. Try phrase-level custom GLIP using detected entities.
      2. Try native GLIP only when safe.

    Fallback:
      If the phrase is too long or GLIP crashes, ground each entity separately.
      Empty grounding is used only if phrase-level and entity-level grounding both fail.
    """
    if not entities:
        return empty_prediction_record(phrase_caption, entities)

    max_words = int(os.environ.get("GLIP_MAX_PHRASE_WORDS", "60"))
    max_chars = int(os.environ.get("GLIP_MAX_PHRASE_CHARS", "300"))

    phrase_is_too_long = (
        len(str(phrase_caption).split()) > max_words
        or len(str(phrase_caption)) > max_chars
    )

    def warn(reason: str, err: Exception = None):
        msg = f"    [WARN] GLIP phrase fallback: {reason}"
        if err is not None:
            msg += f" | {type(err).__name__}: {err}"
        msg += f" | phrase={phrase_caption[:160]!r} | entities={list(entities)!r}"
        print(msg)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # First choice: custom phrase-level grounding.
    # This still grounds the entities, but keeps the phrase context.
    try:
        pred_custom = run_glip_custom(demo, image_bgr, phrase_caption, entities)
        if pred_custom is not None:
            return prediction_to_record(pred_custom, phrase_caption, entities)
    except Exception as e:
        warn("custom phrase-level GLIP failed", e)

    # Native GLIP can crash on long Pascal machine captions, so skip it for long phrases.
    if (not phrase_is_too_long) and should_use_native_glip_mode(phrase_caption, entities):
        try:
            pred_native = run_glip_native(demo, image_bgr, phrase_caption)
            return prediction_to_record(pred_native, phrase_caption, entities)
        except Exception as e:
            warn("native phrase-level GLIP failed", e)

    # Better fallback: ground each entity separately.
    try:
        return ground_entities_separately(demo, image_bgr, phrase_caption, entities)
    except Exception as e:
        warn("entity-level fallback failed", e)

    return empty_prediction_record(phrase_caption, entities)


def run_one_candidate(
    demo,
    image_bgr: np.ndarray,
    candidate: str,
    gpt_result: Dict[str, Any],
) -> List[Dict[str, Any]]:
    _, phrases, phrase_ids = Textual_HSG_new(candidate, gpt_result)

    phrases = [normalize_caption_key(x) for x in phrases]
    root_object_by_pid = build_root_object_map(phrases, phrase_ids)
    all_root_objects = [root_object_by_pid[k] for k in sorted(root_object_by_pid)]

    output_records: List[Dict[str, Any]] = []

    for phrase_caption, pid in zip(phrases, phrase_ids):
        entities = infer_entities_for_phrase(
            phrase_caption=phrase_caption,
            phrase_id=int(pid),
            root_object_by_phrase_id=root_object_by_pid,
            all_root_objects=all_root_objects,
        )

        rec = choose_best_prediction(
            demo=demo,
            image_bgr=image_bgr,
            phrase_caption=phrase_caption,
            entities=entities,
        )
        output_records.append(rec)

    return output_records




def extract_image_and_caption(row: Dict[str, Any], source: str) -> tuple[str, str]:
    image_value = row.get("image_path") or row.get("image") or row.get("img_path") or row.get("filename")
    caption_value = row.get("candidate") or row.get("caption") or row.get("text") or row.get("sentence")
    if image_value is None or caption_value is None:
        raise KeyError(f"{source} row requires image_path/image and candidate/caption fields; keys={sorted(row.keys())}")
    return str(image_value), normalize_caption_key(str(caption_value))


def rows_from_json_value(value: Any, source: str) -> List[tuple[str, str]]:
    rows: List[tuple[str, str]] = []
    if isinstance(value, list):
        for index, row in enumerate(value):
            if not isinstance(row, dict):
                raise TypeError(f"{source}[{index}] must be an object")
            rows.append(extract_image_and_caption(row, f"{source}[{index}]"))
        return rows
    if isinstance(value, dict):
        # Original HiFi dict format.
        if all(isinstance(v, dict) and "image_path" in v for v in value.values()):
            for key, record in value.items():
                image_value = str(record["image_path"])
                judgements = record.get("human_judgement", [])
                if judgements:
                    for index, judgement in enumerate(judgements):
                        if not isinstance(judgement, dict) or "caption" not in judgement:
                            raise KeyError(f"{source}[{key!r}].human_judgement[{index}] lacks caption")
                        rows.append((image_value, normalize_caption_key(str(judgement["caption"]))))
                else:
                    caption_value = record.get("candidate") or record.get("caption") or record.get("text") or record.get("sentence")
                    if caption_value is None:
                        raise KeyError(f"{source}[{key!r}] has no caption")
                    rows.append((image_value, normalize_caption_key(str(caption_value))))
            return rows
        # Single list-style row encoded as a JSON object.
        if any(key in value for key in ("image_path", "image", "img_path", "filename")):
            return [extract_image_and_caption(value, source)]
    raise TypeError(f"Unsupported caption manifest structure in {source}")


def load_caption_manifest(path: Path, *, source_row_limit: int = 0) -> tuple[List[tuple[str, str]], int]:
    if not path.is_file():
        raise FileNotFoundError(f"Caption manifest not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        rows: List[tuple[str, str]] = []
        accepted_source_rows = 0
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            if source_row_limit > 0 and accepted_source_rows >= source_row_limit:
                break
            accepted_source_rows += 1
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            rows.extend(rows_from_json_value(value, f"{path}:{line_number}"))
        if not rows:
            raise RuntimeError(f"Caption manifest contains no rows: {path}")
        return rows, accepted_source_rows
    if isinstance(loaded, list) and source_row_limit > 0:
        accepted_values = loaded[:source_row_limit]
        accepted_source_rows = len(accepted_values)
        rows = []
        for index, value in enumerate(accepted_values):
            rows.extend(rows_from_json_value(value, f"{path}[{index}]"))
    else:
        rows = rows_from_json_value(loaded, str(path))
        accepted_source_rows = len(loaded) if isinstance(loaded, list) else (1 if rows else 0)
    if not rows:
        raise RuntimeError(f"Caption manifest contains no rows: {path}")
    return rows, accepted_source_rows


def merge_hsg_mapping(target: Dict[str, Any], caption: str, hsg: Any, source: str) -> None:
    key = normalize_caption_key(caption)
    if not key:
        raise ValueError(f"Empty caption key in {source}")
    if not isinstance(hsg, dict) or not hsg:
        raise TypeError(f"HSG for {key!r} in {source} must be a non-empty dictionary")
    if key in target and target[key] != hsg:
        raise ValueError(f"Conflicting HSG definitions for caption {key!r}")
    target[key] = hsg


def consume_hsg_value(target: Dict[str, Any], value: Any, source: str) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"HSG record in {source} must be a JSON object")
    caption = value.get("caption") or value.get("candidate") or value.get("text") or value.get("sentence")
    hsg = value.get("hsg") or value.get("text_hsg") or value.get("gpt_result")
    if caption is not None and hsg is not None:
        merge_hsg_mapping(target, str(caption), hsg, source)
        return
    if not value:
        raise ValueError(f"Empty HSG object in {source}")
    for key, hsg_value in value.items():
        merge_hsg_mapping(target, str(key), hsg_value, source)


def load_hsg_jsonl(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Text-HSG JSONL not found: {path}")
    result: Dict[str, Any] = {}
    text = path.read_text(encoding="utf-8")
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        for line_number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid HSG JSONL at {path}:{line_number}: {exc}") from exc
            consume_hsg_value(result, value, f"{path}:{line_number}")
    else:
        if isinstance(loaded, list):
            for index, value in enumerate(loaded):
                consume_hsg_value(result, value, f"{path}[{index}]")
        else:
            consume_hsg_value(result, loaded, str(path))
    if not result:
        raise RuntimeError(f"Text-HSG file contains no records: {path}")
    return result


def load_legacy_dataset_records() -> tuple[List[tuple[str, str]], Dict[str, Any]]:
    if not LEGACY_DATASET_FALLBACK:
        raise RuntimeError("CAPTION_MANIFEST and TEXT_HSG_JSONL are required when legacy fallback is disabled")
    score_root = str(HIFI_SCORE_ROOT.resolve(strict=False))
    hpg_root = str(HIFI_HPG_ROOT.resolve(strict=False))
    for path_text in (score_root, hpg_root):
        while path_text in sys.path:
            sys.path.remove(path_text)
    sys.path.insert(0, score_root)
    sys.path.insert(1, hpg_root)
    if "dataset" in sys.modules:
        del sys.modules["dataset"]
    from dataset import annot_loader, gpt_loader
    images, candidates, _, _, _, _ = annot_loader(DATASET)
    gpt_result = {normalize_caption_key(key): value for key, value in gpt_loader(DATASET).items()}
    rows = [(str(image), normalize_caption_key(candidate)) for image, candidate in zip(images, candidates)]
    return rows, gpt_result


def local_images(image_dir: Path) -> OrderedDict[str, Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {image_dir}")
    result: OrderedDict[str, Path] = OrderedDict()
    stems: Dict[str, str] = {}
    for path in sorted(image_dir.iterdir(), key=lambda item: item.name):
        if not (path.is_file() or path.is_symlink()):
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if path.name in result:
            raise RuntimeError(f"Duplicate local image basename: {path.name}")
        previous = stems.get(path.stem)
        if previous is not None and previous != path.name:
            raise RuntimeError(f"Different image names share output stem {path.stem!r}: {previous!r}, {path.name!r}")
        stems[path.stem] = path.name
        result[path.name] = path
    if not result:
        raise RuntimeError(f"No supported images found in {image_dir}")
    return result


def build_input_records() -> tuple[OrderedDict[str, List[str]], Dict[str, Any], Dict[str, Any]]:
    local = local_images(IMAGES_DIR)
    if CAPTION_MANIFEST is not None or TEXT_HSG_JSONL is not None:
        if CAPTION_MANIFEST is None or TEXT_HSG_JSONL is None:
            raise RuntimeError("CAPTION_MANIFEST and TEXT_HSG_JSONL must be provided together")
        rows, accepted_source_rows = load_caption_manifest(
            CAPTION_MANIFEST,
            source_row_limit=SOURCE_ROW_LIMIT,
        )
        hsg_result = load_hsg_jsonl(TEXT_HSG_JSONL)
        input_mode = "explicit_manifest_hsg"
    else:
        rows, hsg_result = load_legacy_dataset_records()
        accepted_source_rows = len(rows)
        input_mode = "legacy_dataset_registration"

    by_image: OrderedDict[str, List[str]] = OrderedDict((name, []) for name in local)
    seen_pairs = set()
    ignored_rows = 0
    for image_value, caption in rows:
        image_name = Path(str(image_value)).name
        if image_name not in local:
            ignored_rows += 1
            continue
        pair = (image_name, caption)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        by_image[image_name].append(caption)

    effective_image_names = list(by_image)
    if ONLY_IMAGE:
        only_name = Path(ONLY_IMAGE).name
        effective_image_names = [name for name in effective_image_names if name == only_name]
        if not effective_image_names:
            raise ValueError(f"ONLY_IMAGE={ONLY_IMAGE!r} not found in shard inputs")
    if LIMIT_IMAGES > 0:
        effective_image_names = effective_image_names[:LIMIT_IMAGES]
    if USE_INTERNAL_SHARDING:
        if SHARD_COUNT < 1 or SHARD_INDEX < 0 or SHARD_INDEX >= SHARD_COUNT:
            raise ValueError("Invalid internal shard metadata")
        effective_image_names = effective_image_names[SHARD_INDEX::SHARD_COUNT]
    if not effective_image_names:
        raise RuntimeError("No images selected for raw GLIP")

    missing_caption_images = [name for name in effective_image_names if not by_image[name]]
    if SOURCE_ROW_LIMIT == 0 and missing_caption_images:
        raise RuntimeError(
            f"{len(missing_caption_images)} shard image(s) have no caption rows; first={missing_caption_images[0]!r}"
        )
    if SOURCE_ROW_LIMIT > 0:
        by_image = OrderedDict(
            (name, by_image[name])
            for name in effective_image_names
            if by_image[name]
        )
        effective_image_names = list(by_image)
        if not effective_image_names:
            raise RuntimeError("No image-caption pairs remain after applying source-row limit")

    expected_captions = {
        caption
        for name in effective_image_names
        for caption in by_image[name]
    }
    missing_hsg = sorted(caption for caption in expected_captions if caption not in hsg_result)
    if missing_hsg:
        raise KeyError(f"{len(missing_hsg)} caption(s) lack Text-HSG; first={missing_hsg[0]!r}")

    metadata = {
        "input_mode": input_mode,
        "source_row_limit": SOURCE_ROW_LIMIT,
        "accepted_source_rows": accepted_source_rows,
        "caption_rows_total": len(rows),
        "caption_rows_ignored_outside_shard": ignored_rows,
        "unique_image_caption_pairs": len(seen_pairs),
        "effective_images": len(effective_image_names),
        "expected_captions": len(expected_captions),
        "hsg_records_total": len(hsg_result),
        "local_images": len(local),
    }
    return by_image, hsg_result, metadata


def validate_glip_artifact(path: Path, expected_candidates: Sequence[str]) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"GLIP artifact missing: {path}")
    try:
        raw = np.load(path, allow_pickle=True)
    except Exception as exc:
        raise RuntimeError(f"Could not load GLIP artifact {path}: {exc}") from exc
    value = unwrap_numpy_object(raw)
    if not isinstance(value, dict) or not value:
        raise TypeError("GLIP artifact root must be a non-empty dictionary")
    expected = list(expected_candidates)
    if set(value) != set(expected):
        missing = sorted(set(expected) - set(value))
        extra = sorted(set(value) - set(expected))
        raise ValueError(f"GLIP candidate mismatch: missing={missing[:5]}, extra={extra[:5]}")
    phrase_count = 0
    detection_count = 0
    candidate_summaries: Dict[str, Any] = {}
    for candidate in expected:
        records = value[candidate]
        if not isinstance(records, list) or not records:
            raise TypeError(f"GLIP candidate {candidate!r} must map to a non-empty list")
        candidate_detections = 0
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(f"GLIP record {candidate!r}[{index}] is not a dictionary")
            required = {"caption", "entities", "bboxes", "labels", "scores"}
            missing_keys = sorted(required - set(record))
            if missing_keys:
                raise KeyError(f"GLIP record {candidate!r}[{index}] missing {missing_keys}")
            if not isinstance(record["caption"], str) or not record["caption"].strip():
                raise TypeError(f"GLIP record {candidate!r}[{index}].caption must be non-empty text")
            if not isinstance(record["entities"], (list, tuple)):
                raise TypeError(f"GLIP record {candidate!r}[{index}].entities must be a list")
            boxes = tensor_to_numpy(record["bboxes"])
            labels = tensor_to_numpy(record["labels"])
            scores = tensor_to_numpy(record["scores"])
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError(f"GLIP bboxes must have shape N x 4; got {boxes.shape}")
            if labels.ndim != 1 or scores.ndim != 1:
                raise ValueError("GLIP labels and scores must be one-dimensional")
            if len(labels) != len(boxes) or len(scores) != len(boxes):
                raise ValueError("GLIP bboxes, labels, and scores lengths differ")
            if boxes.size and not np.all(np.isfinite(boxes)):
                raise ValueError("GLIP bboxes contain non-finite values")
            if labels.size and not np.all(np.isfinite(labels)):
                raise ValueError("GLIP labels contain non-finite values")
            if not np.issubdtype(labels.dtype, np.integer):
                raise TypeError(f"GLIP labels must use an integer dtype; got {labels.dtype}")
            if scores.size and not np.all(np.isfinite(scores)):
                raise ValueError("GLIP scores contain non-finite values")
            phrase_count += 1
            candidate_detections += int(len(boxes))
            detection_count += int(len(boxes))
        candidate_summaries[candidate] = {
            "phrase_records": len(records),
            "detections": candidate_detections,
        }
    return {
        "candidate_count": len(expected),
        "phrase_record_count": phrase_count,
        "detection_count": detection_count,
        "candidates": candidate_summaries,
    }


def generator_summary_path() -> Path:
    explicit = os.environ.get("GLIP_RAW_GENERATOR_SUMMARY_JSON", os.environ.get("GENERATOR_SUMMARY_JSON", "")).strip()
    if explicit:
        return Path(explicit).expanduser()
    filename = (
        f"glip_raw_{sanitize_component(RUN_ID)}_"
        f"part{SHARD_INDEX:04d}_of_{SHARD_COUNT:04d}.json"
    )
    log_dir = os.environ.get("LOG_DIR", "").strip()
    if log_dir:
        return Path(log_dir).expanduser() / "generator_summaries" / filename
    return OUT_DIR / "_generator_summaries" / filename


def main() -> None:
    started_at = utc_now()
    start_clock = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = generator_summary_path()
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "status": "running",
        "stage": "glip_raw",
        "dataset": DATASET,
        "run_id": RUN_ID,
        "shard_index": SHARD_INDEX,
        "shard_count": SHARD_COUNT,
        "internal_sharding": USE_INTERNAL_SHARDING,
        "dry_run": DRY_RUN,
        "fail_fast": FAIL_FAST,
        "images_dir": str(IMAGES_DIR.resolve(strict=False)),
        "output_dir": str(OUT_DIR.resolve(strict=False)),
        "caption_manifest": str(CAPTION_MANIFEST.resolve(strict=False)) if CAPTION_MANIFEST else None,
        "text_hsg_jsonl": str(TEXT_HSG_JSONL.resolve(strict=False)) if TEXT_HSG_JSONL else None,
        "glip_repo": str(GLIP_REPO.resolve(strict=False)),
        "glip_config": str(CONFIG_FILE.resolve(strict=False)),
        "glip_weight": str(WEIGHT_FILE.resolve(strict=False)),
        "device": DEVICE,
        "min_image_size": MIN_IMAGE_SIZE,
        "confidence_threshold": GLIPDEMO_CONFIDENCE_THRESHOLD,
        "postprocess_threshold": POSTPROCESS_THRESHOLD,
        "summary_path": str(summary_path.resolve(strict=False)),
        "started_at_utc": started_at,
        "selected_images": 0,
        "selected_captions": 0,
        "generated_outputs": 0,
        "valid_existing_outputs": 0,
        "invalid_existing_outputs": 0,
        "missing_outputs": 0,
        "would_generate_outputs": 0,
        "failed_images": 0,
        "images": [],
    }
    failures: List[Dict[str, Any]] = []
    demo = None
    cv2_module = None
    runtime_initialized = False
    try:
        by_image, gpt_result, input_metadata = build_input_records()
        image_names = list(by_image)
        if ONLY_IMAGE:
            only_name = Path(ONLY_IMAGE).name
            image_names = [name for name in image_names if name == only_name]
            if not image_names:
                raise ValueError(f"ONLY_IMAGE={ONLY_IMAGE!r} not found in shard inputs")
        if LIMIT_IMAGES > 0:
            image_names = image_names[:LIMIT_IMAGES]
        if USE_INTERNAL_SHARDING:
            if SHARD_COUNT < 1 or SHARD_INDEX < 0 or SHARD_INDEX >= SHARD_COUNT:
                raise ValueError("Invalid internal shard metadata")
            image_names = image_names[SHARD_INDEX::SHARD_COUNT]
        if not image_names:
            raise RuntimeError("No images selected for raw GLIP")
        summary.update(input_metadata)
        summary["selected_images"] = len(image_names)
        summary["selected_captions"] = sum(len(by_image[name]) for name in image_names)
        print(f"Dataset           : {DATASET}")
        print(f"Input mode        : {input_metadata['input_mode']}")
        print(f"Images to process : {len(image_names)}")
        print(f"Captions selected : {summary['selected_captions']}")
        print(f"Output dir        : {OUT_DIR}")
        print(f"Images dir        : {IMAGES_DIR}")
        print(f"GLIP confidence   : {GLIPDEMO_CONFIDENCE_THRESHOLD}")
        print(f"Postprocess thresh: {POSTPROCESS_THRESHOLD}")
        print(f"Dry run           : {DRY_RUN}")
        rtpt = RTPT(
            name_initials=RTPT_INITIALS,
            experiment_name=f"GLIPRAW_{sanitize_component(DATASET)}",
            max_iterations=max(1, len(image_names)),
        )
        rtpt.start()
        for image_index, image_name in enumerate(image_names, start=1):
            item_start = time.perf_counter()
            image_path = IMAGES_DIR / image_name
            output_path = OUT_DIR / f"{image_path.stem}.npy"
            expected_candidates = by_image[image_name]
            item: Dict[str, Any] = {
                "index": image_index,
                "image_name": image_name,
                "image_path": str(image_path.resolve(strict=False)),
                "output_path": str(output_path.resolve(strict=False)),
                "expected_candidates": len(expected_candidates),
                "status": "running",
            }
            try:
                existing_valid = False
                existing_validation = None
                if output_path.exists():
                    try:
                        existing_validation = validate_glip_artifact(output_path, expected_candidates)
                        existing_valid = True
                    except Exception as exc:
                        summary["invalid_existing_outputs"] += 1
                        item["existing_validation_error"] = f"{type(exc).__name__}: {exc}"
                else:
                    summary["missing_outputs"] += 1
                if existing_valid:
                    summary["valid_existing_outputs"] += 1
                    item["status"] = "skipped_valid_existing"
                    item["artifact"] = existing_validation
                    print(f"[{image_index}/{len(image_names)}] SKIP valid existing {output_path.name}", flush=True)
                elif DRY_RUN:
                    summary["would_generate_outputs"] += 1
                    item["status"] = "dry_run_would_generate"
                    print(f"[{image_index}/{len(image_names)}] DRY RUN would generate {image_name}", flush=True)
                else:
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Shard image not found: {image_path}")
                    if demo is None:
                        if not GLIP_REPO.is_dir():
                            raise FileNotFoundError(f"GLIP repo not found: {GLIP_REPO}")
                        if not CONFIG_FILE.is_file():
                            raise FileNotFoundError(f"GLIP config not found: {CONFIG_FILE}")
                        if not WEIGHT_FILE.is_file():
                            raise FileNotFoundError(f"GLIP weight not found: {WEIGHT_FILE}")
                        init_runtime_imports()
                        import cv2 as cv2_import
                        cv2_module = cv2_import
                        demo = init_glip_demo()
                        runtime_initialized = True
                        summary["runtime_initialized"] = True
                        print("GLIP initialized", flush=True)
                    image_bgr = cv2_module.imread(str(image_path), cv2_module.IMREAD_COLOR)
                    if image_bgr is None:
                        raise RuntimeError(f"Failed to load image with cv2: {image_path}")
                    per_image_output: Dict[str, List[Dict[str, Any]]] = {}
                    for candidate_index, candidate in enumerate(expected_candidates):
                        print(f"  - candidate[{candidate_index:02d}] {candidate}", flush=True)
                        per_image_output[candidate] = run_one_candidate(
                            demo=demo,
                            image_bgr=image_bgr,
                            candidate=candidate,
                            gpt_result=gpt_result[candidate],
                        )
                    atomic_save_numpy(output_path, per_image_output)
                    artifact_validation = validate_glip_artifact(output_path, expected_candidates)
                    summary["generated_outputs"] += 1
                    item["status"] = "generated"
                    item["artifact"] = artifact_validation
                    print(f"Saved: {output_path}", flush=True)
            except Exception as exc:
                summary["failed_images"] += 1
                item["status"] = "failed"
                item["error_type"] = type(exc).__name__
                item["error"] = str(exc)
                failures.append({"image_name": image_name, "error_type": type(exc).__name__, "error": str(exc)})
                print(f"[ERROR] {image_name}: {type(exc).__name__}: {exc}", flush=True)
                if FAIL_FAST:
                    raise
            finally:
                item["wall_clock_seconds"] = round(time.perf_counter() - item_start, 6)
                summary["images"].append(item)
                rtpt.step(subtitle=f"{image_index}/{len(image_names)} {image_name}")
        if failures:
            raise RuntimeError(f"Raw GLIP failed for {len(failures)} image(s)")
        summary["status"] = "dry_run_passed" if DRY_RUN else "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error_type"] = type(exc).__name__
        summary["error"] = str(exc)
        raise
    finally:
        summary.setdefault("runtime_initialized", runtime_initialized)
        summary["finished_at_utc"] = utc_now()
        summary["wall_clock_seconds"] = round(time.perf_counter() - start_clock, 6)
        atomic_write_json(summary_path, summary)
        print()
        print(f"Raw GLIP generator status: {summary['status']}", flush=True)
        print(f"Generator summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
