#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RELATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
ARTICLES = {"a", "an", "the"}
LIGHT_DESCRIPTORS = {
    "young", "old", "small", "large", "big", "little", "long",
    "short", "empty", "first", "second", "another",
}
COLOR_WORDS = {
    "black", "blue", "brown", "gray", "green", "grey", "orange",
    "pink", "purple", "red", "white", "yellow",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"Expected JSON object at {path}:{line_number}")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def normalize_text(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[_-]+", " ", text)
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return " ".join(text.split())


def unique_nonempty(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = " ".join(str(value).split())
        key = normalize_text(cleaned)
        if cleaned and key and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output


def content_tokens(value: str) -> list[str]:
    tokens = normalize_text(value).split()
    while tokens and tokens[0] in ARTICLES:
        tokens.pop(0)
    return tokens


def lexical_aliases(label: str) -> list[str]:
    original = " ".join(label.split())
    tokens = content_tokens(original)
    aliases = [original]
    if tokens:
        aliases.append(" ".join(tokens))
        reduced = list(tokens)
        while len(reduced) > 1 and (
            reduced[0] in COLOR_WORDS or reduced[0] in LIGHT_DESCRIPTORS
        ):
            reduced.pop(0)
        if reduced:
            aliases.append(" ".join(reduced))
        aliases.append(tokens[-1])
    return unique_nonempty(aliases)


def token_overlap(left: str, right: str) -> float:
    left_tokens = set(content_tokens(left))
    right_tokens = set(content_tokens(right))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / max(
        1, min(len(left_tokens), len(right_tokens))
    )


def matching_inventory_aliases(label: str, inventory: list[Any]) -> list[str]:
    label_tokens = content_tokens(label)
    aliases: list[str] = []
    for raw_value in inventory:
        value = " ".join(str(raw_value).split())
        value_tokens = content_tokens(value)
        if not value_tokens:
            continue
        exact_sequence = value_tokens == label_tokens
        head_match = bool(
            value_tokens and label_tokens and value_tokens[-1] == label_tokens[-1]
        )
        if exact_sequence or head_match or token_overlap(label, value) >= 0.5:
            aliases.extend(lexical_aliases(value))
    return unique_nonempty(aliases)


def matching_phrase_hints(label: str, hints: list[Any]) -> list[str]:
    return unique_nonempty([
        " ".join(str(raw_hint).split())
        for raw_hint in hints
        if raw_hint and token_overlap(label, str(raw_hint)) >= 0.5
    ])


def build_role_metadata(
    label: str,
    inventory: list[Any],
    hints: list[Any],
) -> tuple[list[str], list[str]]:
    aliases = unique_nonempty(
        lexical_aliases(label) + matching_inventory_aliases(label, inventory)
    )
    grounding_phrases = unique_nonempty(
        [label] + matching_phrase_hints(label, hints) + aliases
    )
    return aliases, grounding_phrases


def required_text(row: dict[str, Any], field: str) -> str:
    value = str(row.get(field, "")).strip()
    if not value:
        raise KeyError(f"Relation row lacks required field {field!r}")
    return value


def validate_relation_id(value: str) -> str:
    if not RELATION_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "Unsafe relation_id. Allowed pattern: "
            "^[A-Za-z0-9][A-Za-z0-9._-]*$; received "
            f"{value!r}"
        )
    return value


def format_seconds(value: float | None) -> str:
    if value is None:
        return "unknown"
    seconds = max(0, int(round(value)))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--relations", required=True)
    parser.add_argument("--preprocess-root", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    args = parser.parse_args()

    started = time.time()
    relation_path = Path(args.relations).resolve()
    preprocess_root = Path(args.preprocess_root).resolve()
    output_path = Path(args.output_jsonl).resolve()
    summary_path = Path(args.summary_json).resolve()
    if not relation_path.is_file():
        raise FileNotFoundError(relation_path)

    rows = read_jsonl(relation_path)
    prepared: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, relation_row in enumerate(rows, start=1):
        relation_id = validate_relation_id(required_text(relation_row, "relation_id"))
        if relation_id in seen_ids:
            raise ValueError(f"Duplicate relation_id: {relation_id}")
        seen_ids.add(relation_id)

        image_path = Path(required_text(relation_row, "image_path")).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        image_name = image_path.name
        image_stem = image_path.stem
        subject_label = required_text(relation_row, "subject")
        object_label = required_text(relation_row, "object")
        hsg_inventory = relation_row.get("hsg_object_inventory", [])
        hsg_hints = relation_row.get("hsg_phrase_hints", [])
        if not isinstance(hsg_inventory, list):
            hsg_inventory = []
        if not isinstance(hsg_hints, list):
            hsg_hints = []
        subject_aliases, subject_grounding_phrases = build_role_metadata(
            subject_label, hsg_inventory, hsg_hints
        )
        object_aliases, object_grounding_phrases = build_role_metadata(
            object_label, hsg_inventory, hsg_hints
        )

        prepared_row = dict(relation_row)
        prepared_row.update({
            "pipeline_item_id": relation_id,
            "item_id": relation_id,
            "relation_index": index - 1,
            "raw_glip_path": str(preprocess_root / "GLIP" / f"{image_stem}.npy"),
            "glip_with_sam_path": str(
                preprocess_root / "GLIP_with_SAM" / f"{image_stem}.npy"
            ),
            "sam_path": str(
                preprocess_root / "SAM" / f"{image_name}_sam_result.npy"
            ),
            "oneformer_path": str(
                preprocess_root / "OneFormer" / f"{image_stem}.npy"
            ),
            "depth_path": str(
                preprocess_root / "depth_maps" / f"{image_stem}.npy"
            ),
            "subject_entity_aliases": subject_aliases,
            "object_entity_aliases": object_aliases,
            "subject_grounding_phrases": subject_grounding_phrases,
            "object_grounding_phrases": object_grounding_phrases,
        })
        for artifact_field in (
            "raw_glip_path", "glip_with_sam_path", "sam_path",
            "oneformer_path", "depth_path",
        ):
            artifact_path = Path(prepared_row[artifact_field])
            if not artifact_path.is_file():
                raise FileNotFoundError(f"{artifact_field}: {artifact_path}")
        prepared.append(prepared_row)

        elapsed = time.time() - started
        average = elapsed / index
        remaining = average * (len(rows) - index)
        print(
            f"[RTPT] candidate manifest {index}/{len(rows)} "
            f"relation={relation_id} elapsed={format_seconds(elapsed)} "
            f"remaining={format_seconds(remaining)}",
            flush=True,
        )

    write_jsonl(output_path, prepared)
    summary = {
        "schema_version": 2,
        "stage": "03_prepare_candidate_manifest",
        "status": "complete",
        "started_at_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_clock_seconds": round(time.time() - started, 6),
        "inputs": {
            "relations_jsonl": str(relation_path),
            "relations_sha256": sha256_file(relation_path),
            "preprocess_root": str(preprocess_root),
        },
        "outputs": {
            "candidate_manifest_jsonl": str(output_path),
            "candidate_manifest_sha256": sha256_file(output_path),
        },
        "counts": {
            "relation_rows": len(rows),
            "prepared_rows": len(prepared),
            "unique_relation_ids": len(seen_ids),
        },
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(summary_path)
    print("Candidate manifest:", output_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
