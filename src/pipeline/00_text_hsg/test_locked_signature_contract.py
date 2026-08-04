#!/usr/bin/env python3
"""Static Stage 00 contract checks without importing model libraries."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LOCKED = {
    "pipeline_mode": "author_additive_v1_single_pass_nonthinking",
    "prompt_version": "hifi_paper_style_v1_plus_author_alignment_v1",
    "model_name": "Qwen/Qwen3-32B",
    "qwen_no_thinking": True,
    "max_new_tokens": 512,
    "temperature": 0.0,
    "top_p": 0.9,
    "seed": 1234,
    "normalizer_mode": "off",
    "normalizer_max_new_tokens": 0,
    "normalizer_repair_enabled": False,
    "fallback_on_error": False,
}


def parse(path: Path) -> ast.Module:
    return ast.parse(
        path.read_text(encoding="utf-8"),
        filename=str(path),
    )


def literal_assignment(
    tree: ast.Module,
    name: str,
) -> Any:
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue

        if any(
            isinstance(target, ast.Name)
            and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)

    raise ValueError(f"Assignment {name!r} not found")


def function_dump(
    tree: ast.Module,
    name: str,
) -> str:
    node = next(
        (
            item
            for item in tree.body
            if isinstance(item, ast.FunctionDef)
            and item.name == name
        ),
        None,
    )

    if node is None:
        raise ValueError(f"Function {name!r} not found")

    return ast.dump(node, include_attributes=False)


def return_dict_mapping(
    tree: ast.Module,
    function_name: str,
) -> dict[str, ast.AST]:
    """Resolve a dictionary returned directly or through a local variable.

    Supported forms include:

        return {...}

        signature_data = {...}
        return signature_data

        signature_data = {...}
        return hash_value, signature_data
    """
    function = next(
        (
            item
            for item in tree.body
            if isinstance(item, ast.FunctionDef)
            and item.name == function_name
        ),
        None,
    )

    if function is None:
        raise ValueError(
            f"Function {function_name!r} not found"
        )

    local_dict_assignments: dict[str, ast.Dict] = {}

    for node in ast.walk(function):
        if not isinstance(node, ast.Assign):
            continue

        if not isinstance(node.value, ast.Dict):
            continue

        for target in node.targets:
            if isinstance(target, ast.Name):
                local_dict_assignments[target.id] = node.value

    dictionary_node: ast.Dict | None = None

    for node in ast.walk(function):
        if not isinstance(node, ast.Return):
            continue

        if node.value is None:
            continue

        if isinstance(node.value, ast.Tuple):
            candidates = list(node.value.elts)
        else:
            candidates = [node.value]

        for candidate in candidates:
            if isinstance(candidate, ast.Dict):
                dictionary_node = candidate
                break

            if (
                isinstance(candidate, ast.Name)
                and candidate.id in local_dict_assignments
            ):
                dictionary_node = local_dict_assignments[
                    candidate.id
                ]
                break

        if dictionary_node is not None:
            break

    if dictionary_node is None:
        raise ValueError(
            "Dictionary return not found in "
            f"{function_name}; local dictionary variables found: "
            f"{sorted(local_dict_assignments)}"
        )

    result: dict[str, ast.AST] = {}

    for key, value in zip(
        dictionary_node.keys,
        dictionary_node.values,
    ):
        if not (
            isinstance(key, ast.Constant)
            and isinstance(key.value, str)
        ):
            continue

        result[key.value] = value

    if not result:
        raise ValueError(
            f"Resolved dictionary in {function_name} is empty"
        )

    return result


def evaluate_locked_value(
    node: ast.AST,
    constants: dict[str, Any],
):
    if isinstance(node, ast.Constant):
        return node.value

    if isinstance(node, ast.Name):
        if node.id not in constants:
            raise ValueError(
                f"Unknown contract constant: {node.id}"
            )
        return constants[node.id]

    raise ValueError(
        "Unsupported locked-value AST: "
        + ast.dump(node, include_attributes=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-generator",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--generator",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--sharder",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--wrapper",
        required=True,
        type=Path,
    )
    parser.add_argument(
        "--output-json",
        required=True,
        type=Path,
    )
    args = parser.parse_args()

    base_generator_tree = parse(args.base_generator)
    generator_tree = parse(args.generator)
    sharder_tree = parse(args.sharder)

    base_prompt = literal_assignment(
        base_generator_tree,
        "PAPER_PROMPT_TEMPLATE",
    )
    proposed_prompt = literal_assignment(
        generator_tree,
        "PAPER_PROMPT_TEMPLATE",
    )

    if proposed_prompt != base_prompt:
        raise ValueError(
            "The canonical Stage 00 prompt changed."
        )

    for function_name in (
        "generate_raw_text",
        "generate_hsg",
    ):
        if function_dump(
            base_generator_tree,
            function_name,
        ) != function_dump(
            generator_tree,
            function_name,
        ):
            raise ValueError(
                f"Generator function changed: {function_name}"
            )

    generator_constants = {
        "PIPELINE_MODE": literal_assignment(
            generator_tree,
            "PIPELINE_MODE",
        ),
        "PROMPT_VERSION": literal_assignment(
            generator_tree,
            "PROMPT_VERSION",
        ),
        "LOCKED_MODEL_NAME": literal_assignment(
            generator_tree,
            "LOCKED_MODEL_NAME",
        ),
        "LOCKED_MAX_NEW_TOKENS": literal_assignment(
            generator_tree,
            "LOCKED_MAX_NEW_TOKENS",
        ),
        "LOCKED_TOP_P": literal_assignment(
            generator_tree,
            "LOCKED_TOP_P",
        ),
        "LOCKED_SEED": literal_assignment(
            generator_tree,
            "LOCKED_SEED",
        ),
        "LOCKED_NORMALIZER_REPAIR_ENABLED": (
            literal_assignment(
                generator_tree,
                "LOCKED_NORMALIZER_REPAIR_ENABLED",
            )
        ),
    }

    generator_signature = return_dict_mapping(
        generator_tree,
        "build_run_signature",
    )

    generator_expected_nodes = {
        "pipeline_mode": "PIPELINE_MODE",
        "prompt_version": "PROMPT_VERSION",
        "model_name": "LOCKED_MODEL_NAME",
        "qwen_no_thinking": True,
        "max_new_tokens": "LOCKED_MAX_NEW_TOKENS",
        "temperature": 0.0,
        "top_p": "LOCKED_TOP_P",
        "seed": "LOCKED_SEED",
        "normalizer_mode": "off",
        "normalizer_max_new_tokens": 0,
        "normalizer_repair_enabled": (
            "LOCKED_NORMALIZER_REPAIR_ENABLED"
        ),
        "fallback_on_error": False,
    }

    for key, expected in generator_expected_nodes.items():
        if key not in generator_signature:
            raise ValueError(
                f"Generator signature lacks {key!r}"
            )

        actual = evaluate_locked_value(
            generator_signature[key],
            generator_constants,
        )

        expected_value = (
            generator_constants[expected]
            if isinstance(expected, str)
            and expected in generator_constants
            else expected
        )

        if actual != expected_value:
            raise ValueError(
                f"Generator signature mismatch for {key}: "
                f"{actual!r} != {expected_value!r}"
            )

    sharder_constants = {
        name: literal_assignment(sharder_tree, name)
        for name in (
            "LOCKED_PIPELINE_MODE",
            "LOCKED_PROMPT_VERSION",
            "LOCKED_MODEL_NAME",
            "LOCKED_MAX_NEW_TOKENS",
            "LOCKED_TEMPERATURE",
            "LOCKED_TOP_P",
            "LOCKED_SEED",
            "LOCKED_NORMALIZER_MODE",
            "LOCKED_NORMALIZER_MAX_NEW_TOKENS_SIGNATURE",
            "LOCKED_NORMALIZER_REPAIR_ENABLED",
            "LOCKED_FALLBACK_ON_ERROR",
            "LOCKED_TORCH_DTYPE",
            "LOCKED_DEVICE_MAP",
            "LOCKED_GPU_GROUP_CONTRACT_VERSION",
            "LOCKED_GPUS_PER_WORKER",
            "LOCKED_MAX_WORKERS",
            "LOCKED_GPU_GROUPS_POLICY",
        )
    }

    sharder_signature = return_dict_mapping(
        sharder_tree,
        "expected_signature_data",
    )

    sharder_expected = {
        "pipeline_mode": "LOCKED_PIPELINE_MODE",
        "prompt_version": "LOCKED_PROMPT_VERSION",
        "model_name": "LOCKED_MODEL_NAME",
        "qwen_no_thinking": True,
        "max_new_tokens": "LOCKED_MAX_NEW_TOKENS",
        "temperature": "LOCKED_TEMPERATURE",
        "top_p": "LOCKED_TOP_P",
        "seed": "LOCKED_SEED",
        "normalizer_mode": "LOCKED_NORMALIZER_MODE",
        "normalizer_max_new_tokens": (
            "LOCKED_NORMALIZER_MAX_NEW_TOKENS_SIGNATURE"
        ),
        "normalizer_repair_enabled": (
            "LOCKED_NORMALIZER_REPAIR_ENABLED"
        ),
        "fallback_on_error": (
            "LOCKED_FALLBACK_ON_ERROR"
        ),
    }

    for key, expected_name in sharder_expected.items():
        if key not in sharder_signature:
            raise ValueError(
                f"Sharder signature lacks {key!r}"
            )

        expected_value = (
            sharder_constants[expected_name]
            if isinstance(expected_name, str)
            and expected_name in sharder_constants
            else expected_name
        )

        actual_value = evaluate_locked_value(
            sharder_signature[key],
            sharder_constants,
        )

        if actual_value != expected_value:
            raise ValueError(
                f"Sharder signature mismatch for {key}: "
                f"{actual_value!r} != {expected_value!r}"
            )

    launcher_signature_keys = {
        "launcher_gpu_contract_version",
        "launcher_gpu_group_policy",
        "launcher_gpus_per_worker",
        "launcher_max_workers",
        "launcher_resolved_gpu_groups",
        "launcher_generator_sha256",
        "launcher_sharder_sha256",
        "launcher_prompt_sha256",
    }

    missing_generator_launcher_keys = sorted(
        launcher_signature_keys - set(generator_signature)
    )
    missing_sharder_launcher_keys = sorted(
        launcher_signature_keys - set(sharder_signature)
    )

    if missing_generator_launcher_keys:
        raise ValueError(
            "Generator signature lacks grouped-launcher keys: "
            + repr(missing_generator_launcher_keys)
        )

    if missing_sharder_launcher_keys:
        raise ValueError(
            "Sharder signature lacks grouped-launcher keys: "
            + repr(missing_sharder_launcher_keys)
        )

    if sharder_constants["LOCKED_TORCH_DTYPE"] != "bfloat16":
        raise ValueError("Stage 00 dtype must remain bfloat16")
    if sharder_constants["LOCKED_DEVICE_MAP"] != "auto":
        raise ValueError("Stage 00 device_map must remain auto")
    if sharder_constants["LOCKED_GPUS_PER_WORKER"] != 4:
        raise ValueError("Stage 00 must use four GPUs per worker")
    if sharder_constants["LOCKED_MAX_WORKERS"] != 4:
        raise ValueError("Stage 00 must permit at most four workers")
    if sharder_constants["LOCKED_GPU_GROUPS_POLICY"] != "auto":
        raise ValueError("Stage 00 production grouping policy must be auto")

    function_names = {
        node.name
        for node in sharder_tree.body
        if isinstance(node, ast.FunctionDef)
    }
    for required_function in (
        "resolve_gpu_groups",
        "select_free_gpu_groups",
        "extract_prompt_sha256",
    ):
        if required_function not in function_names:
            raise ValueError(
                f"Grouped Stage 00 function missing: {required_function}"
            )

    normalized_generator_contract = {
        "pipeline_mode": generator_constants["PIPELINE_MODE"],
        "prompt_version": generator_constants["PROMPT_VERSION"],
        "model_name": generator_constants["LOCKED_MODEL_NAME"],
        "qwen_no_thinking": True,
        "max_new_tokens": generator_constants[
            "LOCKED_MAX_NEW_TOKENS"
        ],
        "temperature": 0.0,
        "top_p": generator_constants["LOCKED_TOP_P"],
        "seed": generator_constants["LOCKED_SEED"],
        "normalizer_mode": "off",
        "normalizer_max_new_tokens": 0,
        "normalizer_repair_enabled": generator_constants[
            "LOCKED_NORMALIZER_REPAIR_ENABLED"
        ],
        "fallback_on_error": False,
    }

    normalized_sharder_contract = {
        "pipeline_mode": sharder_constants[
            "LOCKED_PIPELINE_MODE"
        ],
        "prompt_version": sharder_constants[
            "LOCKED_PROMPT_VERSION"
        ],
        "model_name": sharder_constants[
            "LOCKED_MODEL_NAME"
        ],
        "qwen_no_thinking": True,
        "max_new_tokens": sharder_constants[
            "LOCKED_MAX_NEW_TOKENS"
        ],
        "temperature": sharder_constants[
            "LOCKED_TEMPERATURE"
        ],
        "top_p": sharder_constants["LOCKED_TOP_P"],
        "seed": sharder_constants["LOCKED_SEED"],
        "normalizer_mode": sharder_constants[
            "LOCKED_NORMALIZER_MODE"
        ],
        "normalizer_max_new_tokens": sharder_constants[
            "LOCKED_NORMALIZER_MAX_NEW_TOKENS_SIGNATURE"
        ],
        "normalizer_repair_enabled": sharder_constants[
            "LOCKED_NORMALIZER_REPAIR_ENABLED"
        ],
        "fallback_on_error": sharder_constants[
            "LOCKED_FALLBACK_ON_ERROR"
        ],
    }

    if normalized_generator_contract != normalized_sharder_contract:
        raise ValueError(
            "Generator and sharder locked contracts differ."
        )

    wrapper_text = args.wrapper.read_text(
        encoding="utf-8"
    )

    required_wrapper_fragments = [
        'LOCKED_MODEL_NAME="Qwen/Qwen3-32B"',
        'LOCKED_QWEN_NO_THINKING="1"',
        'LOCKED_NORMALIZER_MODE="off"',
        'LOCKED_TORCH_DTYPE="bfloat16"',
        'LOCKED_DEVICE_MAP="auto"',
        'LOCKED_GPU_GROUPS="auto"',
        'LOCKED_GPUS_PER_WORKER="4"',
        'LOCKED_MAX_WORKERS="4"',
        '--gpu-groups "$GPU_GROUPS"',
        '--gpus-per-worker "$GPUS_PER_WORKER"',
        '--max-workers "$MAX_WORKERS"',
        'generator_dry_run)',
        'CMD+=(--dry-run)',
        'runtime_initialized=false',
        'model_initialized=false',
        'generated_outputs=0',
    ]

    missing_fragments = [
        fragment
        for fragment in required_wrapper_fragments
        if fragment not in wrapper_text
    ]

    if missing_fragments:
        raise ValueError(
            "Wrapper lacks locked contract fragments: "
            + repr(missing_fragments)
        )

    prompt_sha256 = hashlib.sha256(
        proposed_prompt.encode("utf-8")
    ).hexdigest()

    result = {
        "status": "passed",
        "completed_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "production_modified": False,
        "model_imported": False,
        "model_initialized": False,
        "inference_started": False,
        "prompt_sha256": prompt_sha256,
        "prompt_unchanged": True,
        "generate_raw_text_ast_unchanged": True,
        "generate_hsg_ast_unchanged": True,
        "generator_contract": normalized_generator_contract,
        "sharder_contract": normalized_sharder_contract,
        "generator_and_sharder_contracts_match": True,
        "wrapper_generator_dry_run_present": True,
        "stage00_gpu_group_contract": {
            "version": sharder_constants[
                "LOCKED_GPU_GROUP_CONTRACT_VERSION"
            ],
            "policy": sharder_constants[
                "LOCKED_GPU_GROUPS_POLICY"
            ],
            "gpus_per_worker": sharder_constants[
                "LOCKED_GPUS_PER_WORKER"
            ],
            "max_workers": sharder_constants[
                "LOCKED_MAX_WORKERS"
            ],
            "torch_dtype": sharder_constants[
                "LOCKED_TORCH_DTYPE"
            ],
            "device_map": sharder_constants[
                "LOCKED_DEVICE_MAP"
            ],
        },
        "grouped_launcher_signature_bound": True,
    }

    args.output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    args.output_json.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print("Stage 00 prompt unchanged: PASS")
    print("Stage 00 generation functions unchanged: PASS")
    print("Generator/sharder locked signature: PASS")
    print("Model imported: NO")
    print("Model initialized: NO")
    print("Inference started: NO")


if __name__ == "__main__":
    main()
