#!/usr/bin/env python3
from __future__ import annotations

import py_compile
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "src/pipeline/run_pipeline.sh",
    "src/pipeline/00_text_hsg/generate_text_hsg_qwen.py",
    "src/pipeline/01_relation_extraction/relcf_50_extract_standard_benchmark_relations_llm_captionlevel_v7_parallel_safe.py",
    "src/pipeline/01_relation_extraction/run_relation_extraction_sharded.py",
    "src/pipeline/02_preprocessing/generators/generate_glip_raw.py",
    "src/pipeline/02_preprocessing/generators/generate_glip_with_sam.py",
    "src/pipeline/03_candidate_masks/generate_relation_candidate_masks.py",
    "src/pipeline/03_candidate_masks/relcf_113_clean_real_mask_recovery_pairs.py",
    "src/pipeline/04_clean_rank_pairs/relcf_113_clean_real_mask_recovery_pairs.py",
    "src/pipeline/05_verifier_crops/relcf_51_build_standard_benchmark_outline_crops_v3.py",
    "src/pipeline/05_verifier_crops/relcf_117_prepare_direct_mask_locked_crops.py",
    "src/pipeline/06_qwen_verifier/relcf_19_qwen3vl32b_exact_relation_consistency.py",
    "src/pipeline/06_qwen_verifier/run_qwen_verifier_sharded.py",
    "src/pipeline/07_relation_selection/aggregate_and_select_relation_pairs.py",
    "src/hifi_runtime/score.py",
    "src/hifi_runtime/blip2_matching_and_scoring_rtpt.py",
    "src/relation_scoring/stage08r12f_locked_b020_g010_universal_rawonly.sh",
    "src/relation_scoring/blip2_matching_and_scoring_rtpt_relation_aug_r12a_v5.py",
    "src/evaluation/stage08r12h_build_relation_maps.py",
    "src/evaluation/stage08r12h_append_relation_scores.py",
    "src/evaluation/stage08r12h_score_and_evaluate.py",
    "third_party/lavis_patch/lavis/models/blip2_models/blip2_qformer.py",
    "third_party/lavis_patch/lavis/configs/models/blip2/blip2_vg_dense.yaml",
    "README.md",
    "EVALUATION_ONLY_NOTICE.md",
]

missing = [path for path in REQUIRED if not (ROOT / path).is_file()]
if missing:
    raise SystemExit("Missing required evaluator source:\n" + "\n".join(missing))
print(f"PASS required source set: {len(REQUIRED)} files")

forbidden_dirs = {
    "outputs", "output", "experiments", "experiment", "archive_metadata",
    "logs", "runs", "wandb", "datasets", "data", "images", "checkpoints",
    "weights", "models", "artifacts", "generated_artifacts", "__pycache__",
}
violations = []
for path in ROOT.rglob("*"):
    if ".git" in path.parts:
        continue
    if path.is_dir() and path.name in forbidden_dirs:
        # Source/package directories and configuration templates may use these names.
        rel = path.relative_to(ROOT)
        if "third_party" in path.parts or "src" in path.parts or rel == Path("configs/datasets"):
            continue
        violations.append(str(rel))
if violations:
    raise SystemExit("Generated/data directories present:\n" + "\n".join(violations))
print("PASS generated/data directory boundary")

forbidden_suffixes = {
    ".pth", ".pt", ".ckpt", ".safetensors", ".npy", ".npz",
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".pyc", ".pyo",
    ".zip", ".tgz",
}
files = [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]
bad_files = [str(p.relative_to(ROOT)) for p in files if p.suffix.lower() in forbidden_suffixes]
bad_files += [str(p.relative_to(ROOT)) for p in files if p.name.endswith(".tar.gz")]
if bad_files:
    raise SystemExit("Generated/model files present:\n" + "\n".join(sorted(set(bad_files))))
print("PASS generated/model file boundary")

python_files = sorted(p for p in files if p.suffix == ".py")
for path in python_files:
    py_compile.compile(str(path), doraise=True)
print(f"PASS Python syntax: {len(python_files)} files")

shell_files = sorted(p for p in files if p.suffix in {".sh", ".bash"})
for path in shell_files:
    result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"Shell syntax failed: {path}\n{result.stderr}")
print(f"PASS shell syntax: {len(shell_files)} files")

readme = (ROOT / "README.md").read_text(encoding="utf-8")
for marker in [
    "BOTH_STRONG_B020_G010",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-VL-32B-Instruct",
    "415ed4bd52938eeddee3fa118ad21015ca1c0a8c22d06dc941656b6df6e70300",
]:
    if marker not in readme:
        raise SystemExit(f"README missing locked marker: {marker}")
print("PASS locked README markers")

print("PASS: evaluator repository is source-complete and artifact-free")
