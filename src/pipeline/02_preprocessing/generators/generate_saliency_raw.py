#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from rtpt.rtpt import RTPT

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {'1', 'true', 'yes', 'on'}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Generate raw PFAN saliency maps for HiFi-Score.'
    )
    p.add_argument('--input', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--img_size', type=int, default=256)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--save_png', action='store_true')
    p.add_argument('--total_parts', type=int, default=1)
    p.add_argument('--cur_part', type=int, default=0)
    p.add_argument(
        '--save_mode',
        default='unpadded',
        choices=['unpadded', 'padded'],
    )
    return p.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_name(value: str) -> str:
    cleaned = re.sub(r'[^A-Za-z0-9_.-]+', '_', value.strip()).strip('._')
    return cleaned or 'manual'


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, indent=2, ensure_ascii=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent
    )
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'wb') as handle:
            np.save(handle, array.astype(np.float32), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def atomic_save_png(path: Path, array: np.ndarray, cv2: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f'.{path.stem}.', suffix='.png', dir=path.parent
    )
    os.close(fd)
    temp = Path(temp_name)
    try:
        vis = np.clip(array * 255.0, 0, 255).astype(np.uint8)
        if not cv2.imwrite(str(temp), vis):
            raise RuntimeError(f'cv2.imwrite failed for {temp}')
        os.replace(temp, path)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMG_EXTS:
            raise ValueError(f'Unsupported image extension: {input_path}')
        return [input_path]
    if input_path.is_dir():
        images = sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        if images:
            return images
        raise ValueError(f'No images found under: {input_path}')
    raise FileNotFoundError(f'Input path not found: {input_path}')


def apply_legacy_partition(
    images: list[Path], total_parts: int, cur_part: int
) -> list[Path]:
    if total_parts < 1:
        raise ValueError('--total_parts must be >= 1')
    if cur_part < 0 or cur_part >= total_parts:
        raise ValueError('--cur_part must be in [0, total_parts)')
    if total_parts == 1:
        return images
    n = len(images)
    part_size = n // total_parts
    begin = part_size * cur_part
    end = n if cur_part == total_parts - 1 else part_size * (cur_part + 1)
    print(
        f'Applying part split: cur_part={cur_part}, '
        f'total_parts={total_parts}, bgn={begin}, end={end}',
        flush=True,
    )
    return images[begin:end]


def validate_saliency(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        array = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise RuntimeError(f'Could not load saliency artifact {path}: {exc}') from exc
    if not isinstance(array, np.ndarray):
        raise TypeError('Saliency artifact must be a NumPy array')
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(f'Saliency map must be non-empty 2-D; got {array.shape}')
    if array.dtype != np.float32:
        raise TypeError(f'Saliency map must be float32; got {array.dtype}')
    if not np.isfinite(array).all():
        raise ValueError('Saliency map contains NaN or infinity')
    minimum = float(array.min())
    maximum = float(array.max())
    if minimum < -1e-6 or maximum > 1.0 + 1e-6:
        raise ValueError(f'Saliency values outside [0,1]: min={minimum}, max={maximum}')
    return {
        'shape': list(array.shape),
        'dtype': str(array.dtype),
        'minimum': minimum,
        'maximum': maximum,
    }


def pad_resize_image(
    image: np.ndarray, target_size: int, cv2: Any
) -> tuple[np.ndarray, tuple[int, int, int, int], tuple[int, int]]:
    height, width, _ = image.shape
    size = max(height, width)
    pad_h = size - height
    pad_w = size - width
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    padded = cv2.copyMakeBorder(
        image,
        top=top,
        bottom=bottom,
        left=left,
        right=right,
        borderType=cv2.BORDER_CONSTANT,
        value=[0, 0, 0],
    )
    resized = cv2.resize(
        padded, (target_size, target_size), interpolation=cv2.INTER_AREA
    )
    return resized, (top, bottom, left, right), (height, width)


def image_to_tensor(image_rgb: np.ndarray, torch: Any, normalize: Any) -> Any:
    tensor = torch.from_numpy(
        np.transpose(image_rgb.astype(np.float32) / 255.0, (2, 0, 1))
    ).float()
    return normalize(tensor).unsqueeze(0)


def unpad_prediction(
    prediction: np.ndarray,
    pads: tuple[int, int, int, int],
    original_hw: tuple[int, int],
    cv2: Any,
) -> np.ndarray:
    top, bottom, left, right = pads
    original_h, original_w = original_hw
    square_size = max(original_h, original_w)
    full = cv2.resize(
        prediction, (square_size, square_size), interpolation=cv2.INTER_LINEAR
    )
    y1 = square_size - bottom if bottom else square_size
    x1 = square_size - right if right else square_size
    cropped = full[top:y1, left:x1]
    if cropped.shape[:2] != (original_h, original_w):
        cropped = cv2.resize(
            cropped, (original_w, original_h), interpolation=cv2.INTER_LINEAR
        )
    return cropped.astype(np.float32)


def load_pfan(
    model_path: Path, requested_device: str
) -> tuple[Any, Any, Any, Any, str]:
    import cv2
    import torch
    import torchvision.transforms as transforms
    from src.model import SODModel

    if not model_path.is_file():
        raise FileNotFoundError(f'PFAN checkpoint not found: {model_path}')
    device_name = (
        'cuda'
        if requested_device == 'cuda' and torch.cuda.is_available()
        else 'cpu'
    )
    device = torch.device(device_name)
    model = SODModel()
    try:
        checkpoint = torch.load(
            str(model_path), map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(str(model_path), map_location=device)
    state = (
        checkpoint['model']
        if isinstance(checkpoint, dict) and 'model' in checkpoint
        else checkpoint
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    )
    return model, torch, cv2, normalize, device_name


def predict_map(
    model: Any,
    torch: Any,
    cv2: Any,
    normalize: Any,
    device_name: str,
    image_path: Path,
    image_size: int,
    save_mode: str,
) -> np.ndarray:
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Could not read image: {image_path}')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    padded, pads, original_hw = pad_resize_image(rgb, image_size, cv2)
    tensor = image_to_tensor(padded, torch, normalize).to(
        torch.device(device_name)
    )
    with torch.no_grad():
        pred_masks, _ = model(tensor)
    pred = pred_masks.squeeze().detach().cpu().numpy().astype(np.float32)
    pred = np.nan_to_num(pred, nan=0.0, posinf=1.0, neginf=0.0)
    pred = np.clip(pred, 0.0, 1.0).astype(np.float32)
    if save_mode == 'padded':
        return pred
    return unpad_prediction(pred, pads, original_hw, cv2)


def summary_path(output_dir: Path, run_id: str, part: int, total: int) -> Path:
    explicit = os.environ.get(
        'SALIENCY_GENERATOR_SUMMARY_JSON',
        os.environ.get('GENERATOR_SUMMARY_JSON', ''),
    ).strip()
    if explicit:
        return Path(explicit).expanduser()
    filename = (
        f'saliency_{safe_name(run_id)}_part{part:04d}_of_{total:04d}.json'
    )
    log_dir = os.environ.get('LOG_DIR', '').strip()
    if log_dir:
        return Path(log_dir).expanduser() / 'generator_summaries' / filename
    return output_dir / '_generator_summaries' / filename


def main() -> None:
    args = parse_args()
    input_path = Path(args.input).expanduser()
    output_dir = Path(args.output_dir).expanduser()
    model_path = Path(args.model_path).expanduser()
    dataset = os.environ.get('DATASET', 'unknown_dataset').strip()
    run_id = os.environ.get(
        'PREPROCESS_RUN_ID', os.environ.get('RUN_ID', 'manual')
    ).strip()
    rtpt_initials = os.environ.get('RTPT_INITIALS', 'AH').strip()
    dry_run = env_flag('PREPROCESS_GENERATOR_DRY_RUN', False)
    fail_fast = env_flag('PREPROCESS_FAIL_FAST', True)
    started_at = utc_now()
    start_clock = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_summary = summary_path(
        output_dir, run_id, args.cur_part, args.total_parts
    )
    summary: dict[str, Any] = {
        'schema_version': 1,
        'status': 'running',
        'stage': 'saliency',
        'dataset': dataset,
        'run_id': run_id,
        'shard_index': args.cur_part,
        'shard_count': args.total_parts,
        'dry_run': dry_run,
        'fail_fast': fail_fast,
        'input': str(input_path.resolve(strict=False)),
        'output_dir': str(output_dir.resolve(strict=False)),
        'model_path': str(model_path.resolve(strict=False)),
        'requested_device': args.device,
        'img_size': args.img_size,
        'save_mode': args.save_mode,
        'save_png': args.save_png,
        'summary_path': str(out_summary.resolve(strict=False)),
        'started_at_utc': started_at,
        'selected_images': 0,
        'generated_outputs': 0,
        'generated_pngs': 0,
        'valid_existing_outputs': 0,
        'invalid_existing_outputs': 0,
        'missing_outputs': 0,
        'would_generate_outputs': 0,
        'failed_images': 0,
        'images': [],
    }
    model = torch = cv2 = normalize = None
    actual_device = 'not_initialized'
    failures: list[dict[str, str]] = []
    try:
        images = apply_legacy_partition(
            collect_images(input_path), args.total_parts, args.cur_part
        )
        if not images:
            raise RuntimeError('This shard contains no images')
        summary['selected_images'] = len(images)
        print(
            f'Found {len(images)} image(s). Requested device={args.device}. '
            f'Saving to {output_dir}',
            flush=True,
        )
        rtpt = RTPT(
            name_initials=rtpt_initials,
            experiment_name=f'SALIENCY_{safe_name(dataset)}',
            max_iterations=max(1, len(images)),
        )
        rtpt.start()
        for index, image_path in enumerate(images, 1):
            item_start = time.perf_counter()
            output_path = output_dir / f'{image_path.stem}.npy'
            png_path = output_dir / f'{image_path.stem}.png'
            item: dict[str, Any] = {
                'index': index,
                'image_name': image_path.name,
                'image_path': str(image_path.resolve()),
                'output_path': str(output_path.resolve(strict=False)),
                'status': 'running',
            }
            try:
                valid = False
                validation = None
                if output_path.exists():
                    try:
                        validation = validate_saliency(output_path)
                        valid = True
                    except Exception as exc:
                        summary['invalid_existing_outputs'] += 1
                        item['existing_validation_error'] = (
                            f'{type(exc).__name__}: {exc}'
                        )
                else:
                    summary['missing_outputs'] += 1
                if valid:
                    summary['valid_existing_outputs'] += 1
                    item['status'] = 'skipped_valid_existing'
                    item['artifact'] = validation
                    print(
                        f'[{index}/{len(images)}] SKIP valid existing {output_path}',
                        flush=True,
                    )
                elif dry_run:
                    summary['would_generate_outputs'] += 1
                    item['status'] = 'dry_run_would_generate'
                    print(
                        f'[{index}/{len(images)}] DRY RUN would generate '
                        f'{image_path.name}',
                        flush=True,
                    )
                else:
                    if model is None:
                        (
                            model,
                            torch,
                            cv2,
                            normalize,
                            actual_device,
                        ) = load_pfan(model_path, args.device)
                        summary['device'] = actual_device
                        print(f'Using device={actual_device}', flush=True)
                    array = predict_map(
                        model,
                        torch,
                        cv2,
                        normalize,
                        actual_device,
                        image_path,
                        args.img_size,
                        args.save_mode,
                    )
                    atomic_save_npy(output_path, array)
                    validation = validate_saliency(output_path)
                    if args.save_png:
                        atomic_save_png(png_path, array, cv2)
                        summary['generated_pngs'] += 1
                    summary['generated_outputs'] += 1
                    item['status'] = 'generated'
                    item['artifact'] = validation
                    print(
                        f'[{index}/{len(images)}] saved {output_path} '
                        f'shape={array.shape} min={array.min():.6f} '
                        f'max={array.max():.6f}',
                        flush=True,
                    )
            except Exception as exc:
                summary['failed_images'] += 1
                item['status'] = 'failed'
                item['error_type'] = type(exc).__name__
                item['error'] = str(exc)
                failures.append(
                    {
                        'image_name': image_path.name,
                        'error_type': type(exc).__name__,
                        'error': str(exc),
                    }
                )
                print(
                    f'[ERROR] {image_path.name}: {type(exc).__name__}: {exc}',
                    flush=True,
                )
                if fail_fast:
                    raise
            finally:
                item['wall_clock_seconds'] = round(
                    time.perf_counter() - item_start, 6
                )
                summary['images'].append(item)
                rtpt.step(subtitle=f'{index}/{len(images)} {image_path.name}')
        if failures:
            raise RuntimeError(
                f'Saliency generation failed for {len(failures)} image(s)'
            )
        summary['status'] = 'dry_run_passed' if dry_run else 'passed'
    except Exception as exc:
        summary['status'] = 'failed'
        summary['error_type'] = type(exc).__name__
        summary['error'] = str(exc)
        raise
    finally:
        summary.setdefault('device', actual_device)
        summary['finished_at_utc'] = utc_now()
        summary['wall_clock_seconds'] = round(
            time.perf_counter() - start_clock, 6
        )
        atomic_write_json(out_summary, summary)
        print(f'\nSaliency generator status: {summary["status"]}', flush=True)
        print(f'Generator summary: {out_summary}', flush=True)


if __name__ == '__main__':
    main()
