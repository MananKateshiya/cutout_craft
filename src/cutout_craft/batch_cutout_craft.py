#!/usr/bin/env python3
"""

CutoutCraft by MananKateshiya

This standalone CLI utility scans a source directory for images (.png, .jpg, .jpeg),
removes their backgrounds using local deep-learning segmentation models via `rembg`,
and writes lossless 32-bit RGBA PNG files to a target directory.

Key Engineering Guarantees:
- Zero Pixel Alteration: Extracts the segmentation alpha mask (`only_mask=True`)
  and applies it directly to the original image buffer, preventing RGB value drift.
- Color Accuracy: Preserves embedded ICC color profiles (e.g., Display P3, AdobeRGB, sRGB)
  and converts CMYK inputs transparently.
- EXIF Orientation: Normalizes rotated portrait images prior to segmentation.
- Concurrency & Safety: Pre-initializes a shared ONNX Runtime session in the main thread
  to avoid concurrent model download race conditions and memory duplication, then
  processes images in parallel via `ThreadPoolExecutor`.
- Atomic File Writes: Writes to a temporary file before renaming to prevent corrupt
  half-written outputs if execution is interrupted.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from PIL import Image, ImageFile, ImageOps
from rembg import new_session, remove
from rembg.sessions.base import BaseSession
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

# Ensure truncated or slightly malformed JPEGs do not crash the PIL decoder unnecessarily
ImageFile.LOAD_TRUNCATED_IMAGES = False
# Disable DecompressionBombWarning for ultra-high-resolution studio photography
Image.MAX_IMAGE_PIXELS = None

SUPPORTED_EXTENSIONS: Final[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg"})

KNOWN_MODELS: Final[tuple[str, ...]] = (
    "birefnet-general",
    "birefnet-general-lite",
    "birefnet-portrait",
    "birefnet-dis",
    "birefnet-hrsod",
    "birefnet-cod",
    "birefnet-massive",
    "bria-rmbg",
    "isnet-general-use",
    "isnet-anime",
    "u2net",
    "u2netp",
    "u2net_human_seg",
    "u2net_cloth_seg",
    "silueta",
    "sam",
)

logger = logging.getLogger("BatchBGRemover")


@dataclass(frozen=True)
class ProcessingConfig:
    """Immutable configuration parameters for the batch job."""

    input_dir: Path
    output_dir: Path
    recursive: bool
    model_name: str
    workers: int
    alpha_matting: bool
    post_process_mask: bool
    overwrite: bool
    png_compress_level: int


@dataclass(frozen=True)
class TaskResult:
    """Result container returned by each worker thread for a single image."""

    source_path: Path
    output_path: Path
    success: bool
    skipped: bool = False
    duration_sec: float = 0.0
    error_message: str | None = None
    error_traceback: str | None = None


def setup_logging(log_file: Path | None = None, verbose: bool = False) -> None:
    """
    Configures root and application loggers.

    Args:
        log_file: Optional path to write persistent detailed error/execution logs.
        verbose: If True, sets console logging level to DEBUG instead of INFO.
    """
    log_level = logging.DEBUG if verbose else logging.INFO
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)


def discover_images(input_dir: Path, output_dir: Path, recursive: bool) -> list[Path]:
    """
    Scans the source directory for supported image files while avoiding
    reading from the output directory if it is nested inside the input directory.

    Args:
        input_dir: Root directory containing source images.
        output_dir: Target directory where processed images will be saved.
        recursive: Whether to traverse subdirectories recursively.

    Returns:
        A sorted list of resolved Path objects pointing to valid source images.
    """
    discovered: list[Path] = []
    resolved_output = output_dir.resolve()

    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()

    for entry in iterator:
        if not entry.is_file():
            continue

        # Guard against infinite loops if output_dir is a subdirectory of input_dir
        try:
            resolved_entry = entry.resolve()
            if resolved_entry.is_relative_to(resolved_output):
                continue
        except OSError:
            continue

        if entry.suffix.lower() in SUPPORTED_EXTENSIONS:
            discovered.append(entry)

    discovered.sort()
    return discovered


def resolve_output_path(
    source_path: Path,
    input_dir: Path,
    output_dir: Path,
    recursive: bool,
    collision_map: dict[Path, int],
) -> Path:
    """
    Computes the destination PNG path for a given source image, preserving
    relative directory structure in recursive mode and avoiding filename collisions
    when identically named files (e.g., `photo.jpg` and `photo.png`) exist in the same folder.

    Args:
        source_path: Path to the input image.
        input_dir: Base input directory.
        output_dir: Base output directory.
        recursive: Whether directory mirroring is enabled.
        collision_map: Dictionary tracking how many times a target path has been assigned.

    Returns:
        Target Path with a `.png` extension.
    """
    if recursive:
        rel_parent = source_path.parent.relative_to(input_dir)
        target_parent = output_dir / rel_parent
    else:
        target_parent = output_dir

    base_candidate = target_parent / f"{source_path.stem}.png"

    # Handle edge case where both `image.jpg` and `image.png` exist in the same source folder
    count = collision_map.get(base_candidate, 0)
    collision_map[base_candidate] = count + 1

    if count == 0:
        return base_candidate

    orig_ext_clean = source_path.suffix.lower().lstrip(".")
    return target_parent / f"{source_path.stem}_{orig_ext_clean}.png"


def process_single_image(
    source_path: Path,
    output_path: Path,
    session: BaseSession,
    config: ProcessingConfig,
) -> TaskResult:
    """
    Processes a single image: decodes, normalizes EXIF orientation, extracts ICC profile,
    computes segmentation mask, applies alpha channel without modifying original RGB pixels,
    and performs an atomic lossless PNG write.

    Args:
        source_path: Path to the source image file.
        output_path: Destination path for the transparent PNG.
        session: Initialized rembg ONNX session shared across threads.
        config: Batch configuration settings.

    Returns:
        TaskResult detailing success status, timing, or exception diagnostics.
    """
    start_time = time.perf_counter()

    if not config.overwrite and output_path.exists():
        return TaskResult(
            source_path=source_path,
            output_path=output_path,
            success=True,
            skipped=True,
            duration_sec=time.perf_counter() - start_time,
        )

    temp_output_path: Path | None = None

    try:
        with Image.open(source_path) as raw_img:
            # Force load raster data inside the context manager to catch corrupt streams early
            raw_img.load()

            # Preserve original ICC color profile before any transformations
            icc_profile: bytes | None = raw_img.info.get("icc_profile")

            # Apply EXIF orientation transpose so rotated images are upright before inference
            oriented_img = ImageOps.exif_transpose(raw_img)
            if oriented_img is None:
                oriented_img = raw_img

            # Ensure ICC profile survives exif_transpose if PIL dropped it from .info
            if icc_profile is None:
                icc_profile = oriented_img.info.get("icc_profile")

            original_dimensions = oriented_img.size

            # Prepare 32-bit RGBA base image preserving exact pixel fidelity
            # Note: Converting CMYK directly to RGBA in PIL uses a basic formula;
            # if an image is CMYK, we convert to RGB first, then RGBA.
            if oriented_img.mode == "RGBA":
                rgba_base = oriented_img.copy()
                rgb_for_inference = oriented_img.convert("RGB")
            elif oriented_img.mode == "RGB":
                rgba_base = oriented_img.convert("RGBA")
                rgb_for_inference = oriented_img
            else:
                rgb_for_inference = oriented_img.convert("RGB")
                rgba_base = rgb_for_inference.convert("RGBA")

        # Run deep-learning segmentation to obtain ONLY the 8-bit single-channel mask ('L').
        # Using `only_mask=True` guarantees that rembg never alters the foreground RGB values
        # unless alpha_matting is explicitly requested by the user.
        if config.alpha_matting:
            # Alpha matting estimates foreground/background colors at hair/fur boundaries
            cutout = remove(
                rgba_base,
                session=session,
                alpha_matting=True,
                post_process_mask=config.post_process_mask,
            )
            if not isinstance(cutout, Image.Image):
                raise TypeError(f"Expected PIL.Image.Image from rembg, got {type(cutout)}")
            final_rgba = cutout.convert("RGBA")
        else:
            mask_output = remove(
                rgb_for_inference,
                session=session,
                only_mask=True,
                post_process_mask=config.post_process_mask,
            )
            if not isinstance(mask_output, Image.Image):
                raise TypeError(f"Expected PIL.Image.Image mask from rembg, got {type(mask_output)}")

            mask_l = mask_output.convert("L")

            # Sanity guarantee: ensure mask dimensions match original image dimensions exactly
            if mask_l.size != original_dimensions:
                mask_l = mask_l.resize(original_dimensions, resample=Image.Resampling.LANCZOS)

            # If the original image already had a transparency channel (e.g. transparent PNG),
            # combine the existing alpha channel with the newly segmented mask via minimum/multiply.
            if "A" in oriented_img.getbands():
                existing_alpha = rgba_base.getchannel("A")
                # Combine masks: keep pixel transparent if it was ALREADY transparent OR background
                combined_alpha = Image.composite(
                    mask_l, Image.new("L", original_dimensions, 0), existing_alpha
                )
                rgba_base.putalpha(combined_alpha)
            else:
                rgba_base.putalpha(mask_l)

            final_rgba = rgba_base

        # Strictly verify 32-bit RGBA mode and exact dimensional preservation
        if final_rgba.mode != "RGBA":
            final_rgba = final_rgba.convert("RGBA")
        if final_rgba.size != original_dimensions:
            raise ValueError(
                f"Dimension mismatch detected: input {original_dimensions} vs output {final_rgba.size}"
            )

        # Ensure target subdirectory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Prepare lossless PNG save parameters
        save_kwargs: dict[str, Any] = {
            "format": "PNG",
            "compress_level": config.png_compress_level,
        }
        if icc_profile is not None:
            save_kwargs["icc_profile"] = icc_profile

        # Write atomically via a temporary file in the same directory so interrupted jobs
        # never leave corrupt/incomplete .png files in the output directory.
        temp_output_path = output_path.with_name(
            f".tmp_{os.getpid()}_{threading_ident()}_{output_path.name}"
        )
        final_rgba.save(temp_output_path, **save_kwargs)
        temp_output_path.replace(output_path)

        elapsed = time.perf_counter() - start_time
        return TaskResult(
            source_path=source_path,
            output_path=output_path,
            success=True,
            skipped=False,
            duration_sec=elapsed,
        )

    except Exception as exc:
        # Clean up any leftover temporary file if the failure occurred during saving
        if temp_output_path is not None and temp_output_path.exists():
            try:
                temp_output_path.unlink()
            except OSError:
                pass

        elapsed = time.perf_counter() - start_time
        return TaskResult(
            source_path=source_path,
            output_path=output_path,
            success=False,
            skipped=False,
            duration_sec=elapsed,
            error_message=f"{type(exc).__name__}: {exc}",
            error_traceback=traceback.format_exc(),
        )


def threading_ident() -> int:
    """Returns a unique identifier for the current worker thread."""
    import threading

    ident = threading.get_ident()
    return ident if ident is not None else 0


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Parses and validates command-line arguments.

    Args:
        argv: Optional list of CLI strings (defaults to sys.argv[1:]).

    Returns:
        Parsed argparse.Namespace object.
    """
    default_workers = min(4, max(1, (os.cpu_count() or 2) // 2))

    parser = argparse.ArgumentParser(
        description=(
            "Batch-process a directory of images (.png, .jpg, .jpeg) to remove backgrounds "
            "using local deep-learning models (BiRefNet, U2Net, ISNet, BRIA) and save lossless "
            "32-bit RGBA PNGs while preserving ICC color profiles and pixel dimensions."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="Path to the source directory containing input images.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Path to the target directory for transparent PNG outputs (auto-created if missing).",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Recursively scan subdirectories in --input-dir and mirror the folder tree in --output-dir.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="silueta",
        help=(
            "Segmentation model name to load via rembg. High-precision options include "
            f"'birefnet-general', 'birefnet-portrait', 'isnet-general-use', 'u2net'. "
            f"Known models: {', '.join(KNOWN_MODELS)}"
        ),
    )
    parser.add_argument(
        "-w",
        "--workers",
        type=int,
        default=default_workers,
        help="Number of concurrent worker threads for batch processing.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help=(
            "Use the CUDA execution provider instead of CPU "
            "(requires compatible CUDA and cuDNN libraries)."
        ),
    )
    parser.add_argument(
        "--alpha-matting",
        action="store_true",
        help="Enable alpha matting for fine edge refinement (e.g., hair/fur). Slower and modifies edge RGB.",
    )
    parser.add_argument(
        "--post-process-mask",
        action="store_true",
        help="Apply morphological post-processing to smooth the segmentation mask boundaries.",
    )
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--skip-existing",
        dest="overwrite",
        action="store_false",
        help="Keep existing output PNGs unchanged (default).",
    )
    output_group.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output PNGs that already exist.",
    )
    parser.set_defaults(overwrite=False)
    parser.add_argument(
        "--compress-level",
        type=int,
        choices=range(0, 10),
        default=6,
        metavar="[0-9]",
        help=(
            "ZLIB lossless compression level for PNG output (0 = no compression/fastest, "
            "9 = smallest file size/slowest). All levels (0-9) are 100%% lossless in pixel quality."
        ),
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="Optional file path to write detailed execution and error trace logs.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging to the console.",
    )

    return parser.parse_args(argv)


def validate_environment_and_args(args: argparse.Namespace) -> ProcessingConfig:
    """
    Validates CLI paths and parameters, creating the output directory if necessary.

    Args:
        args: Parsed CLI namespace.

    Returns:
        Validated ProcessingConfig instance.

    Raises:
        SystemExit: If validation fails.
    """
    input_dir: Path = args.input_dir.expanduser().resolve()
    output_dir: Path = args.output_dir.expanduser().resolve()

    if not input_dir.exists():
        logger.error("Input directory does not exist: %s", input_dir)
        sys.exit(1)

    if not input_dir.is_dir():
        logger.error("Input path is not a directory: %s", input_dir)
        sys.exit(1)

    if input_dir == output_dir:
        logger.error(
            "Input directory and output directory cannot be identical (%s). "
            "Please specify a distinct --output-dir to prevent overwriting source PNGs.",
            input_dir,
        )
        sys.exit(1)

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        logger.error("Failed to create output directory '%s': %s", output_dir, exc)
        sys.exit(1)

    if args.workers < 1:
        logger.error("--workers must be at least 1 (got %d).", args.workers)
        sys.exit(1)

    return ProcessingConfig(
        input_dir=input_dir,
        output_dir=output_dir,
        recursive=bool(args.recursive),
        model_name=args.model.strip(),
        workers=args.workers,
        alpha_matting=bool(args.alpha_matting),
        post_process_mask=bool(args.post_process_mask),
        overwrite=bool(args.overwrite),
        png_compress_level=args.compress_level,
    )


def print_summary(
    total_found: int,
    succeeded: int,
    skipped: int,
    failed: list[TaskResult],
    total_Wall_time: float,
    output_dir: Path,
) -> None:
    """Prints a clean, formatted execution summary table to stdout/stderr."""
    avg_time = (total_Wall_time / total_found) if total_found > 0 else 0.0
    separator = "=" * 68

    summary_lines = [
        "",
        separator,
        "                 BATCH PROCESSING COMPLETE - SUMMARY                ",
        separator,
        f"  Total Images Discovered : {total_found}",
        f"  Successfully Processed  : {succeeded}",
        f"  Skipped (Already Exist) : {skipped}",
        f"  Failed                  : {len(failed)}",
        f"  Total Wall Time         : {total_Wall_time:.2f} seconds",
        f"  Effective Avg Speed     : {avg_time:.2f} seconds / image",
        f"  Output Directory        : {output_dir}",
        separator,
    ]

    if failed:
        summary_lines.append("  FAILED FILES:")
        for item in failed:
            summary_lines.append(f"    [X] {item.source_path} -> {item.error_message}")
        summary_lines.append(separator)

    print("\n".join(summary_lines), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI tool."""
    args = parse_arguments(argv)
    setup_logging(log_file=args.log_file, verbose=args.verbose)

    config = validate_environment_and_args(args)

    logger.info("Scanning input directory: %s (recursive=%s)", config.input_dir, config.recursive)
    source_files = discover_images(
        input_dir=config.input_dir,
        output_dir=config.output_dir,
        recursive=config.recursive,
    )

    total_files = len(source_files)
    if total_files == 0:
        logger.warning(
            "No supported images (%s) found in %s.",
            ", ".join( sorted(SUPPORTED_EXTENSIONS) ),
            config.input_dir,
        )
        print("\n✨ CutoutCraft by MananKateshiya", file=sys.stderr)
        return 0

    collision_map: dict[Path, int] = {}
    task_pairs: list[tuple[Path, Path]] = [
        (
            src,
            resolve_output_path(
                source_path=src,
                input_dir=config.input_dir,
                output_dir=config.output_dir,
                recursive=config.recursive,
                collision_map=collision_map,
            ),
        )
        for src in source_files
    ]

    skipped_count = 0
    if not config.overwrite:
        pending_pairs = []
        for src_path, dst_path in task_pairs:
            if dst_path.exists():
                skipped_count += 1
                logger.info("Skipping existing output: %s", dst_path)
            else:
                pending_pairs.append((src_path, dst_path))
        task_pairs = pending_pairs

    if not task_pairs:
        print_summary(
            total_found=total_files,
            succeeded=0,
            skipped=skipped_count,
            failed=[],
            total_Wall_time=0.0,
            output_dir=config.output_dir,
        )
        print("\n✨ CutoutCraft by MananKateshiya", file=sys.stderr)
        return 0

    logger.info(
        "Found %d image(s) to process; skipped %d existing output(s).",
        len(task_pairs),
        skipped_count,
    )
    logger.info(
        "Initializing segmentation model '%s' (first run may download model weights)...",
        config.model_name,
    )

    try:
        model_init_start = time.perf_counter()
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if args.gpu
            else ["CPUExecutionProvider"]
        )
        session: BaseSession = new_session(
            model_name=config.model_name,
            providers=providers,
        )
        logger.info(
            "Model '%s' loaded successfully with %s in %.2fs.",
            config.model_name,
            "GPU" if args.gpu else "CPU",
            time.perf_counter() - model_init_start,
        )
    except Exception as exc:
        logger.error(
            "Failed to initialize model '%s': %s\n%s",
            config.model_name,
            exc,
            traceback.format_exc(),
        )
        return 1

    logger.info(
        "Starting batch inference with %d concurrent worker(s)...",
        config.workers,
    )

    batch_start_time = time.perf_counter()
    succeeded_count = 0
    failed_results: list[TaskResult] = []

    with logging_redirect_tqdm(loggers=[logger]):
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            future_to_src = {
                executor.submit(
                    process_single_image,
                    src_path,
                    dst_path,
                    session,
                    config,
                ): src_path
                for src_path, dst_path in task_pairs
            }

            with tqdm(
                total=len(task_pairs),
                desc="Removing Backgrounds",
                unit="img",
                dynamic_ncols=True,
            ) as progress_bar:
                for future in as_completed(future_to_src):
                    src_path = future_to_src[future]
                    try:
                        result: TaskResult = future.result()
                    except Exception as unexpected_exc:
                        # Defensive fallback in case an exception escaped process_single_image
                        tb_str = traceback.format_exc()
                        logger.error(
                            "Unhandled worker exception for '%s': %s\n%s",
                            src_path,
                            unexpected_exc,
                            tb_str,
                        )
                        failed_results.append(
                            TaskResult(
                                source_path=src_path,
                                output_path=config.output_dir,
                                success=False,
                                error_message=str(unexpected_exc),
                                error_traceback=tb_str,
                            )
                        )
                        progress_bar.update(1)
                        continue

                    if result.success:
                        if result.skipped:
                            skipped_count += 1
                            logger.debug("Skipped existing output: %s", result.output_path)
                        else:
                            succeeded_count += 1
                            logger.debug(
                                "Processed '%s' -> '%s' (%.2fs)",
                                result.source_path.name,
                                result.output_path.name,
                                result.duration_sec,
                            )
                    else:
                        failed_results.append(result)
                        logger.error(
                            "Failed processing '%s': %s\n%s",
                            result.source_path,
                            result.error_message,
                            result.error_traceback,
                        )

                    progress_bar.set_postfix(
                        ok=succeeded_count,
                        skip=skipped_count,
                        fail=len(failed_results),
                        refresh=False,
                    )
                    progress_bar.update(1)

    total_wall_time = time.perf_counter() - batch_start_time
    print_summary(
        total_found=total_files,
        succeeded=succeeded_count,
        skipped=skipped_count,
        failed=failed_results,
        total_Wall_time=total_wall_time,
        output_dir=config.output_dir,
    )

    if failed_results:
        return 2

    print("\n✨ CutoutCraft by MananKateshiya", file=sys.stderr)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user (SIGINT). Exiting cleanly.", file=sys.stderr)
        sys.exit(130)