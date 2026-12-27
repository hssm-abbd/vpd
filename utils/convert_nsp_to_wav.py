#!/usr/bin/env python3
"""
Recursively convert .nsp (IFF) audio files to .wav using ffmpeg,
mirroring the input directory structure in the output directory.

Examples:
  python convert_nsp_to_wav.py /input/dir /output/dir
  python convert_nsp_to_wav.py /input/dir /output/dir --resample 44100 --workers 6
  python convert_nsp_to_wav.py /input/dir /output/dir --dry-run
  python convert_nsp_to_wav.py /input/dir /output/dir --overwrite
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def ensure_ffmpeg():
    from shutil import which

    if which("ffmpeg") is None:
        sys.exit(
            "Error: ffmpeg not found in PATH. Please install ffmpeg and try again."
        )


def iter_nsp_files(root: Path):
    for p in root.rglob("*.nsp"):
        if p.is_file():
            yield p


def convert_one(
    infile: str,
    outfile: str,
    resample: int | None,
    overwrite: bool,
    dry_run: bool,
) -> tuple[str, str]:
    """
    Worker function. Returns (status, path).
    status in {"ok", "skip_exists", "dry_run", "fail"}
    """
    p = Path(infile)
    out = Path(outfile)

    if out.exists() and not overwrite:
        return ("skip_exists", infile)

    if dry_run:
        return ("dry_run", infile)

    # Create parent directories in the output tree if needed
    out.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y" if overwrite else "-n",
        "-i",
        str(p),
        "-c:a",
        "pcm_s16le",
    ]
    if resample:
        cmd += ["-ar", str(resample)]
    cmd.append(str(out))

    try:
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if completed.returncode == 0:
            return ("ok", infile)
        else:
            tail = (completed.stderr or "").strip().splitlines()[-1:] or [""]
            return ("fail", f"{infile} :: {tail[0]}")
    except (OSError, subprocess.SubprocessError) as e:
        return ("fail", f"{infile} :: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Parallel .nsp ➜ .wav converter with mirrored output directory structure."
    )
    parser.add_argument(
        "input_dir", type=Path, help="Root input directory to scan recursively"
    )
    parser.add_argument(
        "output_dir", type=Path, help="Root output directory (mirrors input structure)"
    )
    parser.add_argument(
        "--resample",
        type=int,
        default=None,
        help="Target sample rate (e.g., 44100 or 48000)",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite existing WAV files"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List planned actions without converting"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Number of parallel workers (default: CPU count)",
    )
    args = parser.parse_args()

    ensure_ffmpeg()

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        sys.exit(f"Input path not found: {input_dir}")

    if input_dir == output_dir:
        sys.exit("Error: input and output directories must be different.")

    files = list(iter_nsp_files(input_dir))
    total = len(files)
    if total == 0:
        print("No .nsp files found.")
        return

    # Build (infile, outfile) pairs, mirroring the folder structure
    pairs = []
    for infile in files:
        relative = infile.relative_to(input_dir)  # e.g. subdir/foo.nsp
        outfile = output_dir / relative.with_suffix(".wav")  # e.g. out/subdir/foo.wav
        pairs.append((infile, outfile))

    if args.dry_run:
        print(f"[dry-run] Would create output root: {output_dir}")
        for infile, outfile in pairs:
            print(f"  {infile}  →  {outfile}")
        print(f"\n{total} file(s) would be converted.")
        return

    # Create output root up front (subdirs are created per-file in the worker)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from tqdm import tqdm

        use_bar = True
    except ImportError:
        use_bar = False
        print(f"Converting {total} file(s)... (install tqdm for a progress bar)")

    cpu_count = os.cpu_count() or 1
    workers = args.workers if args.workers and args.workers > 0 else cpu_count

    converted = 0
    skipped = 0
    failed = 0

    if use_bar:
        pbar = tqdm(total=total, unit="file", desc="Converting", ncols=80)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [
            ex.submit(
                convert_one,
                str(infile),
                str(outfile),
                args.resample,
                args.overwrite,
                args.dry_run,
            )
            for infile, outfile in pairs
        ]

        for fut in as_completed(futures):
            status, info = fut.result()
            if status == "ok":
                converted += 1
            elif status in ("skip_exists", "dry_run"):
                skipped += 1
            else:
                failed += 1
                print(f"[fail] {info}", file=sys.stderr)

            if use_bar:
                pbar.update(1)

    if use_bar:
        pbar.close()

    print("\nSummary")
    print("-------")
    print(f"Input    : {input_dir}")
    print(f"Output   : {output_dir}")
    print(f"Total    : {total}")
    print(f"Converted: {converted}")
    print(f"Skipped  : {skipped}")
    print(f"Failed   : {failed}")
    print(f"Workers  : {workers}")


if __name__ == "__main__":
    main()
