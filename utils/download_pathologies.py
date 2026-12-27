"""
Download all pathology ZIP files from the Saarbrücken Voice Database (Zenodo).

Reads the record metadata from 16874898.json and downloads each file
one by one — healthy.zip goes into 'healthy/', everything else into
'pathological/' — with progress reporting, MD5 checksum verification,
and automatic extraction.
"""

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# ── Configuration ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_METADATA_FILE = os.path.join(SCRIPT_DIR, "16874898.json")
CHUNK_SIZE = 524_288  # 512 KB – optimal for large files (5 MB–1.9 GB)
MD5_BUFFER_SIZE = 1_048_576  # 1 MB – fast checksum reads
MAX_RETRIES = 5
INITIAL_RETRY_DELAY = 3  # seconds, doubles each attempt
CONNECT_TIMEOUT = 15  # seconds
READ_TIMEOUT = 60  # seconds
SKIP_FILES = ["data.zip"]  # ZIP filenames to skip during download


# ── Helpers ────────────────────────────────────────────────────────────────────


def human_size(num_bytes: float) -> str:
    """Return a human-readable file size string."""
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def format_duration(seconds: float) -> str:
    """Return a human-readable duration string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, secs = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes}m {secs}s"


def verify_md5(filepath: str, expected_md5: str) -> bool:
    """Verify the MD5 checksum of a downloaded file."""
    md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(MD5_BUFFER_SIZE):
            md5.update(chunk)
    return md5.hexdigest() == expected_md5


def create_session() -> requests.Session:
    """Create a requests session with automatic retry and connection pooling."""
    session = requests.Session()
    retry_strategy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=1,
        pool_maxsize=5,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# ── Core Functions ─────────────────────────────────────────────────────────────


def download_file(
    session: requests.Session,
    url: str,
    dest_path: str,
    expected_size: int,
    expected_md5: str | None = None,
) -> bool:
    """
    Download a single file with:
      - Resume support (HTTP Range header)
      - Progress + speed reporting
      - Exponential-backoff retries
      - MD5 verification
    Returns True on success, False on failure.
    """
    delay = INITIAL_RETRY_DELAY

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Resume partial download if possible
            headers = {}
            mode = "wb"
            downloaded = 0
            if os.path.exists(dest_path):
                downloaded = os.path.getsize(dest_path)
                if 0 < downloaded < expected_size:
                    headers["Range"] = f"bytes={downloaded}-"
                    mode = "ab"
                    print(f"    Resuming from {human_size(downloaded)}...")
                elif downloaded >= expected_size:
                    downloaded = 0
                    mode = "wb"

            t0 = time.monotonic()
            with session.get(
                url,
                stream=True,
                timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
                headers=headers,
            ) as resp:
                resp.raise_for_status()
                with open(dest_path, mode) as f:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        f.write(chunk)
                        downloaded += len(chunk)
                        elapsed = time.monotonic() - t0
                        speed = downloaded / elapsed if elapsed > 0 else 0
                        pct = (downloaded / expected_size * 100) if expected_size else 0
                        print(
                            f"\r    {human_size(downloaded)} / {human_size(expected_size)}"
                            f"  ({pct:.1f}%)  {human_size(speed)}/s  ",
                            end="",
                            flush=True,
                        )

            elapsed = time.monotonic() - t0
            print(f"\n    Done in {format_duration(elapsed)}")

            # Verify checksum
            if expected_md5:
                print("    Verifying MD5...", end=" ", flush=True)
                if verify_md5(dest_path, expected_md5):
                    print("OK ✓")
                else:
                    print("MISMATCH ✗")
                    os.remove(dest_path)
                    if attempt < MAX_RETRIES:
                        print(f"    Retry {attempt}/{MAX_RETRIES} in {delay}s...")
                        time.sleep(delay)
                        delay *= 2
                        continue
                    return False
            return True

        except (OSError, requests.RequestException) as e:
            print(f"\n    Error: {e}")
            if attempt < MAX_RETRIES:
                print(f"    Retry {attempt}/{MAX_RETRIES} in {delay}s...")
                time.sleep(delay)
                delay *= 2
            else:
                print(f"    Failed after {MAX_RETRIES} attempts.")
                return False

    return False


def unzip_file(zip_path: str, extract_dir: str) -> bool:
    """Extract a ZIP file and remove the archive afterwards."""
    try:
        print("    Extracting...", end=" ", flush=True)
        t0 = time.monotonic()
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        elapsed = time.monotonic() - t0
        print(f"done in {format_duration(elapsed)}")
        os.remove(zip_path)
        print("    Removed ZIP archive.")
        return True
    except (OSError, zipfile.BadZipFile) as e:
        print(f"\n    Extraction failed: {e}")
        return False


# ── Main ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Download all pathology ZIP files from the Saarbrücken Voice Database (Zenodo)."
    )
    parser.add_argument(
        "output_dir",
        help="Target folder where 'healthy/' and 'pathological/' will be created.",
    )
    args = parser.parse_args()

    output_dir = os.path.abspath(args.output_dir)
    download_dir = os.path.join(output_dir, "pathological")
    healthy_dir = os.path.join(output_dir, "healthy")

    # Load metadata
    with open(JSON_METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    entries = metadata.get("files", {}).get("entries", {})
    if not entries:
        print("No file entries found in the metadata JSON.")
        return

    os.makedirs(download_dir, exist_ok=True)
    os.makedirs(healthy_dir, exist_ok=True)

    # Collect and sort file entries
    skipped_from_config = []
    missing_url = []
    files_to_download = []
    for filename, info in entries.items():
        if filename in SKIP_FILES:
            skipped_from_config.append(filename)
            continue
        content_url = info.get("links", {}).get("content")
        if not content_url:
            missing_url.append(filename)
            continue
        checksum_raw = info.get("checksum", "")
        md5_hash = (
            checksum_raw.split(":", 1)[1] if checksum_raw.startswith("md5:") else None
        )
        is_healthy = filename == "healthy.zip"
        dest_dir = healthy_dir if is_healthy else download_dir
        extract_dir = (
            healthy_dir
            if is_healthy
            else os.path.join(download_dir, os.path.splitext(filename)[0])
        )
        files_to_download.append(
            {
                "filename": filename,
                "url": content_url,
                "size": info.get("size", 0),
                "md5": md5_hash,
                "dest_dir": dest_dir,
                "extract_dir": extract_dir,
                "is_healthy": is_healthy,
            }
        )

    files_to_download.sort(key=lambda x: x["filename"])
    skipped_from_config.sort()
    missing_url.sort()

    # Identify files that will be skipped (already extracted)
    already_extracted = []
    to_download = []
    for f in files_to_download:
        extract_dir = f["extract_dir"]
        if f["is_healthy"]:
            is_extracted = os.path.isdir(extract_dir) and any(
                name != f["filename"] for name in os.listdir(extract_dir)
            )
        else:
            is_extracted = os.path.exists(extract_dir)

        if is_extracted:
            already_extracted.append(f["filename"])
        else:
            to_download.append(f)

    all_skipped = skipped_from_config + missing_url + already_extracted
    if all_skipped:
        print(f"Skipping {len(all_skipped)} file(s):")
        for name in skipped_from_config:
            print(f"  - {name}  (skipped in config)")
        for name in missing_url:
            print(f"  - {name}  (missing links.content)")
        for name in already_extracted:
            print(f"  - {name}  (already extracted)")
        print()

    total_size = sum(f["size"] for f in to_download)
    print(f"Will download {len(to_download)} file(s) ({human_size(total_size)} total)")
    print(f"  Healthy     → {healthy_dir}")
    print(f"  Pathological → {download_dir}")
    print("=" * 70)

    session = create_session()
    succeeded, failed = 0, []
    overall_t0 = time.monotonic()

    for i, file_info in enumerate(to_download, 1):
        filename = file_info["filename"]
        dest_dir = file_info["dest_dir"]
        dest_path = os.path.join(dest_dir, filename)
        extract_dir = file_info["extract_dir"]

        print(
            f"\n[{i}/{len(to_download)}] {filename} ({human_size(file_info['size'])}) → {dest_dir}"
        )

        try:
            if download_file(
                session,
                file_info["url"],
                dest_path,
                file_info["size"],
                file_info["md5"],
            ):
                os.makedirs(extract_dir, exist_ok=True)
                if unzip_file(dest_path, extract_dir):
                    succeeded += 1
                else:
                    if os.path.exists(extract_dir) and not os.listdir(extract_dir):
                        os.rmdir(extract_dir)
                    failed.append(filename)
            else:
                failed.append(filename)
        except KeyboardInterrupt:
            print("\n\n  Interrupted by user — cleaning up partial file...")
            if os.path.exists(dest_path):
                os.remove(dest_path)
            if os.path.exists(extract_dir) and not os.listdir(extract_dir):
                os.rmdir(extract_dir)
            failed.append(filename)
            break

    overall_elapsed = time.monotonic() - overall_t0

    # Summary
    print("\n" + "=" * 70)
    print(f"Finished in {format_duration(overall_elapsed)}")
    print(f"  Succeeded : {succeeded}")
    print(f"  Skipped   : {len(all_skipped)}")
    print(f"  Failed    : {len(failed)}")
    if failed:
        print("\nFailed files:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)


if __name__ == "__main__":
    main()
