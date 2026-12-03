#!/usr/bin/env python3
"""Lightweight standalone helper to download a single domain slice from ibm-research/VAKRA."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "ibm-research/VAKRA"


def fetch_domain(domain: str, data_dir: Path) -> list[Path]:
    """Download database and capability input files for a single domain."""
    api = HfApi()
    all_files = api.list_repo_files(repo_id=REPO_ID, repo_type="dataset")

    db_prefix = f"databases/{domain}/"
    input_suffix = f"/{domain}.json"
    target_files = [
        f for f in all_files
        if f.startswith(db_prefix) or f.endswith(input_suffix)
    ]

    if not target_files:
        raise ValueError(f"No files found for domain '{domain}' in {REPO_ID}")

    data_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    for remote_path in target_files:
        local_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=remote_path,
                repo_type="dataset",
                local_dir=str(data_dir),
            )
        )
        downloaded.append(local_path)
        print(f"  [ok] {remote_path}")

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download a single domain slice from ibm-research/VAKRA."
    )
    parser.add_argument(
        "--domain",
        default="hockey",
        help="Domain name to download (default: hockey)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Target data directory (default: data)",
    )
    args = parser.parse_args()

    print(f"Fetching domain '{args.domain}' from {REPO_ID} into {args.data_dir}/...")
    files = fetch_domain(args.domain, args.data_dir)
    print(f"Downloaded {len(files)} file(s).")


if __name__ == "__main__":
    main()
