#!/usr/bin/env python3
"""Download NaP-Control and UniPhys checkpoints from Hugging Face.

Expects the model repo to use path_in_repo layout, e.g.:
  output/HumanoidIm/<task>/Humanoid.pth
  UniPhys/output/root_with_dof/checkpoints/last.ckpt
"""

import argparse
import os
import sys
from typing import List, Optional

REPO_ID = "chiawenchen23/nap-control-checkpoints"
REPO_TYPE = "model"

HUMANOID_TASKS = [
    "agile_goal",
    "agile_goal_terrain",
    "far_goal",
    "far_goal_terrain",
    "multi_goal",
    "sit",
    "traj",
    "velocity",
    "velocity_terrain",
]

REQUIRED_PATHS = [
    "UniPhys/output/root_with_dof/checkpoints/last.ckpt",
    "UniPhys/output/root_with_dof/train_data_stats.npy",
] + [f"output/HumanoidIm/{task}/Humanoid.pth" for task in HUMANOID_TASKS]


def _find_repo_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _missing(paths: List[str], root: str) -> List[str]:
    return [p for p in paths if not os.path.isfile(os.path.join(root, p))]


def download_checkpoints(
    repo_id: str = REPO_ID,
    revision: str = "main",
    repo_root: Optional[str] = None,
) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print(
            "huggingface_hub is required. Install with: pip install huggingface_hub",
            file=sys.stderr,
        )
        sys.exit(1)

    repo_root = repo_root or _find_repo_root()
    print(f"Downloading from https://huggingface.co/{repo_id} ...")

    snapshot_download(
        repo_id=repo_id,
        repo_type=REPO_TYPE,
        revision=revision,
        local_dir=repo_root,
        local_dir_use_symlinks=False,
    )

    missing = _missing(REQUIRED_PATHS, repo_root)
    if missing:
        print("Download finished, but some expected files are still missing:", file=sys.stderr)
        for path in missing:
            print(f"  - {path}", file=sys.stderr)
        sys.exit(1)

    print("All checkpoints are in place:")
    for path in REQUIRED_PATHS:
        print(f"  {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NaP-Control and UniPhys checkpoints from Hugging Face."
    )
    parser.add_argument(
        "--repo-id",
        default=REPO_ID,
        help=f"Hugging Face model repo (default: {REPO_ID})",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Branch, tag, or commit (default: main)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Project root to download into (default: directory containing this script)",
    )
    args = parser.parse_args()
    download_checkpoints(
        repo_id=args.repo_id,
        revision=args.revision,
        repo_root=args.repo_root,
    )


if __name__ == "__main__":
    main()
