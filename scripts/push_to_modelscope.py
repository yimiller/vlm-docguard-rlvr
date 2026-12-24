"""Upload a trained checkpoint to ModelScope Hub over intranet & optionally clean local disk.

Prevents `/mnt/workspace` disk exhaustion on ModelScope Free Instances when running multiple
7B Full-Parameter experiments (SFT -> DPO -> GRPO).

Usage:
    export MODELSCOPE_API_TOKEN="your_ms_sdk_token"
    python scripts/push_to_modelscope.py \
        --checkpoint-dir outputs/grpo_full_4d/v0-.../checkpoint-xxx \
        --repo-id fanyib/Qwen2.5-VL-7B-DocGuard-RLVR \
        --private
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path


def push_checkpoint(
    checkpoint_dir: Path,
    repo_id: str,
    token: str,
    private: bool = True,
    delete_local_after_push: bool = False,
) -> None:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")

    from modelscope.hub.api import HubApi  # type: ignore
    from modelscope.hub.constants import ModelVisibility  # type: ignore

    api = HubApi()
    api.login(token)

    visibility = ModelVisibility.PRIVATE if private else ModelVisibility.PUBLIC
    try:
        api.create_model(model_id=repo_id, visibility=visibility)
        print(f"[ModelScope] Created repository: {repo_id}")
    except Exception as exc:
        print(f"[ModelScope] Repository check ({repo_id}): {exc}")

    print(f"[ModelScope] Uploading {checkpoint_dir} -> {repo_id} ...")
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(checkpoint_dir),
        commit_message=f"Upload checkpoint {checkpoint_dir.name}",
    )
    print(f"[ModelScope] Upload succeeded: https://modelscope.cn/models/{repo_id}")

    if delete_local_after_push:
        shutil.rmtree(checkpoint_dir)
        print(f"[Disk Cleanup] Removed local directory {checkpoint_dir} to free /mnt/workspace.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Push trained checkpoint to ModelScope Hub.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. fanyib/Qwen2.5-VL-7B-DocGuard-RLVR")
    parser.add_argument("--token", type=str, default=os.environ.get("MODELSCOPE_API_TOKEN", ""))
    parser.add_argument("--private", action="store_true", help="Create private repo initially")
    parser.add_argument("--delete-local", action="store_true", help="Remove local checkpoint after verified push")
    args = parser.parse_args()

    if not args.token:
        raise SystemExit("Error: Set MODELSCOPE_API_TOKEN env var or pass --token.")

    push_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        repo_id=args.repo_id,
        token=args.token,
        private=args.private,
        delete_local_after_push=args.delete_local,
    )


if __name__ == "__main__":
    main()
