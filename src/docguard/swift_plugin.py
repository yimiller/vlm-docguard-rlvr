"""ms-swift External Reward Plugin (`--external_plugins src/docguard/swift_plugin.py`).

Compatible with ms-swift v3.x and v4.x (`swift rlhf --rlhf_type grpo`), as well as
standalone Python unit testing when `ms-swift` is not installed locally.

Usage in ms-swift CLI:
    swift rlhf \
        --rlhf_type grpo \
        --external_plugins src/docguard/swift_plugin.py \
        --reward_funcs docguard_format docguard_field_f1 docguard_bbox_iou docguard_length_reg \
        --reward_weights 0.20 0.40 0.30 0.10 \
        ...
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

# Ensure `src/` is importable even if `pip install -e .` was skipped on a fresh cloud container
_SRC_ROOT = str(Path(__file__).resolve().parents[1])
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

try:
    from swift.rewards import ORM, orms  # ms-swift >= 3.8 / 4.x
except ImportError:
    try:
        from swift.plugin import ORM, orms  # ms-swift 3.0 - 3.7
    except ImportError:
        class ORM:  # type: ignore[no-redef]
            """Standalone fallback base class when running unit tests without ms-swift."""

            def __call__(self, *args: Any, **kwargs: Any) -> List[float]:
                raise NotImplementedError

        orms: Dict[str, Any] = {}

from docguard.rewards import (
    compute_bbox_giou_reward,
    compute_composite_reward,
    compute_field_f1_reward,
    compute_format_reward,
    compute_length_reg_reward,
)


def _align_solutions(completions: Sequence[str], solution: Any) -> List[Any]:
    """Broadcast or align ground-truth `solution` list with batch `completions`."""
    n = len(completions)
    if isinstance(solution, (list, tuple)):
        if len(solution) == n:
            return list(solution)
        if len(solution) == 1:
            return list(solution) * n
    return [solution] * n


class DocGuardFormatORM(ORM):
    """Channel 1: Strict <think>/<answer> XML + valid JSON + schema consistency."""

    def __call__(self, completions: List[str], **kwargs: Any) -> List[float]:
        return [compute_format_reward(c) for c in completions]


class DocGuardFieldF1ORM(ORM):
    """Channel 2: Verifiable compliance decision accuracy + key-value extraction F1."""

    def __call__(self, completions: List[str], solution: Any = None, **kwargs: Any) -> List[float]:
        if solution is None:
            return [0.0 for _ in completions]
        sols = _align_solutions(completions, solution)
        return [compute_field_f1_reward(c, s) for c, s in zip(completions, sols)]


class DocGuardBBoxGIoUORM(ORM):
    """Channel 3: Hybrid IoU + Smooth Generalized IoU (GIoU) spatial grounding reward."""

    def __call__(self, completions: List[str], solution: Any = None, **kwargs: Any) -> List[float]:
        if solution is None:
            return [0.0 for _ in completions]
        sols = _align_solutions(completions, solution)
        return [compute_bbox_giou_reward(c, s) for c, s in zip(completions, sols)]


class DocGuardLengthRegORM(ORM):
    """Channel 4: Reasoning budget window + 8-gram anti-repetition regularizer."""

    def __call__(self, completions: List[str], **kwargs: Any) -> List[float]:
        return [compute_length_reg_reward(c) for c in completions]


class DocGuardCompositeORM(ORM):
    """Single-channel weighted sum (0.20 Format + 0.40 Field-F1 + 0.30 BBox-GIoU + 0.10 Length)."""

    def __call__(self, completions: List[str], solution: Any = None, **kwargs: Any) -> List[float]:
        if solution is None:
            return [0.0 for _ in completions]
        sols = _align_solutions(completions, solution)
        return [compute_composite_reward(c, s)["total"] for c, s in zip(completions, sols)]


orms["docguard_format"] = DocGuardFormatORM
orms["docguard_field_f1"] = DocGuardFieldF1ORM
orms["docguard_bbox_iou"] = DocGuardBBoxGIoUORM
orms["docguard_length_reg"] = DocGuardLengthRegORM
orms["docguard_composite"] = DocGuardCompositeORM
