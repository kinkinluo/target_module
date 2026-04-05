"""Utility helpers for standardized plan-aware logging."""

from __future__ import annotations

import datetime
import sys
from pathlib import Path
from typing import Optional


_LOG_PATH: Optional[Path] = None


def configure_plan_logging(path: Optional[str | Path]) -> None:
    """Configure additional file sink for plan logs."""
    global _LOG_PATH
    if path is None:
        _LOG_PATH = None
        return
    log_path = Path(path).expanduser()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _LOG_PATH = log_path


def plan_log(step_id: str, message: str) -> None:
    """Emit a progress message following the mandated format.

    Args:
        step_id: Identifier matching an item in `coding_plan.md`.
        message: Description of progress or status update.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] PLAN STEP {step_id}: {message}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    if _LOG_PATH is not None:
        with _LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line)
