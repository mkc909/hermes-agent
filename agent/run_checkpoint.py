"""Pre-exhaustion run checkpoints and single-execution resume for Hermes.

Preserves the existing 90-iteration limit while ensuring runs approaching
exhaustion persist structured recovery state (branch, revision, completed
steps, next action, and proof time) and fresh sessions can resume the
unfinished step exactly once with a concise, shell-output-free result.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# Invariant: keep the existing 90-iteration limit unchanged (AOPS-41).
MAX_ITERATIONS = 90
DEFAULT_CHECKPOINT_THRESHOLD = 5
CHECKPOINT_SCHEMA_VERSION = "1"
VALID_CHECKPOINT_STATUSES = frozenset({"saved", "claimed", "completed"})
_LOCK_TIMEOUT_SECONDS = 5.0
_LOCK_POLL_SECONDS = 0.02

_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNTERMINATED_FENCE_RE = re.compile(r"```.*$", re.DOTALL)
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SHELL_LINE_RE = re.compile(
    r"^\s*(?:"
    r"\$\s+|"
    r"PS\s+[A-Za-z]:\\[^>]*>\s*|"
    r"[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+:[^$#]*[$#]\s*|"
    r"total\s+\d+\s*$|"
    r"[-dlcbps][rwxstST-]{9}[.@+]?\s+\d+\s+\S+\s+\S+\s+|"
    r"Command exited with code\b|"
    r"STDOUT:|STDERR:|"
    r"Traceback \(most recent call last\):|"
    r"File \"[^\"]+\", line \d+|"
    r"={3,}\s*(?:test session starts|FAILURES|ERRORS|short test summary)\b|"
    r"collecting \.\.\.|"
    r"platform\s+\w+\s+--\s+Python"
    r")",
    re.IGNORECASE,
)


def _utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _normalize_dashes(text: str) -> str:
    """Replace em/en dashes and prose double hyphens with clean punctuation."""
    text = text.replace("\u2014", ", ").replace("\u2013", "-")
    text = re.sub(r"\s--\s", ", ", text)
    return text


def strip_shell_output(text: str, max_chars: int = 400) -> str:
    """Strip fenced shell/log blocks, ANSI escapes, prompts, and raw output."""
    if not text:
        return ""
    cleaned = _FENCED_BLOCK_RE.sub(" ", str(text))
    cleaned = _UNTERMINATED_FENCE_RE.sub(" ", cleaned)
    cleaned = _ANSI_ESCAPE_RE.sub("", cleaned)
    kept_lines: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _SHELL_LINE_RE.search(stripped):
            continue
        kept_lines.append(stripped)
    collapsed = re.sub(r"\s+", " ", " ".join(kept_lines)).strip()
    collapsed = _normalize_dashes(collapsed)
    collapsed = re.sub(r"\s+,", ",", collapsed)
    collapsed = re.sub(r"\s+", " ", collapsed).strip()
    if max_chars > 0 and len(collapsed) > max_chars:
        cutoff = max(1, max_chars - 3)
        trimmed = collapsed[:cutoff].rstrip()
        if " " in trimmed and cutoff > 20:
            trimmed = trimmed.rsplit(" ", 1)[0].rstrip(" ,;:")
        collapsed = f"{trimmed}..."
    return collapsed


def _dedupe_steps(steps: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in steps:
        cleaned = strip_shell_output(str(raw), max_chars=200)
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        ordered.append(cleaned)
    return tuple(ordered)


def make_checkpoint_id(
    session_id: str,
    branch: str,
    revision: str,
    turn_id: str | None = None,
) -> str:
    """Build a stable, filesystem-safe checkpoint identifier."""
    parts = [session_id, branch, revision]
    if turn_id:
        parts.append(str(turn_id))
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]
    safe_session = re.sub(r"[^A-Za-z0-9_.-]+", "-", (session_id or "session").strip()).strip("-")[:32]
    return f"{safe_session or 'session'}-{digest}"


def default_checkpoint_dir() -> Path:
    """Return the default directory for Hermes run checkpoints under HERMES_HOME."""
    return get_hermes_home() / "run_checkpoints"


def default_checkpoint_path(session_id: str) -> Path:
    """Return the default checkpoint file path for a session."""
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", (session_id or "default").strip()).strip("-")[:80]
    return default_checkpoint_dir() / f"{safe or 'default'}.json"


def capture_git_context(workdir: Path | str | None = None) -> tuple[str, str]:
    """Capture current git branch and commit SHA without raising or leaking stderr."""
    cwd = str(Path(workdir)) if workdir is not None else os.getcwd()
    branch = "unknown"
    revision = "unknown"
    try:
        branch_proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if branch_proc.returncode == 0 and branch_proc.stdout.strip():
            branch = branch_proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if rev_proc.returncode == 0 and rev_proc.stdout.strip():
            revision = rev_proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return branch, revision


def should_save_pre_exhaustion_checkpoint(
    iterations_used: int,
    max_iterations: int = MAX_ITERATIONS,
    threshold: int = DEFAULT_CHECKPOINT_THRESHOLD,
) -> bool:
    """Return True before exhaustion once remaining iterations enter the threshold."""
    if max_iterations <= 0 or iterations_used < 0:
        return False
    remaining = max_iterations - iterations_used
    return 0 < remaining <= max(1, threshold)


def is_checkpoint_saving_enabled() -> bool:
    """Return False only when explicitly disabled via HERMES_RUN_CHECKPOINT_ENABLED=0."""
    raw = os.environ.get("HERMES_RUN_CHECKPOINT_ENABLED", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


@dataclass(frozen=True)
class RunCheckpoint:
    """Structured pre-exhaustion state needed for deduplicated resume."""

    checkpoint_id: str
    session_id: str
    branch: str
    revision: str
    completed_steps: tuple[str, ...]
    next_action: str
    proof_time: str
    iterations_used: int
    max_iterations: int = MAX_ITERATIONS
    status: str = "saved"
    claimed_by_session: Optional[str] = None
    claimed_at: Optional[str] = None
    completed_by_session: Optional[str] = None
    completed_at: Optional[str] = None
    result_summary: Optional[str] = None
    schema_version: str = CHECKPOINT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "checkpoint_id": self.checkpoint_id,
            "session_id": self.session_id,
            "branch": self.branch,
            "revision": self.revision,
            "completed_steps": list(self.completed_steps),
            "next_action": self.next_action,
            "proof_time": self.proof_time,
            "iterations_used": self.iterations_used,
            "max_iterations": self.max_iterations,
            "status": self.status,
            "claimed_by_session": self.claimed_by_session,
            "claimed_at": self.claimed_at,
            "completed_by_session": self.completed_by_session,
            "completed_at": self.completed_at,
            "result_summary": self.result_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RunCheckpoint":
        if not isinstance(data, dict):
            raise ValueError("checkpoint payload must be a JSON object")
        for required in ("checkpoint_id", "session_id", "branch", "revision", "next_action", "proof_time"):
            val = data.get(required)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"checkpoint missing required field: {required}")
        raw_steps = data.get("completed_steps", [])
        if not isinstance(raw_steps, list):
            raise ValueError("checkpoint field completed_steps must be a list")
        status = str(data.get("status", "saved"))
        if status not in VALID_CHECKPOINT_STATUSES:
            raise ValueError(f"invalid checkpoint status: {status}")
        iterations_used = int(data.get("iterations_used", 0))
        max_iterations = int(data.get("max_iterations", MAX_ITERATIONS))
        result_summary = data.get("result_summary")
        return cls(
            schema_version=str(data.get("schema_version", CHECKPOINT_SCHEMA_VERSION)),
            checkpoint_id=data["checkpoint_id"].strip(),
            session_id=data["session_id"].strip(),
            branch=data["branch"].strip(),
            revision=data["revision"].strip(),
            completed_steps=_dedupe_steps(raw_steps),
            next_action=strip_shell_output(data["next_action"], max_chars=240),
            proof_time=data["proof_time"].strip(),
            iterations_used=iterations_used,
            max_iterations=max_iterations,
            status=status,
            claimed_by_session=data.get("claimed_by_session"),
            claimed_at=data.get("claimed_at"),
            completed_by_session=data.get("completed_by_session"),
            completed_at=data.get("completed_at"),
            result_summary=strip_shell_output(result_summary, max_chars=400) if result_summary else None,
        )


@dataclass(frozen=True)
class ResumeClaimResult:
    """Outcome of attempting to claim a saved checkpoint for a fresh session."""

    claimed: bool
    reason: str
    checkpoint: RunCheckpoint
    unfinished_step: Optional[str]


def build_checkpoint(
    *,
    session_id: str,
    completed_steps: list[str] | tuple[str, ...],
    next_action: str,
    iterations_used: int,
    max_iterations: int = MAX_ITERATIONS,
    branch: str | None = None,
    revision: str | None = None,
    workdir: Path | str | None = None,
    proof_time: str | None = None,
    turn_id: str | None = None,
) -> RunCheckpoint:
    """Create a validated, sanitized checkpoint snapshot."""
    detected_branch, detected_revision = capture_git_context(workdir)
    final_branch = (branch or detected_branch or "unknown").strip()
    final_revision = (revision or detected_revision or "unknown").strip()
    final_next_action = strip_shell_output(next_action, max_chars=240) or "Review saved session state and finish remaining work"
    final_proof_time = (proof_time or _utc_now_iso()).strip()
    final_session = (session_id or "unknown-session").strip()
    return RunCheckpoint(
        checkpoint_id=make_checkpoint_id(final_session, final_branch, final_revision, turn_id=turn_id),
        session_id=final_session,
        branch=final_branch,
        revision=final_revision,
        completed_steps=_dedupe_steps(list(completed_steps)),
        next_action=final_next_action,
        proof_time=final_proof_time,
        iterations_used=max(0, int(iterations_used)),
        max_iterations=max(1, int(max_iterations)),
        status="saved",
    )


def infer_progress_from_messages(messages: list[dict[str, Any]]) -> tuple[list[str], str]:
    """Derive concise completed step labels and next action from message history."""
    completed: list[str] = []
    next_action = "Inspect saved branch state and complete the remaining verification step"
    pending_by_id: dict[str, str] = {}
    pending_unkeyed: list[str] = []

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg.get("tool_calls", []):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "").strip()
                tc_id = str(tc.get("id") or "").strip()
                if name:
                    if tc_id:
                        pending_by_id[tc_id] = name
                    else:
                        pending_unkeyed.append(name)
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "").strip()
            name = str(msg.get("name") or "").strip()
            if tc_id and tc_id in pending_by_id:
                popped = pending_by_id.pop(tc_id)
                if not name:
                    name = popped
            elif not name and pending_unkeyed:
                name = pending_unkeyed.pop(0)
            label = f"Completed tool step: {name}" if name else "Completed tool step"
            if label not in completed:
                completed.append(label)

    remaining = [*pending_by_id.values(), *pending_unkeyed]
    if remaining:
        next_action = f"Resume pending tool step: {remaining[0]}"
    elif completed:
        next_action = "Verify saved changes and post a concise final summary"

    return completed, next_action


@contextmanager
def _checkpoint_lock(checkpoint_path: Path, timeout: float = _LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Acquire an exclusive lock file alongside the checkpoint JSON."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".lock")
    deadline = time.monotonic() + timeout
    fd: Optional[int] = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out acquiring checkpoint lock: {lock_path}")
            time.sleep(_LOCK_POLL_SECONDS)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_checkpoint(checkpoint_path: Path | str, checkpoint: RunCheckpoint) -> Path:
    """Persist a checkpoint atomically to disk."""
    path = Path(checkpoint_path)
    _atomic_write_json(path, checkpoint.to_dict())
    return path


def save_checkpoint_if_unclaimed(checkpoint_path: Path | str, checkpoint: RunCheckpoint) -> bool:
    """Save a checkpoint under lock unless an existing one is claimed or the same turn completed."""
    path = Path(checkpoint_path)
    with _checkpoint_lock(path):
        if path.exists():
            existing = load_checkpoint(path)
            if existing.status == "claimed":
                return False
            if (
                existing.status == "completed"
                and existing.checkpoint_id == checkpoint.checkpoint_id
            ):
                return False
        _atomic_write_json(path, checkpoint.to_dict())
        return True


def complete_saved_checkpoint(
    checkpoint_path: Path | str,
    session_id: str,
    iterations_used: int | None = None,
    now: str | None = None,
) -> Optional[RunCheckpoint]:
    """Mark an unclaimed saved checkpoint completed after normal completion below the limit."""
    path = Path(checkpoint_path)
    if not path.exists():
        return None
    done_time = (now or _utc_now_iso()).strip()
    with _checkpoint_lock(path):
        if not path.exists():
            return None
        cp = load_checkpoint(path)
        if cp.status != "saved":
            return cp
        final_iters = max(0, int(iterations_used)) if iterations_used is not None else cp.iterations_used
        summary = strip_shell_output(
            f"Session {cp.session_id} completed normally before iteration limit "
            f"({final_iters}/{cp.max_iterations}).",
            max_chars=400,
        )
        updated = RunCheckpoint(
            schema_version=cp.schema_version,
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            branch=cp.branch,
            revision=cp.revision,
            completed_steps=cp.completed_steps,
            next_action=cp.next_action,
            proof_time=done_time,
            iterations_used=final_iters,
            max_iterations=cp.max_iterations,
            status="completed",
            claimed_by_session=cp.claimed_by_session,
            claimed_at=cp.claimed_at,
            completed_by_session=(session_id or cp.session_id).strip(),
            completed_at=done_time,
            result_summary=summary,
        )
        _atomic_write_json(path, updated.to_dict())
        return updated


def load_checkpoint(checkpoint_path: Path | str) -> RunCheckpoint:
    """Load and validate a checkpoint from disk."""
    path = Path(checkpoint_path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return RunCheckpoint.from_dict(data)


def claim_resume_checkpoint(
    checkpoint_path: Path | str,
    session_id: str,
    now: str | None = None,
) -> ResumeClaimResult:
    """Atomically claim a saved checkpoint so the unfinished step runs once."""
    path = Path(checkpoint_path)
    claimer = (session_id or "").strip()
    if not claimer:
        raise ValueError("session_id is required to claim a resume checkpoint")
    claim_time = (now or _utc_now_iso()).strip()

    with _checkpoint_lock(path):
        cp = load_checkpoint(path)
        if cp.status == "completed":
            return ResumeClaimResult(
                claimed=False,
                reason="already_completed",
                checkpoint=cp,
                unfinished_step=None,
            )
        if cp.status == "claimed":
            reason = "already_claimed_by_self" if cp.claimed_by_session == claimer else "already_claimed"
            return ResumeClaimResult(
                claimed=False,
                reason=reason,
                checkpoint=cp,
                unfinished_step=None,
            )
        updated = RunCheckpoint(
            schema_version=cp.schema_version,
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            branch=cp.branch,
            revision=cp.revision,
            completed_steps=cp.completed_steps,
            next_action=cp.next_action,
            proof_time=cp.proof_time,
            iterations_used=cp.iterations_used,
            max_iterations=cp.max_iterations,
            status="claimed",
            claimed_by_session=claimer,
            claimed_at=claim_time,
            completed_by_session=None,
            completed_at=None,
            result_summary=None,
        )
        save_checkpoint(path, updated)
        return ResumeClaimResult(
            claimed=True,
            reason="claimed",
            checkpoint=updated,
            unfinished_step=updated.next_action,
        )


def format_concise_resume_result(
    checkpoint: RunCheckpoint,
    outcome: str,
    max_chars: int = 400,
) -> str:
    """Format a concise completion result without any shell output."""
    short_rev = checkpoint.revision[:12]
    clean_outcome = strip_shell_output(outcome, max_chars=200) or "Completed unfinished step"
    text = (
        f"Resumed {checkpoint.checkpoint_id} on {checkpoint.branch}@{short_rev}. "
        f"Completed {len(checkpoint.completed_steps)} step(s). "
        f"Outcome: {clean_outcome} "
        f"Proof time: {checkpoint.proof_time}."
    )
    return strip_shell_output(text, max_chars=max_chars)


def format_exhaustion_handoff_message(checkpoint: RunCheckpoint) -> str:
    """Format a concise, shell-output-free handoff message on limit exhaustion."""
    short_rev = checkpoint.revision[:12]
    steps_label = ", ".join(checkpoint.completed_steps) if checkpoint.completed_steps else "none recorded"
    text = (
        f"Iteration limit reached ({checkpoint.iterations_used}/{checkpoint.max_iterations}). "
        f"Saved checkpoint {checkpoint.checkpoint_id} on {checkpoint.branch}@{short_rev}. "
        f"Completed steps: {steps_label}. "
        f"Next action: {checkpoint.next_action}. "
        f"Proof time: {checkpoint.proof_time}."
    )
    return strip_shell_output(text, max_chars=400)


def complete_resume_checkpoint(
    checkpoint_path: Path | str,
    session_id: str,
    outcome: str,
    completed_step: str | None = None,
    now: str | None = None,
) -> RunCheckpoint:
    """Mark a claimed checkpoint completed with a concise, shell-output-free result."""
    path = Path(checkpoint_path)
    completer = (session_id or "").strip()
    if not completer:
        raise ValueError("session_id is required to complete a resume checkpoint")
    done_time = (now or _utc_now_iso()).strip()

    with _checkpoint_lock(path):
        cp = load_checkpoint(path)
        if cp.status != "claimed":
            raise ValueError(f"cannot complete checkpoint in status {cp.status}")
        if cp.claimed_by_session != completer:
            raise ValueError(
                f"checkpoint claimed by {cp.claimed_by_session}, not {completer}"
            )
        step_label = completed_step if completed_step is not None else cp.next_action
        merged_steps = _dedupe_steps([*cp.completed_steps, step_label])
        prelim = RunCheckpoint(
            schema_version=cp.schema_version,
            checkpoint_id=cp.checkpoint_id,
            session_id=cp.session_id,
            branch=cp.branch,
            revision=cp.revision,
            completed_steps=merged_steps,
            next_action=cp.next_action,
            proof_time=done_time,
            iterations_used=cp.iterations_used,
            max_iterations=cp.max_iterations,
            status="completed",
            claimed_by_session=cp.claimed_by_session,
            claimed_at=cp.claimed_at,
            completed_by_session=completer,
            completed_at=done_time,
            result_summary=None,
        )
        summary = format_concise_resume_result(prelim, outcome)
        updated = RunCheckpoint(
            **{**prelim.to_dict(), "completed_steps": merged_steps, "result_summary": summary}
        )
        save_checkpoint(path, updated)
        return updated


def run_once_from_checkpoint(
    checkpoint_path: Path | str,
    session_id: str,
    executor: Callable[[RunCheckpoint], str],
    now: str | None = None,
) -> tuple[bool, str, RunCheckpoint]:
    """Claim a saved checkpoint and execute its unfinished step at most once."""
    claim = claim_resume_checkpoint(checkpoint_path, session_id=session_id, now=now)
    if not claim.claimed:
        existing = claim.checkpoint.result_summary or (
            f"Resume skipped ({claim.reason}) for {claim.checkpoint.checkpoint_id}."
        )
        return False, strip_shell_output(existing, max_chars=400), claim.checkpoint
    outcome = executor(claim.checkpoint)
    completed = complete_resume_checkpoint(
        checkpoint_path,
        session_id=session_id,
        outcome=outcome,
        completed_step=claim.unfinished_step,
        now=now,
    )
    return True, completed.result_summary or "", completed


__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "DEFAULT_CHECKPOINT_THRESHOLD",
    "MAX_ITERATIONS",
    "ResumeClaimResult",
    "RunCheckpoint",
    "build_checkpoint",
    "capture_git_context",
    "claim_resume_checkpoint",
    "complete_resume_checkpoint",
    "complete_saved_checkpoint",
    "default_checkpoint_dir",
    "default_checkpoint_path",
    "format_concise_resume_result",
    "format_exhaustion_handoff_message",
    "infer_progress_from_messages",
    "is_checkpoint_saving_enabled",
    "load_checkpoint",
    "make_checkpoint_id",
    "run_once_from_checkpoint",
    "save_checkpoint",
    "save_checkpoint_if_unclaimed",
    "should_save_pre_exhaustion_checkpoint",
    "strip_shell_output",
]
