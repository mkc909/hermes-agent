# Iteration-Limit Checkpoint and Deduplicated Resume

Resume from a fresh session with `hermes chat --resume-checkpoint SESSION_ID`.

## Scope

This documents the recovery contract for Hermes runs hitting the existing 90-iteration limit (`AOPS-41`).

- `max_iterations` remains **90**. Do not raise or bypass it.
- Before exhaustion (default threshold: 5 iterations remaining, i.e., 85 of 90), Hermes persists a structured JSON checkpoint under `HERMES_HOME/run_checkpoints/<session_id>.json`.
- At exhaustion, if the summary model call returns empty or fails, Hermes returns a concise handoff message populated from the saved checkpoint rather than losing progress.
- A fresh session resumes only the unfinished `next_action` exactly once via an atomic lock-guarded claim and completion transition.
- All posted results strip shell output, ANSI escapes, prompts, fenced logs, and tracebacks.

## Checkpoint schema

Each saved checkpoint contains:

- `schema_version`: `"1"`
- `checkpoint_id`: stable identifier derived from session, branch, and revision
- `session_id`: originating session id
- `branch`: git branch name at checkpoint time
- `revision`: git HEAD commit SHA at checkpoint time
- `completed_steps`: deduplicated ordered list of completed step summaries
- `next_action`: single unfinished step to execute on resume
- `proof_time`: ISO-8601 UTC timestamp
- `iterations_used`: iterations consumed when saved
- `max_iterations`: configured cap (default `90`)
- `status`: `"saved"` | `"claimed"` | `"completed"`
- `claimed_by_session`, `claimed_at`: set atomically when a fresh session claims resume
- `completed_by_session`, `completed_at`, `result_summary`: set on completion

## Single-execution resume contract

1. `claim_resume_checkpoint(path, session_id)` acquires an exclusive lock file (`<path>.lock`), checks `status == "saved"`, transitions to `"claimed"`, and persists atomically via temp file plus `os.replace`.
2. Replays or concurrent fresh sessions observe `"claimed"` or `"completed"` and return `claimed=False` without re-running the step.
3. `complete_resume_checkpoint(path, session_id, outcome)` verifies the caller holds the claim, appends the resumed step to `completed_steps` without duplicates, formats a concise shell-output-free summary, and transitions to `"completed"`.
4. `run_once_from_checkpoint(path, session_id, executor)` wraps claim, single execution, and completion.

If `executor` raises before completion, the checkpoint remains `"claimed"` (fail closed) so side effects are never duplicated automatically.

## Verification

Run:

```powershell
pytest -o addopts="" tests/agent/test_run_checkpoint.py tests/run_agent/test_iteration_budget_race.py -v
```

## Rollback

Set `HERMES_RUN_CHECKPOINT_ENABLED=0` to disable automatic checkpoint writes in `agent/conversation_loop.py`, or revert the PR. No schema migrations or external services are changed.
