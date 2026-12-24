"""Tests for pre-exhaustion run checkpoints and deduplicated resume (AOPS-41)."""

from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.iteration_budget import IterationBudget
from agent.run_checkpoint import (
    DEFAULT_CHECKPOINT_THRESHOLD,
    MAX_ITERATIONS,
    build_checkpoint,
    claim_resume_checkpoint,
    complete_resume_checkpoint,
    format_concise_resume_result,
    format_exhaustion_handoff_message,
    infer_progress_from_messages,
    load_checkpoint,
    run_once_from_checkpoint,
    save_checkpoint,
    should_save_pre_exhaustion_checkpoint,
    strip_shell_output,
)


def _init_temp_git_repo(repo_dir: Path, branch: str = "fix/pr-321-audit") -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", branch], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Agent"], cwd=repo_dir, check=True, capture_output=True)
    (repo_dir / "README.md").write_text("seed\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "seed commit"], cwd=repo_dir, check=True, capture_output=True)
    rev = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()
    return rev


def test_max_iterations_limit_remains_90():
    import inspect
    from agent.agent_init import init_agent

    assert MAX_ITERATIONS == 90
    sig = inspect.signature(init_agent)
    assert sig.parameters["max_iterations"].default == 90
    budget = IterationBudget(MAX_ITERATIONS)
    assert budget.max_total == 90
    assert budget.remaining == 90


def test_pre_exhaustion_threshold_triggers_before_limit():
    assert DEFAULT_CHECKPOINT_THRESHOLD == 5
    assert should_save_pre_exhaustion_checkpoint(80, 90) is False
    assert should_save_pre_exhaustion_checkpoint(84, 90) is False
    assert should_save_pre_exhaustion_checkpoint(85, 90) is True
    assert should_save_pre_exhaustion_checkpoint(89, 90) is True
    # Already exhausted is handled by the exhaustion handoff path.
    assert should_save_pre_exhaustion_checkpoint(90, 90) is False
    assert should_save_pre_exhaustion_checkpoint(91, 90) is False


def test_save_and_load_checkpoint_captures_git_state(tmp_path):
    repo_dir = tmp_path / "repo"
    expected_branch = "fix/pr-321-audit"
    expected_rev = _init_temp_git_repo(repo_dir, branch=expected_branch)
    cp_path = tmp_path / "checkpoints" / "sess-321.json"

    cp = build_checkpoint(
        session_id="sess-321",
        completed_steps=["Rebased PR #321", "Updated audit helper", "Rebased PR #321"],
        next_action="Run PR #321 audit tests",
        iterations_used=85,
        max_iterations=90,
        workdir=repo_dir,
        proof_time="2026-12-19T15:00:00Z",
    )
    save_checkpoint(cp_path, cp)
    loaded = load_checkpoint(cp_path)

    assert loaded.branch == expected_branch
    assert loaded.revision == expected_rev
    assert loaded.completed_steps == ("Rebased PR #321", "Updated audit helper")
    assert loaded.next_action == "Run PR #321 audit tests"
    assert loaded.proof_time == "2026-12-19T15:00:00Z"
    assert loaded.iterations_used == 85
    assert loaded.max_iterations == 90
    assert loaded.status == "saved"


def test_fresh_session_resumes_unfinished_step_exactly_once(tmp_path):
    repo_dir = tmp_path / "repo"
    expected_rev = _init_temp_git_repo(repo_dir, branch="fix/pr-321-audit")
    cp_path = tmp_path / "checkpoints" / "sess-321.json"

    cp = build_checkpoint(
        session_id="sess-321",
        completed_steps=["Preserved local patch", "Checked diff scope"],
        next_action="Run audit verification suite",
        iterations_used=87,
        max_iterations=90,
        workdir=repo_dir,
        proof_time="2026-12-19T15:05:00Z",
    )
    save_checkpoint(cp_path, cp)

    executed_actions: list[str] = []

    def executor(checkpoint):
        executed_actions.append(checkpoint.next_action)
        return (
            "Audit suite passed (4/4 tests).\n"
            "```bash\n$ pytest -q\n....\nCommand exited with code 0\n```\n"
            "STDOUT: noisy log line\n"
        )

    ran_first, msg_first, done_cp = run_once_from_checkpoint(
        cp_path, session_id="fresh-session-1", executor=executor, now="2026-12-19T15:06:00Z"
    )
    ran_second, msg_second, replay_cp = run_once_from_checkpoint(
        cp_path, session_id="fresh-session-2", executor=executor, now="2026-12-19T15:07:00Z"
    )
    ran_same, msg_same, _ = run_once_from_checkpoint(
        cp_path, session_id="fresh-session-1", executor=executor, now="2026-12-19T15:08:00Z"
    )

    assert ran_first is True
    assert ran_second is False
    assert ran_same is False
    assert executed_actions == ["Run audit verification suite"]
    assert done_cp.status == "completed"
    assert done_cp.completed_by_session == "fresh-session-1"
    assert done_cp.completed_steps == (
        "Preserved local patch",
        "Checked diff scope",
        "Run audit verification suite",
    )
    assert "fix/pr-321-audit" in msg_first
    assert expected_rev[:12] in msg_first
    assert "2026-12-19T15:06:00Z" in msg_first
    assert "Audit suite passed (4/4 tests)." in msg_first
    # Zero shell output in posted result.
    assert "pytest -q" not in msg_first
    assert "STDOUT:" not in msg_first
    assert "Command exited with code" not in msg_first
    assert "```" not in msg_first
    assert msg_second == msg_first
    assert msg_same == msg_first
    assert replay_cp.status == "completed"


def test_concurrent_fresh_sessions_only_one_wins_claim(tmp_path):
    cp_path = tmp_path / "checkpoints" / "race.json"
    cp = build_checkpoint(
        session_id="orig",
        completed_steps=["Step 1"],
        next_action="Unfinished step 2",
        iterations_used=88,
        max_iterations=90,
        branch="main",
        revision="abc123def4567890",
        proof_time="2026-12-19T15:09:00Z",
    )
    save_checkpoint(cp_path, cp)

    def try_claim(idx: int):
        return claim_resume_checkpoint(cp_path, session_id=f"worker-{idx}", now="2026-12-19T15:09:01Z")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(try_claim, range(6)))

    winners = [r for r in results if r.claimed]
    losers = [r for r in results if not r.claimed]
    assert len(winners) == 1
    assert len(losers) == 5
    assert all(r.reason == "already_claimed" for r in losers)


def test_complete_checkpoint_fails_closed_for_wrong_or_unclaimed_session(tmp_path):
    cp_path = tmp_path / "checkpoints" / "guard.json"
    cp = build_checkpoint(
        session_id="orig",
        completed_steps=["Step 1"],
        next_action="Step 2",
        iterations_used=86,
        max_iterations=90,
        branch="main",
        revision="deadbeef01234567",
        proof_time="2026-12-19T15:10:00Z",
    )
    save_checkpoint(cp_path, cp)

    with pytest.raises(ValueError, match="cannot complete checkpoint in status saved"):
        complete_resume_checkpoint(cp_path, session_id="other", outcome="done")

    claim = claim_resume_checkpoint(cp_path, session_id="owner-session")
    assert claim.claimed is True

    with pytest.raises(ValueError, match="claimed by owner-session"):
        complete_resume_checkpoint(cp_path, session_id="intruder-session", outcome="spoofed")


def test_strip_shell_output_removes_fences_ansi_prompts_and_logs():
    noisy = (
        "\x1b[32mPASS\x1b[0m Verification finished cleanly.\n"
        "$ git status\n"
        "PS C:\\Users\\mike> pytest -v\n"
        "```shell\n"
        "Command exited with code 0\n"
        "STDOUT: line1\n"
        "```\n"
        "Traceback (most recent call last):\n"
        '  File "app.py", line 12, in run\n'
        "STDERR: warning\n"
        "Result posted."
    )
    cleaned = strip_shell_output(noisy, max_chars=240)
    assert "\x1b[" not in cleaned
    assert "git status" not in cleaned
    assert "pytest -v" not in cleaned
    assert "```" not in cleaned
    assert "STDOUT:" not in cleaned
    assert "STDERR:" not in cleaned
    assert "Traceback" not in cleaned
    assert "PASS Verification finished cleanly." in cleaned
    assert "Result posted." in cleaned
    assert "\u2014" not in cleaned
    assert "\u2013" not in cleaned
    assert " -- " not in cleaned


def test_exhaustion_handoff_message_includes_required_fields_without_shell_output(tmp_path):
    cp = build_checkpoint(
        session_id="sess-321",
        completed_steps=["Saved patch", "Validated branch"],
        next_action="Run final audit test",
        iterations_used=90,
        max_iterations=90,
        branch="fix/pr-321-audit",
        revision="cafebabe1234567890",
        proof_time="2026-12-19T15:11:00Z",
    )
    msg = format_exhaustion_handoff_message(cp)
    assert "90/90" in msg
    assert "fix/pr-321-audit@cafebabe1234" in msg
    assert "Saved patch" in msg
    assert "Run final audit test" in msg
    assert "2026-12-19T15:11:00Z" in msg
    assert "```" not in msg
    assert "STDOUT:" not in msg


def test_infer_progress_from_messages_tracks_completed_and_pending_tools():
    messages = [
        {"role": "user", "content": "fix #321"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "name": "read_file", "tool_call_id": "1", "content": "ok"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "2", "function": {"name": "terminal", "arguments": "{}"}}],
        },
    ]
    completed, next_action = infer_progress_from_messages(messages)
    assert completed == ["Completed tool step: read_file"]
    assert "terminal" in next_action


def test_format_concise_resume_result_enforces_length_and_no_dashes():
    cp = build_checkpoint(
        session_id="sess-long",
        completed_steps=["Step A"],
        next_action="Finish step B",
        iterations_used=88,
        max_iterations=90,
        branch="feat/test",
        revision="1234567890abcdef",
        proof_time="2026-12-19T15:12:00Z",
    )
    outcome = "Done \u2014 verified -- " + ("all checks green " * 40)
    summary = format_concise_resume_result(cp, outcome, max_chars=260)
    assert len(summary) <= 260
    assert "\u2014" not in summary
    assert "\u2013" not in summary
    assert " -- " not in summary


def test_pre_exhaustion_checkpoint_and_fresh_resume_in_conversation_loop(tmp_path, monkeypatch):
    """Run a real 90-iteration AIAgent loop that hits exhaustion without a summary and resumes once."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_RUN_CHECKPOINT_ENABLED", "1")
    monkeypatch.chdir(tmp_path)
    expected_rev = _init_temp_git_repo(tmp_path, branch="fix/pr-321-audit")
    cp_path = tmp_path / "run_checkpoints" / "sess-loop-321.json"

    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": "audit_step",
                "description": "synthetic audit step",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    pre_exhaustion_snapshots: list[int] = []
    call_counter = {"n": 0}

    def fake_create(**_kwargs):
        call_counter["n"] += 1
        # Capture the saved pre-exhaustion checkpoint right as iterations 85 and 86 enter the LLM call.
        if call_counter["n"] in (85, 86) and cp_path.exists():
            pre_exhaustion_snapshots.append(load_checkpoint(cp_path).iterations_used)
        if call_counter["n"] <= 90:
            tc = SimpleNamespace(
                id=f"tc-{call_counter['n']}",
                type="function",
                function=SimpleNamespace(name="audit_step", arguments="{}"),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc], reasoning=None)
            choice = SimpleNamespace(message=msg, finish_reason="tool_calls")
            return SimpleNamespace(choices=[choice], usage=None)
        # Summary call returns empty so fallback handoff message must preserve progress.
        msg = SimpleNamespace(content="", tool_calls=None, reasoning=None)
        choice = SimpleNamespace(message=msg, finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=None)

    with (
        patch("run_agent.get_tool_definitions", return_value=tool_defs),
        patch("run_agent.check_toolset_requirements", return_value={}),
        patch("run_agent.OpenAI"),
        patch("run_agent.handle_function_call", return_value='{"ok": true}'),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            session_id="sess-loop-321",
        )
        assert agent.max_iterations == 90
        agent.run_checkpoint_path = cp_path
        agent.client = MagicMock()
        agent.client.chat.completions.create.side_effect = fake_create
        agent._ensure_primary_openai_client = lambda reason="": agent.client

        result = agent.run_conversation("Finish PR #321 audit verification")

    final_msg = result["final_response"]
    assert result["completed"] is False
    assert result["api_calls"] == 90
    assert pre_exhaustion_snapshots == [85, 86]

    assert cp_path.exists()
    saved = load_checkpoint(cp_path)
    assert saved.branch == "fix/pr-321-audit"
    assert saved.revision == expected_rev
    assert "Completed tool step: audit_step" in saved.completed_steps
    assert saved.next_action
    assert saved.proof_time.endswith("Z")
    assert saved.max_iterations == 90
    assert saved.iterations_used == 90
    assert saved.status == "saved"

    assert f"fix/pr-321-audit@{expected_rev[:12]}" in final_msg
    assert "Completed tool step: audit_step" in final_msg
    assert saved.proof_time in final_msg
    assert "```" not in final_msg

    # Fresh session resumes only the unfinished step once.
    calls: list[str] = []

    def resume_executor(cp):
        calls.append(cp.next_action)
        return "Tests verified.\n```bash\n$ pytest\nCommand exited with code 0\n```"

    ran1, posted1, _ = run_once_from_checkpoint(cp_path, "fresh-sess-A", resume_executor)
    ran2, posted2, _ = run_once_from_checkpoint(cp_path, "fresh-sess-B", resume_executor)

    assert ran1 is True
    assert ran2 is False
    assert len(calls) == 1
    assert "Tests verified." in posted1
    assert "pytest" not in posted1
    assert "Command exited with code" not in posted1
    assert posted2 == posted1


def test_resume_entrypoint_runs_unfinished_step_once(tmp_path, monkeypatch, capsys):
    from agent.run_checkpoint import default_checkpoint_path
    from hermes_cli import oneshot

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    save_checkpoint(
        default_checkpoint_path("old-session"),
        build_checkpoint(
            session_id="old-session",
            completed_steps=["Completed tool step: audit_step"],
            next_action="Resume pending tool step: verify",
            iterations_used=90,
            branch="fix/x",
            revision="a" * 40,
        ),
    )
    prompts: list[str] = []

    def fake_run_agent(prompt, **_kwargs):
        prompts.append(prompt)
        print("$ noisy shell output")
        return "Verification passed."

    monkeypatch.setattr(oneshot, "_run_agent", fake_run_agent)

    assert oneshot.run_resume_checkpoint("old-session") == 0
    first = capsys.readouterr().out
    assert oneshot.run_resume_checkpoint("old-session") == 0
    second = capsys.readouterr().out

    assert len(prompts) == 1
    assert "Resume pending tool step: verify" in prompts[0]
    assert "old-session" in prompts[0]
    assert "Verification passed." in first
    assert "noisy" not in first
    assert second == first
    assert oneshot.run_resume_checkpoint("missing-session") == 1
