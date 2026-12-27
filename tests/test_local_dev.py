"""Tests for the offline local development launcher and environment setup."""

from pathlib import Path
from unittest.mock import patch

import pytest

from libkernelbot import run_eval
from libkernelbot.consts import (
    MODAL_PROFILING_DISABLED_ERROR,
    SubmissionMode,
    get_gpu_by_name,
)
from libkernelbot.launchers import LocalLauncher
from libkernelbot.report import RunProgressReporter
from libkernelbot.submission import compute_score
from libkernelbot.task import build_task_config, make_task_definition
from libkernelbot.utils import KernelBotError


class _DummyReporter(RunProgressReporter):
    def __init__(self):
        super().__init__("local")
        self.messages: list[str] = []
        self.updates: list[str] = []

    async def push(self, message: str):
        self.messages.append(message)

    async def update(self, message: str):
        self.updates.append(message)


@pytest.mark.asyncio
async def test_local_launcher_executes_real_local_py_leaderboard(project_root: Path):
    task_dir = project_root / "examples" / "local_py"
    definition = make_task_definition(task_dir)
    code = (task_dir / "submission.py").read_text()
    config = build_task_config(
        task=definition.task,
        submission_content=code,
        arch="100",
        mode=SubmissionMode.LEADERBOARD,
    )

    launcher = LocalLauncher()
    reporter = _DummyReporter()
    result = await launcher.run_submission(config, get_gpu_by_name("B200"), reporter)

    assert result.success, result.error
    assert set(result.runs) == {"test", "benchmark", "leaderboard"}
    for stage in ("test", "benchmark", "leaderboard"):
        assert result.runs[stage].run.success is True
        assert result.runs[stage].run.passed is True
    assert compute_score(result, definition.task, submission_id=1) > 0
    assert reporter.messages == ["⏳ Running locally..."]
    assert reporter.updates == ["✅ Running locally... Done"]


@pytest.mark.asyncio
async def test_local_launcher_short_circuits_failing_submission(project_root: Path):
    task_dir = project_root / "examples" / "local_py"
    definition = make_task_definition(task_dir)
    bad_code = "def custom_kernel(data):\n    return [0.0 for _ in data[0]]\n"
    config = build_task_config(
        task=definition.task,
        submission_content=bad_code,
        arch="100",
        mode=SubmissionMode.LEADERBOARD,
    )

    result = await LocalLauncher().run_submission(
        config, get_gpu_by_name("B200"), _DummyReporter()
    )

    assert result.success, result.error
    assert list(result.runs) == ["test"]
    assert result.runs["test"].run.passed is False


@pytest.mark.asyncio
async def test_local_launcher_enforces_modal_profiling_disabled():
    launcher = LocalLauncher()
    with pytest.raises(KernelBotError) as exc:
        await launcher.run_submission(
            {"lang": "py", "mode": "profile"},
            get_gpu_by_name("B200"),
            _DummyReporter(),
        )
    assert exc.value.http_code == 503
    assert str(exc.value) == MODAL_PROFILING_DISABLED_ERROR


@pytest.mark.asyncio
async def test_local_launcher_queue_status():
    status = await LocalLauncher().get_queue_status(get_gpu_by_name("B200"))
    assert status.runner == "Local"
    assert status.gpu == "B200"
    assert status.status == "available"
    assert status.queued_jobs == 0
    assert status.available_runners == 1


def test_init_environment_local_runner_requires_no_external_tokens(monkeypatch):
    from kernelbot.env import init_environment

    for var in ("GITHUB_TOKEN", "GITHUB_REPO", "DISCORD_TOKEN"):
        monkeypatch.delenv(var, raising=False)

    init_environment(skip_discord=True, local_runner=True)

    with pytest.raises(ValueError, match="GITHUB_TOKEN not found"):
        init_environment(skip_discord=True, local_runner=False)


def test_make_system_info_handles_missing_gpu_tools_and_proc_cpuinfo():
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "torch":
            raise ImportError("no torch")
        return real_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch.object(run_eval.subprocess, "check_output", side_effect=FileNotFoundError),
        patch.object(Path, "read_text", side_effect=FileNotFoundError),
    ):
        info = run_eval.make_system_info()

    assert info.runtime == ""
    assert info.gpu == ""
    assert info.hostname != ""
