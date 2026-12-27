"""Tests that Modal NCU profiling is disabled while non-Modal profiling stays intact."""

import base64
import datetime
import importlib
import io
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException, UploadFile
from fastapi.testclient import TestClient

from libkernelbot import run_eval
from libkernelbot.consts import (
    MODAL_PROFILING_DISABLED_ERROR,
    ModalGPU,
    SubmissionMode,
    get_gpu_by_name,
)
from libkernelbot.launchers import ModalLauncher
from libkernelbot.report import RunProgressReporter
from libkernelbot.submission import SubmissionRequest, prepare_submission
from libkernelbot.utils import KernelBotError


def _mock_backend(gpu_types: list[str]):
    backend = MagicMock()
    backend.accepts_jobs = True
    db = MagicMock()
    backend.db = db
    db.__enter__ = MagicMock(return_value=db)
    db.__exit__ = MagicMock(return_value=None)
    db.is_user_banned.return_value = False
    db.check_rate_limit.return_value = None
    db.get_leaderboard.return_value = {
        "task": MagicMock(),
        "secret_seed": 12345,
        "deadline": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1),
        "name": "matmul_v3",
    }
    db.get_leaderboard_gpu_types.return_value = gpu_types
    return backend


class _DummyReporter(RunProgressReporter):
    async def push(self, message: str):
        pass

    async def update(self, message: str):
        pass


def test_profile_endpoint_is_disabled_and_does_not_hit_catchall():
    from kernelbot.api.main import app

    response = TestClient(app).post(
        "/profile/matmul_v3/B200",
        files={"file": ("submission.py", b"pass")},
    )
    assert response.status_code == 503
    assert response.json()["detail"] == MODAL_PROFILING_DISABLED_ERROR


@pytest.mark.parametrize(
    "path",
    [
        "/matmul_v3/B200/profile",
        "/matmul_v3/b200/PROFILE",
        "/submission/matmul_v3/B200/profile",
        "/admin/submission/matmul_v3/B200/profile",
    ],
)
def test_submission_routes_reject_modal_profile_with_503(path):
    from kernelbot.api import main

    user = {"user_name": "user", "user_id": "1", "id_type": "cli"}
    db = MagicMock()
    main.app.dependency_overrides[main.validate_cli_header] = lambda: user
    main.app.dependency_overrides[main.validate_user_header] = lambda: user
    main.app.dependency_overrides[main.require_admin] = lambda: None
    main.app.dependency_overrides[main.get_db] = lambda: db
    try:
        response = TestClient(main.app).post(
            path,
            files={"file": ("submission.py", b"pass")},
        )
        assert response.status_code == 503
        assert response.json()["detail"] == MODAL_PROFILING_DISABLED_ERROR
        db.__enter__.assert_not_called()
    finally:
        main.app.dependency_overrides.clear()


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_name", [gpu.name for gpu in ModalGPU])
async def test_to_submit_info_rejects_profile_mode_on_modal_gpus(gpu_name):
    from kernelbot.api.api_utils import to_submit_info

    db = MagicMock()
    db.__enter__.return_value.get_leaderboard.return_value = {"gpu_types": [gpu_name]}
    with pytest.raises(HTTPException) as exc:
        await to_submit_info(
            {"user_name": "user", "user_id": "1", "id_type": "cli"},
            "profile",
            UploadFile(io.BytesIO(b"pass"), filename="submission.py"),
            "matmul_v3",
            gpu_name,
            db,
        )
    assert exc.value.status_code == 503
    assert exc.value.detail == MODAL_PROFILING_DISABLED_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu_name", ["MI300", "B200_Nebius"])
async def test_to_submit_info_allows_profile_mode_on_non_modal_gpus(gpu_name):
    from kernelbot.api.api_utils import to_submit_info

    db = MagicMock()
    db.__enter__.return_value.get_leaderboard.return_value = {"gpu_types": [gpu_name]}
    request, mode = await to_submit_info(
        {"user_name": "user", "user_id": "1", "id_type": "cli"},
        "profile",
        UploadFile(io.BytesIO(b"pass"), filename="submission.py"),
        "matmul_v3",
        gpu_name,
        db,
    )
    assert mode == SubmissionMode.PROFILE
    assert request.gpus == [gpu_name]


@pytest.mark.parametrize(
    "task_gpus,req_gpus",
    [
        (["B200"], ["B200"]),
        (["B200"], None),
        (["H100", "B200"], None),
        (["B200", "MI300"], ["B200"]),
    ],
)
def test_prepare_submission_rejects_modal_profiling(task_gpus, req_gpus):
    backend = _mock_backend(task_gpus)
    req = SubmissionRequest(
        code="pass",
        file_name="submission.py",
        user_id=1,
        user_name="user",
        gpus=req_gpus,
        leaderboard="matmul_v3",
    )
    with pytest.raises(KernelBotError) as exc:
        prepare_submission(req, backend, SubmissionMode.PROFILE)
    assert exc.value.http_code == 503
    assert str(exc.value) == MODAL_PROFILING_DISABLED_ERROR


def test_prepare_submission_filters_modal_gpus_for_interactive_profiling():
    backend = _mock_backend(["B200", "MI300"])
    req = SubmissionRequest(
        code="pass",
        file_name="submission.py",
        user_id=1,
        user_name="user",
        gpus=None,
        leaderboard="matmul_v3",
    )
    processed = prepare_submission(req, backend, SubmissionMode.PROFILE)
    assert processed.task_gpus == ["MI300"]
    assert processed.gpus == ["MI300"]

    backend_multi = _mock_backend(["B200", "MI300", "MI355X"])
    processed_multi = prepare_submission(req, backend_multi, SubmissionMode.PROFILE)
    assert processed_multi.task_gpus == ["MI300", "MI355X"]
    assert processed_multi.gpus is None


@pytest.mark.asyncio
async def test_modal_launcher_refuses_profile_mode():
    launcher = ModalLauncher(add_include_dirs=[])
    with patch("libkernelbot.launchers.modal.modal.Function.from_name") as from_name:
        with pytest.raises(KernelBotError) as exc:
            await launcher.run_submission(
                {"lang": "py", "mode": "profile"},
                get_gpu_by_name("B200"),
                _DummyReporter("test"),
            )
    assert exc.value.http_code == 503
    assert str(exc.value) == MODAL_PROFILING_DISABLED_ERROR
    from_name.assert_not_called()


def test_modal_runner_refuses_profile_mode(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "src/runners"))
    modal_runner = importlib.import_module("modal_runner")
    with patch.object(modal_runner, "run_with_cpu_artifacts") as run_artifacts:
        result = modal_runner.modal_run_config({"lang": "py", "mode": "profile"})
    assert not result.success
    assert result.error == MODAL_PROFILING_DISABLED_ERROR
    assert result.runs == {}
    run_artifacts.assert_not_called()


def test_ncu_captures_children_and_exports_reports_for_github_nvidia(tmp_path):
    result = SimpleNamespace(success=True, stderr="", result={})

    def capture(command, **kwargs):
        assert command[command.index("--clock-control") + 1] == "none"
        assert command[command.index("--target-processes") + 1] == "all"
        assert command[command.index("--launch-count") + 1] == "10"
        assert kwargs["extra_env"] == {"POPCORN_NCU": "1"}
        (tmp_path / "profile.ncu-rep").write_bytes(b"report")
        return result

    with (
        patch.object(run_eval, "run_program", side_effect=capture),
        patch.object(
            run_eval.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0, stdout="counter data", stderr=""),
        ),
    ):
        run, profile = run_eval.profile_program_ncu(
            ["python3", "eval.py"],
            None,
            30,
            False,
            tmp_path,
        )
    assert run.success
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(profile.trace))) as archive:
        names = {name.split("/")[-1] for name in archive.namelist()}
        assert {"profile.ncu-rep", "ncu-details.txt", "ncu-details.csv"} <= names


def test_empty_ncu_capture_is_a_failure(tmp_path):
    result = SimpleNamespace(success=True, stderr="", stdout="No kernels profiled", result={})
    with patch.object(run_eval, "run_program", return_value=result):
        run, profile = run_eval.profile_program_ncu(["eval"], None, 30, False, tmp_path)
    assert not run.success
    assert profile is None
    assert "did not produce a report" in run.stderr
    assert run.stdout == "No kernels profiled"
