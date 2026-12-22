import asyncio
import os
import pprint
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from libkernelbot.consts import GPU_TO_SM, ModalGPU, SubmissionMode, get_gpu_by_name
from libkernelbot.launchers import ModalLauncher
from libkernelbot.report import RunProgressReporter
from libkernelbot.task import build_task_config, make_task_definition


def _make_mock_function(
    result=None,
    *,
    get_side_effect=None,
    cancel_side_effect=None,
    stats=None,
    stats_side_effect=None,
    call_id: str = "fc-test",
):
    call = MagicMock()
    call.object_id = call_id
    call.get.aio = AsyncMock(return_value=result, side_effect=get_side_effect)
    call.cancel.aio = AsyncMock(side_effect=cancel_side_effect)

    function = MagicMock()
    function.spawn.aio = AsyncMock(return_value=call)
    function.get_current_stats.aio = AsyncMock(return_value=stats, side_effect=stats_side_effect)
    return function, call


class MockProgressReporter(RunProgressReporter):
    """Test progress reporter that captures messages."""

    def __init__(self, title: str = "Test Modal Run"):
        super().__init__(title)
        self.messages = []
        self.updates = []

    async def push(self, message: str):
        self.messages.append(message)

    async def update(self, message: str):
        self.updates.append(message)


@pytest.mark.asyncio
async def test_modal_submission_uses_native_async_api():
    launcher = ModalLauncher(add_include_dirs=["/extra/include"])
    reporter = MockProgressReporter()
    expected = object()
    function, call = _make_mock_function(expected)
    config = {"lang": "cu"}

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        result = await launcher.run_submission(config, get_gpu_by_name("B200"), reporter)

    assert result is expected
    assert config["include_dirs"] == ["/extra/include"]
    function.spawn.aio.assert_awaited_once_with(config=config)
    call.get.aio.assert_awaited_once_with()
    call.cancel.aio.assert_not_awaited()
    function.remote.assert_not_called()
    assert reporter.messages == ["⏳ Waiting for Modal run to finish..."]
    assert reporter.updates == ["✅ Waiting for modal run to finish... Done"]


@pytest.mark.asyncio
async def test_modal_submission_cancels_remote_call_on_timeout():
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter()
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.Future()

    function, call = _make_mock_function(get_side_effect=hang)
    config = {"lang": "cu"}

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                launcher.run_submission(config, get_gpu_by_name("L4"), reporter),
                timeout=0.05,
            )

    assert started.is_set()
    function.spawn.aio.assert_awaited_once_with(config=config)
    call.cancel.aio.assert_awaited_once_with(terminate_containers=True)


@pytest.mark.asyncio
async def test_modal_submission_cancels_remote_call_on_task_cancellation():
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter()
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.Future()

    function, call = _make_mock_function(get_side_effect=hang)
    config = {"lang": "cu"}

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        task = asyncio.create_task(
            launcher.run_submission(config, get_gpu_by_name("L4"), reporter)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    call.cancel.aio.assert_awaited_once_with(terminate_containers=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mode", ["error", "timeout"])
async def test_modal_submission_cancellation_survives_cancel_rpc_failure(cancel_mode):
    launcher = ModalLauncher(add_include_dirs=[], cancel_timeout_seconds=0.05)
    reporter = MockProgressReporter()
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.Future()

    if cancel_mode == "error":
        cancel_side_effect = RuntimeError("modal cancel rpc failed")
    else:
        async def slow_cancel(*, terminate_containers: bool):
            await asyncio.Future()

        cancel_side_effect = slow_cancel

    function, call = _make_mock_function(
        get_side_effect=hang,
        cancel_side_effect=cancel_side_effect,
    )

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        task = asyncio.create_task(
            launcher.run_submission({"lang": "cu"}, get_gpu_by_name("L4"), reporter)
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    call.cancel.aio.assert_awaited_once_with(terminate_containers=True)


@pytest.mark.asyncio
async def test_modal_submission_does_not_cancel_on_remote_exception():
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter()
    function, call = _make_mock_function(get_side_effect=RuntimeError("remote boom"))

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        with pytest.raises(RuntimeError, match="remote boom"):
            await launcher.run_submission({"lang": "cu"}, get_gpu_by_name("L4"), reporter)

    call.cancel.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_modal_cpu_compile_timeout_cancels_remote_call_and_falls_back(monkeypatch):
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter()
    expected = object()
    compile_started = asyncio.Event()

    async def hang_compile():
        compile_started.set()
        await asyncio.Future()

    cpu_fn, cpu_call = _make_mock_function(get_side_effect=hang_compile, call_id="fc-cpu")
    gpu_fn, gpu_call = _make_mock_function(expected, call_id="fc-gpu")
    config = {
        "lang": "py",
        "sources": {
            "submission.py": "from torch.utils.cpp_extension import load_inline",
        },
    }

    # Trigger asyncio.wait_for timeout after ~0.05s (Timeout.COMPILE + 60).
    monkeypatch.setattr(
        "libkernelbot.launchers.modal.Timeout",
        SimpleNamespace(COMPILE=-59.95),
    )

    def lookup(app_name, name):
        if name == "compile_python_submission":
            return cpu_fn
        return gpu_fn

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", side_effect=lookup):
        result = await launcher.run_submission(config, get_gpu_by_name("L4"), reporter)

    assert compile_started.is_set()
    assert result is expected
    cpu_call.cancel.aio.assert_awaited_once_with(terminate_containers=True)
    gpu_fn.spawn.aio.assert_awaited_once()
    assert (
        gpu_fn.spawn.aio.call_args.kwargs["config"]["cpu_compile"]["info"]["status"]
        == "fallback"
    )
    gpu_call.cancel.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_modal_validation_uses_b200_validation_function():
    launcher = ModalLauncher(add_include_dirs=[])
    expected = {"status": "completed", "result": {"fully_validated": True}}
    function, call = _make_mock_function(expected)
    config = {"version": "v1"}

    with patch(
        "libkernelbot.launchers.modal.modal.Function.from_name",
        return_value=function,
    ) as from_name:
        result = await launcher.run_validation(
            config,
            get_gpu_by_name("B200"),
        )

    assert result == expected
    from_name.assert_called_once_with(
        "discord-bot-runner",
        "run_validation_script_b200",
    )
    function.spawn.aio.assert_awaited_once_with(config=config)
    call.get.aio.assert_awaited_once_with()
    call.cancel.aio.assert_not_awaited()


@pytest.mark.asyncio
async def test_modal_validation_cancels_remote_call_on_cancellation():
    launcher = ModalLauncher(add_include_dirs=[])
    started = asyncio.Event()

    async def hang():
        started.set()
        await asyncio.Future()

    function, call = _make_mock_function(get_side_effect=hang)

    with patch("libkernelbot.launchers.modal.modal.Function.from_name", return_value=function):
        task = asyncio.create_task(
            launcher.run_validation({"version": "v1"}, get_gpu_by_name("B200"))
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    call.cancel.aio.assert_awaited_once_with(terminate_containers=True)


@pytest.mark.asyncio
async def test_modal_queue_status_uses_function_stats():
    launcher = ModalLauncher(add_include_dirs=[])
    function, _ = _make_mock_function(
        stats=SimpleNamespace(backlog=5, num_total_runners=2)
    )

    with patch(
        "libkernelbot.launchers.modal.modal.Function.from_name",
        return_value=function,
    ) as from_name:
        status = await launcher.get_queue_status(get_gpu_by_name("B200"), {"lang": "cu"})

    from_name.assert_called_once_with("discord-bot-runner", "run_cuda_script_b200")
    assert status.runner == "Modal"
    assert status.gpu == "B200"
    assert status.queued_jobs == 5
    assert status.running_jobs is None
    assert status.available_runners == 2
    assert status.status == "available"


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [None, {}])
async def test_modal_queue_status_aggregates_pytorch_and_cuda_when_lang_missing(config):
    launcher = ModalLauncher(add_include_dirs=[])
    both_entered = asyncio.Event()
    entered: list[str] = []

    def make_stats_coro(name: str, stats):
        async def _stats():
            entered.append(name)
            if len(entered) == 2:
                both_entered.set()
            await asyncio.wait_for(both_entered.wait(), timeout=1.0)
            return stats

        return _stats

    py_fn, _ = _make_mock_function(
        stats_side_effect=make_stats_coro(
            "run_pytorch_script_l4",
            SimpleNamespace(backlog=103, num_running_inputs=4, num_total_runners=4),
        )
    )
    cu_fn, _ = _make_mock_function(
        stats_side_effect=make_stats_coro(
            "run_cuda_script_l4",
            SimpleNamespace(backlog=2, num_running_inputs=1, num_total_runners=2),
        )
    )
    functions = {
        "run_pytorch_script_l4": py_fn,
        "run_cuda_script_l4": cu_fn,
    }

    with patch(
        "libkernelbot.launchers.modal.modal.Function.from_name",
        side_effect=lambda app, name: functions[name],
    ):
        status = await launcher.get_queue_status(get_gpu_by_name("L4"), config)

    assert set(entered) == {"run_pytorch_script_l4", "run_cuda_script_l4"}
    assert status.runner == "Modal"
    assert status.gpu == "L4"
    assert status.queued_jobs == 105
    assert status.running_jobs == 5
    assert status.available_runners == 6
    assert status.status == "available"
    assert status.error is None


@pytest.mark.asyncio
async def test_modal_queue_status_tolerates_partial_failure_when_aggregating():
    launcher = ModalLauncher(add_include_dirs=[])
    py_fn, _ = _make_mock_function(
        stats=SimpleNamespace(backlog=103, num_running_inputs=3, num_total_runners=4)
    )
    cu_fn, _ = _make_mock_function(stats_side_effect=RuntimeError("cuda function missing"))
    functions = {
        "run_pytorch_script_l4": py_fn,
        "run_cuda_script_l4": cu_fn,
    }

    with patch(
        "libkernelbot.launchers.modal.modal.Function.from_name",
        side_effect=lambda app, name: functions[name],
    ):
        status = await launcher.get_queue_status(get_gpu_by_name("L4"))

    assert status.runner == "Modal"
    assert status.gpu == "L4"
    assert status.queued_jobs == 103
    assert status.running_jobs == 3
    assert status.available_runners == 4
    assert status.status == "available"
    assert status.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{"lang": "cu"}, None, {}])
async def test_modal_queue_status_reports_unavailable_on_error(config):
    launcher = ModalLauncher(add_include_dirs=[])

    with patch(
        "libkernelbot.launchers.modal.modal.Function.from_name",
        side_effect=RuntimeError("modal unavailable"),
    ):
        status = await launcher.get_queue_status(get_gpu_by_name("B200"), config)

    assert status.runner == "Modal"
    assert status.queued_jobs is None
    assert status.status == "unavailable"
    assert status.error == "modal unavailable"


@pytest.fixture(scope="session")
def modal_deployment(project_root: Path):
    """
    Fixture that ensures Modal is deployed before running tests.
    Runs once per test session and deploys to the specified Modal environment.
    """
    # Determine Modal environment (default to 'test' if not specified)
    modal_env = os.getenv("PYTEST_MODAL_ENV", "pytest")

    print(f"🚀 Deploying to Modal environment: {modal_env}")

    # Deploy to Modal with specific environment
    try:
        result = subprocess.run(
            ["modal", "deploy", "--env", modal_env, "modal_runner_archs.py"],
            cwd=project_root / "src" / "runners",
            capture_output=True,
            text=True,
            timeout=600,  # 10 minute timeout in case image needs to be built (can be very slow)
        )

        if result.returncode != 0:
            # if it fails simply because the environment does not exist, we can fix  that
            if "No such environment" in result.stderr or "not found" in result.stderr:
                result = subprocess.run(
                    ["modal", "environment", "create", modal_env],
                    cwd=project_root / "src" / "runners",
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode != 0:
                    pytest.fail(
                        f"Modal environment `{modal_env}` not available, "
                        f"and failed to create: {result.stderr}"
                    )
                else:
                    # try again, now that the env exists.
                    result = subprocess.run(
                        ["modal", "deploy", "--env", modal_env, "modal_runner_archs.py"],
                        cwd=project_root / "src" / "runners",
                        capture_output=True,
                        text=True,
                        timeout=600,
                    )
                    if result.returncode != 0:
                        pytest.fail(
                            f"Modal deploy failed:\n"
                            f"STDOUT:\n{result.stdout}\n"
                            f"STDERR:\n{result.stderr}"
                        )
            else:
                pytest.fail(
                    f"Modal deploy failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
                )

        print(f"✅ Modal deployment to '{modal_env}' completed successfully")
        print(f"Deploy output: {result.stdout}")

        # Set the Modal environment for the session
        original_env = os.environ.get("MODAL_ENVIRONMENT")
        os.environ["MODAL_ENVIRONMENT"] = modal_env

        yield modal_env

        # Restore original environment
        if original_env is not None:
            os.environ["MODAL_ENVIRONMENT"] = original_env
        elif "MODAL_ENVIRONMENT" in os.environ:
            del os.environ["MODAL_ENVIRONMENT"]

    except subprocess.TimeoutExpired as e:
        pytest.fail(
            f"Modal deploy timed out after 5 minutes:\nstdout: {e.stdout}, stderr:{e.stderr}"
        )
    except Exception as e:
        pytest.fail(f"Modal deploy failed with exception: {e}")


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "gpu_type", [ModalGPU.T4, ModalGPU.H100]  # Reduced from 5 GPUs to 2 for faster CI
)
@pytest.mark.parametrize(
    "task",
    [
        ("vectoradd_py", "submission_cuda_inline.py"),
        ("vectoradd_py", "submission_triton.py"),
        ("vectoradd_py", "submission_mojo.py"),
    ],
)
async def test_modal_launcher_python_script(
    modal_deployment, project_root: Path, gpu_type: ModalGPU, task: Tuple[str, str]
):
    """
    Test ModalLauncher with a real Python script using examples/identity_py.
    """
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter("progress")

    # Load the real identity_py task
    task_path = project_root / "examples" / task[0]
    if not task_path.exists():
        pytest.skip("examples/identity_py not found - skipping Modal integration test")

    # Load the task definition
    task_definition = make_task_definition(task_path)

    # Use the actual working submission from the examples
    submission_content = (task_path / task[1]).read_text()

    config = build_task_config(
        task=task_definition.task,
        submission_content=submission_content,
        arch=GPU_TO_SM[gpu_type.name],
        mode=SubmissionMode.TEST,
    )

    result = await launcher.run_submission(config, gpu_type, reporter)

    # Basic structure and success
    assert result.success, f"Expected successful run, got: {result.error}"
    assert result.error == ""
    assert isinstance(result.runs, dict)

    if task[1] == "submission_cuda_inline.py":
        assert result.cpu_compile.status == "reused", result.cpu_compile
        assert result.cpu_compile.reused >= 2
        assert result.cpu_compile.fallbacks == 0
    else:
        assert result.cpu_compile is None

    # System info - test actual expected values
    assert gpu_type.name in result.system.gpu
    assert "Linux" in result.system.platform

    # Test run structure
    assert "test" in result.runs
    test_run = result.runs["test"]

    # Run needs to succeed
    assert test_run.run.success is True
    assert test_run.run.passed is True
    assert test_run.run.exit_code == 0
    assert test_run.run.duration > 0

    # Test need to succeed
    assert test_run.run.result["check"] == "pass"
    test_count = int(test_run.run.result["test-count"])
    assert test_count == 5
    for i in range(test_count):
        assert test_run.run.result[f"test.{i}.status"] == "pass"
        assert "size:" in test_run.run.result[f"test.{i}.spec"]
        assert "seed:" in test_run.run.result[f"test.{i}.spec"]

    # sanity check for timings
    assert test_run.start < test_run.end

    # check messages
    assert reporter.messages == ["⏳ Waiting for Modal run to finish..."]
    assert reporter.updates == ["✅ Waiting for modal run to finish... Done"]


@pytest.mark.skip(reason="Multi-GPU L4x4 NCCL issues on Modal infrastructure")
@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("script, good", [("submission.py", True), ("wrong.py", False)])
async def test_modal_multi_gpu(modal_deployment, project_root: Path, script: str, good: bool):
    """
    This isn't really a modal test, but instead a test using modal to check
    that multi-gpu submission testing works (on modal...).
    """
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter("progress")

    # Load the real identity_py task
    task_path = project_root / "examples" / "gather"
    if not task_path.exists():
        pytest.skip("examples/gather not found - skipping Modal multi-gpu test")

    # Load the task definition
    task_definition = make_task_definition(task_path)

    # Use the actual working submission from the examples
    submission_content = (task_path / script).read_text()

    config = build_task_config(
        task=task_definition.task,
        submission_content=submission_content,
        arch=GPU_TO_SM[ModalGPU.L4x4.name],
        mode=SubmissionMode.TEST,
    )

    result = await launcher.run_submission(config, ModalGPU.L4x4, reporter)

    # Basic structure and success
    assert result.success, f"Expected successful run, got: {result.error}"
    assert result.error == ""
    assert isinstance(result.runs, dict)

    # System info - test actual expected values
    pprint.pprint(result)
    assert result.system.device_count == 4

    # Test run structure
    assert "test" in result.runs
    test_run = result.runs["test"]

    # For Python runs, compilation is None
    assert test_run.compilation is None

    # Run needs to succeed
    assert test_run.run.success is True
    assert test_run.run.passed is good


@pytest.mark.skip(reason="Multi-GPU L4x4 NCCL issues on Modal infrastructure")
@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("script, good", [("submission.py", True), ("wrong.py", False)])
async def test_modal_multi_gpu_benchmark(
    modal_deployment, project_root: Path, script: str, good: bool
):
    """
    This isn't really a modal test, but instead a test using modal
    to check that multi-gpu submission testing works (on modal...).
    """
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter("progress")

    # Load the real identity_py task
    task_path = project_root / "examples" / "gather"
    if not task_path.exists():
        pytest.skip("examples/gather not found - skipping Modal multi-gpu test")

    # Load the task definition
    task_definition = make_task_definition(task_path)

    # Use the actual working submission from the examples
    submission_content = (task_path / script).read_text()

    config = build_task_config(
        task=task_definition.task,
        submission_content=submission_content,
        arch=GPU_TO_SM[ModalGPU.L4x4.name],
        mode=SubmissionMode.BENCHMARK,
    )

    result = await launcher.run_submission(config, ModalGPU.L4x4, reporter)

    # Basic structure and success
    assert result.success, f"Expected successful run, got: {result.error}"
    assert result.error == ""
    assert isinstance(result.runs, dict)

    # System info - test actual expected values
    pprint.pprint(result)
    assert result.system.device_count == 4

    # Test run structure
    assert "benchmark" in result.runs
    bench_run = result.runs["benchmark"]

    # For Python runs, compilation is None
    assert bench_run.compilation is None

    # Run needs to succeed
    assert bench_run.run.success is True
    assert bench_run.run.passed is good


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("script", ["cheat-fd.py", "cheat-input.py", "cheat-rng.py"])
async def test_modal_launcher_failing_script(modal_deployment, project_root: Path, script: str):
    """
    Test ModalLauncher with a real Python scripts that are designed to be wrong.
    """
    launcher = ModalLauncher(add_include_dirs=[])
    reporter = MockProgressReporter("progress")
    gpu_type = ModalGPU.T4

    # Load the real identity_py task
    task_path = project_root / "examples" / "identity_py"
    if not task_path.exists():
        pytest.skip("examples/identity_py not found - skipping Modal integration test")

    # Load the task definition
    task_definition = make_task_definition(task_path)

    # Use the actual working submission from the examples
    submission_content = (task_path / script).read_text()
    task_definition.task.seed = 653212
    config = build_task_config(
        task=task_definition.task,
        submission_content=submission_content,
        arch=GPU_TO_SM[gpu_type.name],
        mode=SubmissionMode.LEADERBOARD,
    )

    result = await launcher.run_submission(config, gpu_type, reporter)

    # Basic structure and success
    assert result.success, f"Expected successful run, got: {result.error}"
    assert result.error == ""
    assert result.runs["test"].run.passed is False or result.runs["benchmark"].run.passed is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_modal_mojo_leaderboard(modal_deployment, project_root: Path):
    """A Mojo submission goes through test, benchmark and ranked runs with honest timings."""
    launcher = ModalLauncher(add_include_dirs=[])
    gpu_type = ModalGPU.H100
    task_path = project_root / "examples" / "vectoradd_py"
    task_definition = make_task_definition(task_path)
    config = build_task_config(
        task=task_definition.task,
        submission_content=(task_path / "submission_mojo.py").read_text(),
        arch=GPU_TO_SM[gpu_type.name],
        mode=SubmissionMode.LEADERBOARD,
    )

    result = await launcher.run_submission(config, gpu_type, MockProgressReporter())

    assert result.success, result.error
    for name in ("test", "benchmark", "leaderboard"):
        run = result.runs[name].run
        assert run.passed, f"{name}: {run.stderr}"
    # Ranked runs time only the largest case: 16384^2 fp16 values, read twice and written
    # once. Events that missed the Mojo kernel would report far less than H100's
    # bandwidth allows.
    moved_bytes = 3 * 16384 * 16384 * 2
    mean_ns = float(result.runs["leaderboard"].run.result["benchmark.0.mean"])
    assert mean_ns > moved_bytes / 4e12 * 1e9


MOJO_ORDERING_CHECK = """
import os

import torch
from submission import custom_kernel

n = 4096
A = torch.empty(n, n, device="cuda", dtype=torch.float16)
B = torch.empty_like(A)
# Delay PyTorch's queue so a kernel that does not wait for it reads stale inputs.
torch.cuda._sleep(200_000_000)
A.fill_(1)
B.fill_(2)
C = custom_kernel((A, B))
ok = bool((C == 3).all())

with os.fdopen(int(os.environ["POPCORN_FD"]), "w") as out:
    out.write("check: " + ("pass" if ok else "fail") + "\\n")
"""


@pytest.mark.integration
@pytest.mark.asyncio
async def test_modal_mojo_is_ordered_with_torch(modal_deployment, project_root: Path):
    """Submissions may not name streams, so Mojo launches on its own queue. It must still
    wait for, and be waited on by, work on PyTorch's default stream."""
    launcher = ModalLauncher(add_include_dirs=[])
    task_path = project_root / "examples" / "vectoradd_py"
    config = {
        "lang": "py",
        "main": "eval.py",
        "mode": SubmissionMode.TEST.value,
        "arch": GPU_TO_SM[ModalGPU.H100.name],
        "tests": [{"size": 1}],
        "sources": {
            "eval.py": MOJO_ORDERING_CHECK,
            "submission.py": (task_path / "submission_mojo.py").read_text(),
            "task.py": (task_path / "task.py").read_text(),
        },
    }

    result = await launcher.run_submission(config, ModalGPU.H100, MockProgressReporter())

    assert result.success, result.error
    run = result.runs["test"].run
    assert run.passed, run.stderr
