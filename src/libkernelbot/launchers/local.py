"""Local development launcher executing the real `run_eval.run_config` in a subprocess."""

from __future__ import annotations

import asyncio
import contextlib
import os
import pickle
import signal
import sys
import tempfile
from pathlib import Path

from libkernelbot.consts import (
    GPU,
    MODAL_PROFILING_DISABLED_ERROR,
    GitHubGPU,
    ModalGPU,
    SubmissionMode,
)
from libkernelbot.report import RunProgressReporter
from libkernelbot.run_eval import FullResult, SystemInfo
from libkernelbot.utils import KernelBotError, setup_logging
from libkernelbot.validation_runtime import run_validation_config

from .launcher import Launcher, RunnerQueueStatus

logger = setup_logging(__name__)

# Run in a child process so `run_pytorch_script`'s `os.chdir()` never races
# across concurrent public/secret runs or mutates the API server's cwd.
_SUBPROCESS_RUN_CONFIG = (
    "import pickle, sys; "
    "from pathlib import Path; "
    "from libkernelbot.run_eval import run_config; "
    "cfg = pickle.loads(Path(sys.argv[1]).read_bytes()); "
    "res = run_config(cfg); "
    "Path(sys.argv[2]).write_bytes(pickle.dumps(res))"
)


async def _run_config_subprocess(config: dict) -> FullResult:
    with tempfile.TemporaryDirectory(prefix="kernelbot-local-runner-") as tmpdir:
        tmp = Path(tmpdir)
        workdir = tmp / "work"
        workdir.mkdir()
        cfg_path = tmp / "config.pkl"
        res_path = tmp / "result.pkl"
        cfg_path.write_bytes(pickle.dumps(config))

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            _SUBPROCESS_RUN_CONFIG,
            str(cfg_path),
            str(res_path),
            cwd=str(workdir),
            start_new_session=True,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await proc.communicate()
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            await proc.wait()
            raise

        if proc.returncode != 0 or not res_path.is_file():
            err_text = stderr.decode("utf-8", errors="replace").strip()
            return FullResult(
                success=False,
                error=f"Local runner failed (exit {proc.returncode}):\n{err_text}",
                runs={},
                system=SystemInfo(),
            )
        return pickle.loads(res_path.read_bytes())


class LocalLauncher(Launcher):
    """Run submissions locally through the real `run_eval.run_config` pipeline.

    Works without Modal or GitHub Actions for pure-Python tasks (such as
    ``examples/local_py``) or on a developer machine with a local GPU.
    """

    def __init__(self):
        super().__init__("Local", gpus=[*ModalGPU, *GitHubGPU])

    async def run_submission(
        self, config: dict, gpu_type: GPU, status: RunProgressReporter
    ) -> FullResult:
        if gpu_type.runner == "Modal" and config.get("mode") == SubmissionMode.PROFILE.value:
            raise KernelBotError(MODAL_PROFILING_DISABLED_ERROR, code=503)

        logger.info("Starting local run for %s", gpu_type.name)
        await status.push("⏳ Running locally...")
        result = await _run_config_subprocess(config)
        await status.update("✅ Running locally... Done")
        return result

    async def run_validation(self, config: dict, gpu_type: GPU) -> dict:
        return await asyncio.to_thread(run_validation_config, config)

    async def get_queue_status(
        self, gpu_type: GPU, config: dict | None = None
    ) -> RunnerQueueStatus:
        return RunnerQueueStatus(
            runner=self.name,
            gpu=gpu_type.name,
            queued_jobs=0,
            running_jobs=0,
            available_runners=1,
            status="available",
        )
