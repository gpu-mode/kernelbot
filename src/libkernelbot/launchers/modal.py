import asyncio
import os
import time

import modal

from libkernelbot.consts import (
    GPU,
    MODAL_PROFILING_DISABLED_ERROR,
    ModalGPU,
    SubmissionMode,
    Timeout,
)
from libkernelbot.python_precompile import should_precompile
from libkernelbot.report import RunProgressReporter
from libkernelbot.run_eval import FullResult
from libkernelbot.utils import KernelBotError, setup_logging

from .launcher import Launcher, RunnerQueueStatus

logger = setup_logging(__name__)

CANCEL_TIMEOUT_SECONDS = 10.0


def _sum_optional_ints(values: list[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    return sum(present) if present else None


class ModalLauncher(Launcher):
    def __init__(
        self,
        add_include_dirs: list,
        *,
        app_name: str | None = None,
        cancel_timeout_seconds: float = CANCEL_TIMEOUT_SECONDS,
    ):
        super().__init__("Modal", gpus=ModalGPU)
        self.additional_include_dirs = add_include_dirs
        self.app_name = app_name or os.environ.get("KERNELBOT_MODAL_APP", "discord-bot-runner")
        self.cancel_timeout_seconds = cancel_timeout_seconds

    def _get_function(self, name: str):
        return modal.Function.from_name(self.app_name, name)

    async def _cancel_call(self, call, func_name: str) -> None:
        call_id = getattr(call, "object_id", None)
        logger.info("Cancelling Modal function call %s (%s)", call_id, func_name)
        try:
            await asyncio.wait_for(
                call.cancel.aio(terminate_containers=True),
                timeout=self.cancel_timeout_seconds,
            )
        except Exception:
            logger.warning(
                "Failed to cancel Modal function call %s (%s)",
                call_id,
                func_name,
                exc_info=True,
            )

    async def _call_remote(self, func_name: str, *, config: dict):
        function = self._get_function(func_name)
        call = await function.spawn.aio(config=config)
        try:
            return await call.get.aio()
        except asyncio.CancelledError:
            await self._cancel_call(call, func_name)
            raise

    async def run_submission(
        self, config: dict, gpu_type: GPU, status: RunProgressReporter
    ) -> FullResult:
        if config.get("mode") == SubmissionMode.PROFILE.value:
            raise KernelBotError(MODAL_PROFILING_DISABLED_ERROR, code=503)
        if config["lang"] == "cu":
            config["include_dirs"] = config.get("include_dirs", []) + self.additional_include_dirs
        func_name = self._function_name(config, gpu_type)

        logger.info(f"Starting Modal run using {func_name}")

        await status.push("⏳ Waiting for Modal run to finish...")

        if os.environ.get("KERNELBOT_CPU_COMPILE", "1") != "0" and should_precompile(config):
            started = time.perf_counter()
            try:
                packet = await asyncio.wait_for(
                    self._call_remote("compile_python_submission", config=config),
                    timeout=Timeout.COMPILE + 60,
                )
            except Exception as exc:
                # Old deployments and unavailable CPU workers retain the existing GPU path.
                packet = {
                    "artifacts": b"",
                    "info": {
                        "status": "fallback",
                        "duration": time.perf_counter() - started,
                        "reason": str(exc)[-1000:],
                    },
                }
            config = {**config, "cpu_compile": packet}

        result = await self._call_remote(func_name, config=config)
        if getattr(result, "cpu_compile", None) is not None:
            logger.info("Modal CPU compilation outcome: %s", result.cpu_compile)

        await status.update("✅ Waiting for modal run to finish... Done")

        return result

    async def run_validation(self, config: dict, gpu_type: GPU) -> dict:
        func_name = f"run_validation_script_{gpu_type.value.lower()}"
        logger.info(
            "Starting Modal application validation using %s for contract %s",
            func_name,
            config.get("version"),
        )
        return await self._call_remote(func_name, config=config)

    def _function_name(self, config: dict, gpu_type: GPU) -> str:
        func_type = "pytorch" if config["lang"] == "py" else "cuda"
        return f"run_{func_type}_script_{gpu_type.value.lower()}"

    def _queue_function_names(self, config: dict | None, gpu_type: GPU) -> list[str]:
        if config and config.get("lang"):
            return [self._function_name(config, gpu_type)]
        return [
            self._function_name({"lang": "py"}, gpu_type),
            self._function_name({"lang": "cu"}, gpu_type),
        ]

    async def _fetch_function_stats(self, func_name: str):
        return await self._get_function(func_name).get_current_stats.aio()

    async def get_queue_status(
        self, gpu_type: GPU, config: dict | None = None
    ) -> RunnerQueueStatus:
        func_names = self._queue_function_names(config, gpu_type)
        results = await asyncio.gather(
            *(self._fetch_function_stats(name) for name in func_names),
            return_exceptions=True,
        )

        stats_list = []
        errors: list[Exception] = []
        for func_name, result in zip(func_names, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result
                logger.warning("Could not get Modal queue stats for %s", func_name, exc_info=result)
                errors.append(result)
            else:
                stats_list.append(result)

        if not stats_list:
            return RunnerQueueStatus(
                runner=self.name,
                gpu=gpu_type.name,
                queued_jobs=None,
                status="unavailable",
                error="; ".join(dict.fromkeys(str(e) for e in errors)),
            )

        return RunnerQueueStatus(
            runner=self.name,
            gpu=gpu_type.name,
            queued_jobs=_sum_optional_ints([getattr(s, "backlog", None) for s in stats_list]),
            running_jobs=_sum_optional_ints(
                [getattr(s, "num_running_inputs", None) for s in stats_list]
            ),
            available_runners=_sum_optional_ints(
                [getattr(s, "num_total_runners", None) for s in stats_list]
            ),
        )
