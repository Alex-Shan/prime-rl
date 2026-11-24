"""Step-boundary GPU loans for local auxiliary vLLM rollout."""

import asyncio
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Literal

import httpx
import pynvml
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from prime_rl.utils.logger import get_logger, setup_logger

AUX_URL = "PRL_AUX_ROLLOUT_URL"
AUX_TOKEN = "PRL_AUX_ROLLOUT_TOKEN"
AUX_DIR = "PRL_AUX_ROLLOUT_DIR"
AUX_RESIDENCY = "PRL_AUX_TRAINER_RESIDENCY"
ENGINE_TOKEN = "PRL_AUX_ENGINE_TOKEN"
AUTH_HEADER = "x-prl-aux-token"
GENERATE = "/inference/v1/generate"
GIB = 1 << 30


class AuxiliaryRuntimeConfig(BaseModel):
    port: int
    engine_port: int
    gpu: int
    engine_config: Path
    snapshot_dir: Path
    primary_url: str
    max_inflight: int
    fraction: float
    trainer_residency: Literal["gpu", "cpu"]
    metrics_path: Path
    request_timeout: float


class Offer(BaseModel):
    step: int
    version: int


@dataclass
class Loan:
    step: int
    version: int
    baseline: int
    started: float = field(default_factory=monotonic)
    activation: asyncio.Task | None = None
    accepting: bool = False
    revoked: bool = False
    aborting: bool = False
    touched: bool = False
    activation_failed: bool = False
    offered: int = 0
    completed: int = 0
    retries: int = 0
    wake_seconds: float = 0.0
    auxiliary_seconds: float = 0.0
    ready_at: float | None = None
    requests: dict[asyncio.Task, asyncio.Event] = field(default_factory=dict)


class AuxiliaryRollout:
    def __init__(self, config: AuxiliaryRuntimeConfig):
        self.config = config
        self.logger = get_logger()
        self.token = os.environ[AUX_TOKEN]
        self.engine_token = secrets.token_urlsafe(32)
        self.engine_url = f"http://127.0.0.1:{config.engine_port}"
        self.http = httpx.AsyncClient(
            timeout=httpx.Timeout(config.request_timeout, connect=5),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
            trust_env=False,
        )
        self.child: subprocess.Popen | None = None
        self.enabled = False
        self.closed = False
        self.version = -1
        self.version_changed = asyncio.Event()
        self.loan: Loan | None = None
        self.lock = asyncio.Lock()
        self.last_step = 0
        self.required_memory = 0
        self.total_preemptions = 0.0
        pynvml.nvmlInit()
        self.gpu = pynvml.nvmlDeviceGetHandleByIndex(config.gpu)
        self.initial_memory = self.memory().used

    def memory(self):
        return pynvml.nvmlDeviceGetMemoryInfo(self.gpu)

    def _check_control(self, request: Request) -> None:
        if not secrets.compare_digest(request.headers.get(AUTH_HEADER, ""), self.token):
            raise HTTPException(403)

    async def _engine(self, action: str, **body):
        response = await self.http.post(
            f"{self.engine_url}/aux_engine/{action}",
            headers={AUTH_HEADER: self.engine_token},
            json=body,
            timeout=25,
        )
        response.raise_for_status()
        return response.json()

    async def _preemptions(self) -> float | None:
        try:
            response = await self.http.get(f"{self.engine_url}/metrics", timeout=2)
            response.raise_for_status()
        except httpx.HTTPError:
            return None
        samples = [
            float(line.split()[1])
            for line in response.text.splitlines()
            if line.startswith(("vllm:num_preemptions_total{", "vllm:num_preemptions_total "))
        ]
        if not samples:
            return None
        total = sum(samples)
        increment = max(0.0, total - self.total_preemptions)
        self.total_preemptions = total
        return increment

    async def _wait_for_memory(self, limit: int) -> None:
        deadline = monotonic() + 10
        while self.memory().used > limit:
            if monotonic() >= deadline:
                raise RuntimeError(f"GPU {self.config.gpu} did not return to the expected memory usage")
            await asyncio.sleep(0.1)

    async def _stop_child(self, remap: bool = False) -> None:
        child = self.child
        if child is None:
            return
        if remap and child.poll() is None:
            try:
                await self._engine("remap")
            except (httpx.HTTPError, RuntimeError):
                self.logger.exception("Auxiliary vLLM could not remap memory during shutdown")
        for sig, timeout in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
            with suppress(ProcessLookupError):
                os.killpg(child.pid, sig)
            deadline = monotonic() + timeout
            while True:
                child.poll()
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    self.child = None
                    return
                if monotonic() >= deadline:
                    break
                await asyncio.sleep(0.1)
        if child.poll() is None:
            raise RuntimeError("Auxiliary vLLM process did not exit")
        # A reparented zombie can keep the group present after its CUDA resources are gone.
        self.child = None

    async def start(self) -> None:
        self.child = subprocess.Popen(
            ["inference", "@", str(self.config.engine_config)],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": str(self.config.gpu),
                ENGINE_TOKEN: self.engine_token,
                AUX_DIR: str(self.config.snapshot_dir),
            },
            start_new_session=True,
        )
        try:
            deadline = monotonic() + 600
            while self.child.poll() is None and monotonic() < deadline:
                try:
                    response = await self.http.get(f"{self.engine_url}/health", timeout=2)
                    if response.is_success:
                        break
                except httpx.TransportError:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("Auxiliary vLLM failed to become ready")
            awake_memory = self.memory().used
            await self._engine("sleep")
            await self._wait_for_memory(self.initial_memory + 3 * GIB)
            self.required_memory = awake_memory - self.memory().used
            if self.required_memory <= 0:
                raise RuntimeError("Auxiliary vLLM did not release memory during startup")
        except (httpx.HTTPError, RuntimeError):
            self.logger.exception("Auxiliary rollout startup failed; using dedicated inference")
            await self._stop_child()
            await self._wait_for_memory(self.initial_memory + 2 * GIB)
            return
        self.enabled = True
        self.logger.info(f"Auxiliary vLLM parked; wake requires {self.required_memory / GIB:.2f} GiB")

    async def _activate(self, loan: Loan) -> None:
        try:
            while self.version < loan.version and not loan.revoked:
                self.version_changed.clear()
                await self.version_changed.wait()
            if loan.revoked or self.version != loan.version:
                return
            if self.memory().free < self.required_memory + 3 * GIB:
                self.logger.warning(f"Skipping auxiliary rollout at step {loan.step}: insufficient GPU memory")
                return
            start = monotonic()
            loan.touched = True
            await self._engine("weights", version=loan.version)
            if loan.revoked:
                return
            await self._engine("kv")
            loan.wake_seconds = monotonic() - start
            if not loan.revoked and self.version == loan.version:
                if self.memory().free >= 3 * GIB:
                    loan.ready_at = monotonic()
                    loan.accepting = True
                else:
                    self.logger.warning(f"Auxiliary GPU free memory fell below 3 GiB at step {loan.step}")
        except (httpx.HTTPError, RuntimeError):
            loan.activation_failed = True
            self.logger.exception(f"Auxiliary wake failed at step {loan.step}")

    def set_version(self, version: int) -> None:
        if version >= self.version:
            self.version = version
            self.version_changed.set()

    async def offer(self, offer: Offer) -> dict:
        async with self.lock:
            if self.closed or not self.enabled:
                return {"enabled": False}
            if self.loan is not None:
                if (offer.step, offer.version) == (self.loan.step, self.loan.version):
                    return {"enabled": True}
                raise HTTPException(409, "An auxiliary GPU loan is already outstanding")
            if offer.step <= self.last_step or offer.version != offer.step - 1:
                raise HTTPException(409, "Invalid auxiliary GPU loan step or version")
            loan = Loan(offer.step, offer.version, self.memory().used)
            self.loan = loan
            loan.activation = asyncio.create_task(self._activate(loan))
            return {"enabled": True}

    async def reclaim(self, step: int) -> dict:
        async with self.lock:
            loan = self.loan
            if loan is None and (step == self.last_step or not self.enabled):
                return {"enabled": self.enabled}
            if loan is None or loan.step != step:
                raise HTTPException(409, "No matching auxiliary GPU loan")
            started = monotonic()
            loan.accepting = False
            loan.revoked = True
            if loan.ready_at is not None:
                loan.auxiliary_seconds = started - loan.ready_at
            self.version_changed.set()
            requests = list(loan.requests.items())
            if requests:
                await asyncio.wait([task for task, _ in requests], timeout=2)
            loan.aborting = True
            for task, _ in requests:
                if not task.done():
                    task.cancel()
            try:
                await asyncio.wait_for(loan.activation, timeout=25)
                if loan.touched:
                    await self._engine("sleep")
                await self._wait_for_memory(loan.baseline + 2 * GIB)
                if self.child is None or self.child.poll() is not None or loan.activation_failed:
                    raise RuntimeError("Auxiliary vLLM failed to serve the loan")
            except (httpx.HTTPError, RuntimeError, TimeoutError):
                self.logger.exception(f"Auxiliary recall failed at step {step}; stopping auxiliary vLLM")
                self.enabled = False
                await self._stop_child()
                await self._wait_for_memory(loan.baseline + 2 * GIB)
            if requests:
                await asyncio.wait_for(asyncio.gather(*(event.wait() for _, event in requests)), timeout=2)
            preemptions = await self._preemptions() if loan.touched and self.enabled else None
            self.loan = None
            self.last_step = step
            metrics = {
                "step": step,
                "version": loan.version,
                "wake_s": loan.wake_seconds,
                "reclaim_s": monotonic() - started,
                "auxiliary_s": loan.auxiliary_seconds,
                "requests": loan.offered,
                "completed": loan.completed,
                "retried": loan.retries,
                "kv_preemptions": preemptions,
                "enabled": self.enabled,
            }
            with self.config.metrics_path.open("a") as stream:
                stream.write(json.dumps(metrics) + "\n")
            return metrics

    async def _request(self, request: Request, target: str, body: bytes, headers: dict) -> httpx.Response:
        upstream = asyncio.create_task(self.http.post(target + GENERATE, content=body, headers=headers))
        disconnect = asyncio.create_task(request.receive())
        try:
            await asyncio.wait({upstream, disconnect}, return_when=asyncio.FIRST_COMPLETED)
            if disconnect.done() and disconnect.result()["type"] == "http.disconnect":
                raise HTTPException(499)
            return await upstream
        finally:
            disconnect.cancel()
            if not upstream.done():
                upstream.cancel()
            await asyncio.gather(upstream, disconnect, return_exceptions=True)

    async def generate(self, request: Request) -> Response:
        body = await request.body()
        headers = {
            key: value
            for key, value in request.headers.items()
            if key.lower() not in {"host", "content-length", "connection", "accept-encoding"}
        }
        loan = self.loan
        session = request.headers.get("x-session-id", "")
        bucket = int.from_bytes(hashlib.blake2s(session.encode(), digest_size=4).digest(), "big") / 2**32
        response = None
        if (
            loan is not None
            and loan.accepting
            and not self.closed
            and loan.version == self.version
            and len(loan.requests) < self.config.max_inflight
            and session
            and bucket < self.config.fraction
        ):
            task = asyncio.create_task(self._request(request, self.engine_url, body, headers))
            accounted = asyncio.Event()
            loan.requests[task] = accounted
            loan.offered += 1
            try:
                response = await task
                if loan.aborting or response.status_code >= 500:
                    response = None
                else:
                    loan.completed += int(response.is_success)
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling() or not loan.aborting:
                    raise
            except httpx.TransportError:
                pass
            finally:
                loan.requests.pop(task)
                loan.retries += int(response is None)
                accounted.set()
        if response is None:
            try:
                response = await self._request(request, self.config.primary_url, body, headers)
            except httpx.TransportError as error:
                raise HTTPException(502, f"Dedicated inference request failed: {error}") from error
        return Response(
            content=response.content, status_code=response.status_code, media_type=response.headers.get("content-type")
        )

    async def close(self, remap: bool = False) -> None:
        async with self.lock:
            if self.closed:
                return
            self.closed = True
            self.enabled = False
            loan = self.loan
            if loan is not None:
                loan.accepting = False
                loan.revoked = True
                loan.aborting = True
                for task in [loan.activation, *loan.requests]:
                    if task is not None:
                        task.cancel()
            await self._stop_child(remap=remap and loan is None)

    def app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_app):
            try:
                await self.start()
                yield
            finally:
                await self.close()
                await self.http.aclose()
                pynvml.nvmlShutdown()

        app = FastAPI(lifespan=lifespan)
        app.post(GENERATE)(self.generate)

        @app.get("/status")
        async def status(request: Request):
            self._check_control(request)
            return {"enabled": self.enabled}

        @app.post("/version/{version}")
        async def version(version: int, request: Request):
            self._check_control(request)
            self.set_version(version)

        @app.post("/offer")
        async def offer(value: Offer, request: Request):
            self._check_control(request)
            return await self.offer(value)

        @app.post("/reclaim/{step}")
        async def reclaim(step: int, request: Request):
            self._check_control(request)
            return await self.reclaim(step)

        @app.post("/shutdown")
        async def shutdown(request: Request):
            self._check_control(request)
            await self.close(remap=True)

        return app


def main() -> None:
    setup_logger("info")
    config = AuxiliaryRuntimeConfig.model_validate_json(Path(sys.argv[1]).read_text())
    service = AuxiliaryRollout(config)
    uvicorn.run(service.app(), host="127.0.0.1", port=config.port, access_log=False)


if __name__ == "__main__":
    main()
