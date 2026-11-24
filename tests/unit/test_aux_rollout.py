import asyncio
from types import SimpleNamespace

import httpx
import pytest

from prime_rl.inference import aux_rollout


@pytest.mark.asyncio
async def test_reclaim_retries_inflight_generation_once(tmp_path, monkeypatch):
    monkeypatch.setenv(aux_rollout.AUX_TOKEN, "test-control-token")
    monkeypatch.setattr(aux_rollout.pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(aux_rollout.pynvml, "nvmlDeviceGetHandleByIndex", lambda _: None)
    monkeypatch.setattr(
        aux_rollout.pynvml, "nvmlDeviceGetMemoryInfo", lambda _: SimpleNamespace(used=0, free=90 * aux_rollout.GIB)
    )
    config = aux_rollout.AuxiliaryRuntimeConfig(
        port=9000,
        engine_port=9001,
        gpu=0,
        engine_config=tmp_path / "engine.json",
        snapshot_dir=tmp_path,
        primary_url="http://primary:8000",
        max_inflight=1,
        fraction=1,
        trainer_residency="gpu",
        metrics_path=tmp_path / "loans.jsonl",
        request_timeout=10,
    )
    service = aux_rollout.AuxiliaryRollout(config)
    await service.http.aclose()
    waiting = asyncio.Event()
    calls = []

    async def upstream(request):
        calls.append((request.url.host, request.url.path, request.content))
        if request.url.path == aux_rollout.GENERATE and request.url.host == "127.0.0.1":
            waiting.set()
            await asyncio.Future()
        return httpx.Response(200, json={"from": request.url.host})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as backend:
        service.http = backend
        service.enabled = True
        service.child = SimpleNamespace(poll=lambda: None)
        service.set_version(0)
        await service.offer(aux_rollout.Offer(step=1, version=0))
        await service.loan.activation
        assert service.loan.accepting
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=service.app()), base_url="http://coordinator"
        ) as client:
            request = asyncio.create_task(
                client.post(aux_rollout.GENERATE, content=b'{"prompt_token_ids":[1]}', headers={"x-session-id": "s"})
            )
            await asyncio.wait_for(waiting.wait(), 3)
            result = await service.reclaim(1)
            response = await request
        assert response.json() == {"from": "primary"}
    assert result["retried"] == 1
    assert result["completed"] == 0
    assert [host for host, path, _ in calls if path == aux_rollout.GENERATE] == ["127.0.0.1", "primary"]
    assert [body for _, path, body in calls if path == aux_rollout.GENERATE] == [b'{"prompt_token_ids":[1]}'] * 2
