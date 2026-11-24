"""Trainer-side state parking and versioned auxiliary rollout snapshots."""

import os
import shutil
from pathlib import Path
from time import perf_counter

import httpx
import torch
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from torch.optim import AdamW
from torch.utils._pytree import tree_leaves

from prime_rl.inference.aux_rollout import AUTH_HEADER, AUX_DIR, AUX_RESIDENCY, AUX_TOKEN, AUX_URL
from prime_rl.utils.weights import convert_state_dict_to_hf, gather_weights_parallel, save_state_dict_parallel


def storage_bytes(storage, size: int) -> torch.Tensor:
    return torch.empty(0, dtype=torch.uint8, device=storage.device).set_(storage, 0, (size,), (1,))


class TrainerStorage:
    """Park unique CUDA storages while retaining FSDP2's tensors and optimizer references."""

    def __init__(self, model: nn.Module, optimizer: AdamW):
        self.model = model
        self.optimizer = optimizer
        self.host: list[torch.Tensor] = []
        self.parked: list[tuple[torch.UntypedStorage, int]] = []

    @torch.no_grad()
    def park(self) -> None:
        if self.parked:
            raise RuntimeError("Trainer tensors are already parked")
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        if any(p.grad is not None for p in self.model.parameters()):
            raise RuntimeError("Auxiliary rollout requires training gradients to be released before parking")
        tensors = [*self.model.parameters(), *self.model.buffers(), *tree_leaves(self.optimizer.state)]
        unique = {}
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                continue
            if isinstance(tensor, DTensor):
                tensor = tensor.to_local()
            storage = tensor.untyped_storage()
            if storage.nbytes():
                if not storage.resizable():
                    raise RuntimeError("Auxiliary rollout cannot park a non-resizable CUDA storage")
                unique[storage.data_ptr()] = (storage, storage.nbytes())
        storages = list(unique.values())
        if [buf.numel() for buf in self.host] != [size for _, size in storages]:
            self.host = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _, size in storages]
        torch.cuda.synchronize()
        for (storage, size), host in zip(storages, self.host, strict=True):
            host.copy_(storage_bytes(storage, size), non_blocking=True)
        torch.cuda.synchronize()
        self.parked = storages
        for storage, _ in storages:
            storage.resize_(0)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def restore(self) -> None:
        for (storage, size), host in zip(self.parked, self.host, strict=True):
            storage.resize_(size)
            storage_bytes(storage, size).copy_(host, non_blocking=True)
        torch.cuda.synchronize()
        self.parked = []


class AuxiliaryTrainer:
    def __init__(self, model: nn.Module, optimizer):
        self.model = model
        self.directory = Path(os.environ[AUX_DIR])
        self.http = httpx.Client(
            base_url=os.environ[AUX_URL],
            headers={AUTH_HEADER: os.environ[AUX_TOKEN]},
            timeout=httpx.Timeout(80, connect=2),
            trust_env=False,
        )
        self.enabled = True
        self.offered = False
        self.storage = None
        if os.environ[AUX_RESIDENCY] == "cpu":
            if not isinstance(optimizer, AdamW):
                raise ValueError("Auxiliary rollout CPU parking expects a native AdamW optimizer")
            self.storage = TrainerStorage(model, optimizer)

    def _publish(self, version: int) -> None:
        staging = self.directory / f".step_{version}"
        ready = self.directory / f"step_{version}"
        state = convert_state_dict_to_hf(self.model, gather_weights_parallel(self.model))
        save_state_dict_parallel(state, staging)
        staging.rename(ready)
        for path in self.directory.glob("step_*"):
            if int(path.name.removeprefix("step_")) < version - 1:
                shutil.rmtree(path)

    def offer(self, step: int) -> dict[str, float]:
        if not self.enabled:
            return {}
        version = step - 1
        start = perf_counter()
        self._publish(version)
        snapshot = perf_counter() - start
        start = perf_counter()
        if self.storage is not None:
            self.storage.park()
        else:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        park = perf_counter() - start
        self.offered = True
        try:
            response = self.http.post("/offer", json={"step": step, "version": version})
            response.raise_for_status()
        except httpx.HTTPError:
            self.reclaim(step)
            raise
        self.enabled = response.json()["enabled"]
        self.offered = self.enabled
        if not self.enabled and self.storage is not None:
            self.storage.restore()
        return {"time/aux_snapshot": snapshot, "time/aux_trainer_park": park}

    def reclaim(self, step: int) -> dict[str, float]:
        if not self.offered:
            return {}
        start = perf_counter()
        response = self.http.post(f"/reclaim/{step}")
        response.raise_for_status()
        result = response.json()
        reclaim = perf_counter() - start
        self.enabled = result["enabled"]
        self.offered = False
        start = perf_counter()
        if self.storage is not None:
            self.storage.restore()
        metrics = {
            "time/aux_reclaim": reclaim,
            "time/aux_trainer_restore": perf_counter() - start,
            "aux/enabled": float(self.enabled),
        }
        for key in ("wake_s", "auxiliary_s", "requests", "completed", "retried"):
            if key in result:
                metrics[f"aux/{key}"] = float(result[key])
        return metrics

    def close(self) -> None:
        self.http.close()
