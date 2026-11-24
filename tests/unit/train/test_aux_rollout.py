import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from prime_rl.trainer.rl.aux_rollout import TrainerStorage


class TiedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(64, 32, device="cuda", dtype=torch.bfloat16)
        self.head = nn.Linear(32, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        self.head.weight = self.embedding.weight
        self.register_buffer("scale", torch.tensor(0.75, device="cuda", dtype=torch.bfloat16))

    def forward(self, x):
        return self.head(self.embedding(x) * self.scale)


@pytest.mark.gpu
def test_round_trip_preserves_fsdp2_shared_weights_and_optimizer(tmp_path):
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cuda", (1,))

        def build():
            torch.manual_seed(7)
            model = fully_shard(TiedModel(), mesh=mesh)
            return model, torch.optim.AdamW(model.parameters(), lr=0.01, fused=True)

        def update(model, optimizer, inputs):
            loss = model(inputs).float().square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            return loss.detach()

        def local(value):
            return value.to_local() if isinstance(value, DTensor) else value

        reference, reference_optimizer = build()
        candidate, candidate_optimizer = build()
        parking = TrainerStorage(candidate, candidate_optimizer)
        inputs = torch.arange(64, device="cuda").view(2, 32)
        for _ in range(3):
            parameter = candidate.embedding.weight
            storage = local(parameter).untyped_storage()
            parking.park()
            assert storage.nbytes() == 0
            parking.restore()
            assert candidate.embedding.weight is parameter is candidate.head.weight
            torch.testing.assert_close(
                update(reference, reference_optimizer, inputs),
                update(candidate, candidate_optimizer, inputs),
                rtol=0,
                atol=0,
            )
            for expected, actual in zip(reference.parameters(), candidate.parameters(), strict=True):
                torch.testing.assert_close(local(expected), local(actual), rtol=0, atol=0)
                for key, value in reference_optimizer.state[expected].items():
                    torch.testing.assert_close(
                        local(value), local(candidate_optimizer.state[actual][key]), rtol=0, atol=0
                    )
    finally:
        dist.destroy_process_group()
