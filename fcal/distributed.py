"""Worker context for single-node DDP."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


@dataclass(frozen=True)
class Distributed:
    device: torch.device
    rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def shard(self, data):
        return data[self.rank::self.world_size]

    def sums(self, *values):
        if self.world_size == 1:
            return values
        tensor = torch.tensor(values, device=self.device, dtype=torch.float64)
        dist.all_reduce(tensor)
        return tensor.tolist()

    def share(self, value):
        if self.world_size == 1:
            return value
        payload = [value]
        dist.broadcast_object_list(payload, src=0, device=self.device)
        return payload[0]

    def wrap(self, module, *, synchronize: bool):
        return DistributedDataParallel(
            module,
            device_ids=[self.device.index] if self.device.type == "cuda" else None,
            broadcast_buffers=False,
            init_sync=synchronize,
        )
