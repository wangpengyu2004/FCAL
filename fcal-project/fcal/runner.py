"""Run the same FCAL rounds on the DDP ranks, with rank zero owning artifacts."""

from dataclasses import replace

import torch
import torch.distributed as dist

from .demo import prepare_demo
from .distributed import Distributed
from .experiment import Client, Server, perform_experiment, write_json
from .model import Adapter, AdapterSpec, load_backbone, tokenizer_at
from .tasks import Task, read_split


def build_clients(base_path, data, settings, root, group):
    dtype = getattr(torch, settings.dtype)
    base = load_backbone(base_path, "cpu", dtype)
    tokenizer = tokenizer_at(base_path)
    if max(tokenizer.get_vocab().values()) >= base.config.vocab_size:
        raise ValueError("the tokenizer contains IDs outside the Qwen vocabulary")
    max_context = min(settings.max_context, base.config.max_position_embeddings)
    clients = {}
    for name, entry in data.items():
        if isinstance(entry, tuple):
            checkpoint, task = entry
        else:
            checkpoint = entry.checkpoint
            task = Task(name, read_split(entry.train, tokenizer, max_context),
                        read_split(entry.validation, tokenizer, max_context))
        clients[name] = Client(task, checkpoint, base_path, tokenizer, base, settings,
                               root / "clients" / name, group)
    initial = None
    if group.is_main:
        spec = AdapterSpec(settings.rank, settings.alpha, settings.targets)
        initial = Adapter(base.to(group.device), spec, trainable=False).dump()
    return clients, group.share(initial)


def run_experiment(group, root, settings, base_path, data, stages, capacity_mode):
    if base_path is None:
        base_path, data = prepare_demo(root, settings.seed, settings.batch_size, group)

    if capacity_mode:
        capacity = {}
        for rank in (32, 64, 128):
            profile = replace(settings, rank=rank, alpha=settings.alpha / settings.rank * rank)
            capacity[str(rank)] = {}
            for name, participants in (("single", "A"), ("dual", "AB")):
                torch.random.default_generator.manual_seed(settings.seed)
                torch.cuda.manual_seed(settings.seed)
                target = root / f"rank-{rank}-{name}"
                active_data = {task: data[task] for task in participants}
                clients, initial = build_clients(base_path, active_data, profile, target, group)
                server = Server(initial, profile, target / "server", group)
                result = perform_experiment(server, clients, target, [participants], enhance=False)
                capacity[str(rank)][name] = {
                    "status": result["status"], "scores": result["stages"][0]["rounds"][-1]["scores"],
                    "correction_rounds": result["stages"][0]["correction_rounds"],
                    "communication_bytes": result["communication_bytes"],
                }
        if group.is_main:
            write_json(root / "capacity.json", capacity)
        return

    clients, initial = build_clients(base_path, data, settings, root, group)
    server = Server(initial, settings, root / "server", group)
    result = perform_experiment(server, clients, root, ["AB", "ABC", "ABCD"][:stages], enhance=True)
    if group.is_main:
        print(f"实验状态 {result['status']} · 报告 {root / 'report.json'}", flush=True)


def worker(rank, devices, root, settings, base_path, data, stages, capacity_mode):
    group = Distributed(torch.device(devices[rank]), rank, len(devices))
    torch.cuda.set_device(group.device)
    torch.set_num_threads(settings.threads)
    torch.random.default_generator.manual_seed(settings.seed)
    torch.cuda.manual_seed(settings.seed)
    store = dist.FileStore(str(root / ".ddp-rendezvous"), group.world_size)
    dist.init_process_group(
        "nccl", store=store, rank=group.rank, world_size=group.world_size, device_id=group.device,
    )
    try:
        run_experiment(group, root, settings, base_path, data, stages, capacity_mode)
    finally:
        dist.destroy_process_group()
