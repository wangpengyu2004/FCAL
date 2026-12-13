"""Command line for the FCAL experiment."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import sys

from .config import Settings, read_config
from .cuda import select_devices


PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="FCAL 分阶段联邦持续学习实验（单机 CUDA DDP）")
    parser.add_argument("--config", type=Path, help="使用本地 Qwen checkpoint 和私有任务的 TOML 配置")
    parser.add_argument("--devices", "--gpus", help="GPU 编号列表，如 0,2。默认 auto，使用所有通过检查的可见 GPU")
    parser.add_argument("--output", type=Path, help="新建此目录并写入实验产物")
    parser.add_argument("--stages", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--rank", type=int, help="覆盖 Global LoRA rank，保持 alpha/rank 缩放")
    parser.add_argument("--seed", type=int, help="覆盖随机种子")
    parser.add_argument("--capacity", action="store_true", help="运行 rank 32/64/128 的单专家和双专家预实验")
    args = parser.parse_args()

    root = (args.output or (PROJECT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))).resolve()
    if args.capacity and (args.rank is not None or args.stages != 3):
        parser.error("--capacity 与 --rank 或 --stages 的覆盖选项不能同时使用")
    if root.exists():
        parser.error(f"输出目录已存在，请使用新路径：{root}")

    import torch
    import torch.multiprocessing as mp

    try:
        base_path, data = None, None
        if args.config:
            settings, base_path, data = read_config(args.config.resolve())
        else:
            settings = Settings()
        if args.rank is not None:
            settings = replace(settings, rank=args.rank, alpha=settings.alpha / settings.rank * args.rank)
        if args.seed is not None:
            settings = replace(settings, seed=args.seed)
        if args.devices is not None:
            settings = replace(settings, devices=args.devices)
        selected, skipped = select_devices(settings.devices, settings.dtype)
        devices = tuple(selected)
        if not torch.distributed.is_nccl_available():
            raise RuntimeError("当前 PyTorch 缺少 NCCL 支持，FCAL 需要 CUDA DDP")
        root.mkdir(parents=True)
        gpu_summary = ", ".join(f"{device} ({name})" for device, name in selected.items())
        print(f"CUDA 设备 {gpu_summary} · DDP {len(devices)} 个进程 · PyTorch CUDA {torch.version.cuda}", flush=True)
        for name, reason in skipped.items():
            print(f"跳过 CUDA 设备 {name}：{reason}", file=sys.stderr, flush=True)
        print(f"实验目录 {root}", flush=True)

        from .experiment import write_json
        from .runner import worker

        write_json(root / "settings.json", {
            "profile": "local_checkpoint" if args.config else "synthetic_qwen2",
            "base_checkpoint": str(base_path or root / "server" / "base"),
            "stages": args.stages, "experiment": asdict(settings),
            "gpu": {"devices": selected, "skipped": skipped, "pytorch_cuda": torch.version.cuda},
            "ddp": {"backend": "nccl", "world_size": len(devices), "rank_devices": devices,
                    "batch_size_per_gpu": settings.batch_size,
                    "batch_size_global": settings.batch_size * len(devices)},
        })
        mp.spawn(worker, args=(devices, root, settings, base_path, data, args.stages, args.capacity),
                 nprocs=len(devices))
        if args.capacity:
            return 0
        report = json.loads((root / "report.json").read_text(encoding="utf-8"))
        return 0 if report["status"] == "completed" else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, mp.ProcessRaisedException,
            mp.ProcessExitedException) as error:
        print(f"FCAL 运行失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
