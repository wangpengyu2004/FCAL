"""CUDA checks for dependency installation and experiment startup."""

import ctypes
import re
import sys


def check_driver():
    # This check also works before CUDA-enabled PyTorch is installed.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as error:
        raise RuntimeError("无法加载 NVIDIA CUDA 驱动库 libcuda.so.1") from error
    count = ctypes.c_int()
    status = driver.cuInit(0)
    if status == 0:
        status = driver.cuDeviceGetCount(ctypes.byref(count))
    if status != 0 or count.value == 0:
        raise RuntimeError(f"NVIDIA CUDA 驱动未提供可用 GPU（CUDA 驱动状态码 {status}）")


def parse_devices(selection: str) -> tuple[int, ...] | None:
    if selection == "auto":
        return None
    if selection == "cuda":  # Legacy single-device configuration.
        return (0,)
    if not isinstance(selection, str):
        raise ValueError("显卡列表必须是 auto 或逗号分隔的 GPU 编号，如 0,2")
    labels = [label.strip().removeprefix("cuda:") for label in selection.split(",")]
    if any(not re.fullmatch(r"0|[1-9][0-9]*", label) for label in labels):
        raise ValueError("显卡列表必须是 auto 或逗号分隔的 GPU 编号，如 0,2")
    indices = tuple(int(label) for label in labels)
    if len(set(indices)) != len(indices):
        raise ValueError("显卡列表含有重复编号")
    return indices


def probe_device(name: str, dtype: str) -> str:
    import torch

    device = torch.device(name)
    with torch.cuda.device(device):
        if dtype == "bfloat16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("不支持原生 bfloat16，请调整 dtype")
        probe = torch.ones((2, 2), device=device, dtype=getattr(torch, dtype))
        (probe @ probe).sum().item()
        return torch.cuda.get_device_name(device)


def select_devices(selection: str, dtype: str) -> tuple[dict[str, str], dict[str, str]]:
    import torch

    requested = parse_devices(selection)
    if torch.version.cuda is None:
        raise RuntimeError("当前 PyTorch 缺少 CUDA 支持，请使用 run.sh 安装 CUDA 版 PyTorch")
    torch.cuda.init()
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("当前进程没有可见的 CUDA GPU")
    selected, skipped = {}, {}
    for index in requested if requested is not None else range(count):
        name = f"cuda:{index}"
        if index >= count:
            raise ValueError(f"CUDA 设备 {name} 不可用，可见 GPU 数量为 {count}")
        try:
            selected[name] = probe_device(name, dtype)
        except (RuntimeError, ValueError) as error:
            if requested is not None:
                raise RuntimeError(f"指定的 CUDA 设备 {name} 不可用：{error}") from error
            skipped[name] = str(error)
    if not selected:
        details = "; ".join(f"{name}: {reason}" for name, reason in skipped.items())
        raise RuntimeError(f"没有通过 CUDA 检查的 GPU：{details}")
    return selected, skipped


if __name__ == "__main__":
    try:
        check_driver()
    except RuntimeError as error:
        print(f"FCAL 启动失败：{error}。实验需要可用的 CUDA GPU。", file=sys.stderr)
        sys.exit(1)
