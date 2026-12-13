"""Experiment profiles and validation."""

from dataclasses import dataclass
from pathlib import Path
import math
import tomllib

from .cuda import parse_devices


@dataclass(frozen=True)
class Settings:
    seed: int = 17
    devices: str = "auto"
    dtype: str = "float32"
    threads: int = 2
    rank: int = 32
    alpha: float = 32
    local_rank: int = 16
    local_alpha: float = 16
    targets: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    batch_size: int = 16
    max_context: int = 512
    new_steps: int = 40
    retain_steps: int = 10
    correction_steps: int = 24
    local_steps: int = 24
    correction_rounds: int = 5
    global_lr: float = 0.002
    local_lr: float = 0.002
    global_step: float = 1.0
    correction_step: float = 0.65
    conflict_strength: float = 2.0
    epsilon: float = 0.10
    new_target: float = 0.75
    selective_margin: float = 0.01
    local_comparison: bool = True

    def __post_init__(self):
        parse_devices(self.devices)
        for name in ("threads", "rank", "local_rank", "batch_size", "max_context",
                     "new_steps", "retain_steps", "correction_steps", "local_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.correction_rounds) is not int or self.correction_rounds < 0:
            raise ValueError("correction_rounds must be a nonnegative integer")
        for name in ("alpha", "local_alpha", "global_lr", "local_lr", "global_step", "correction_step"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("epsilon", "new_target", "selective_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not math.isfinite(self.conflict_strength) or self.conflict_strength < 0:
            raise ValueError("conflict_strength must be finite and nonnegative")
        if not self.targets or len(set(self.targets)) != len(self.targets) or "lm_head" in self.targets:
            raise ValueError("targets must be unique Qwen projection names")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("dtype must be float32, bfloat16 or float16")


@dataclass(frozen=True)
class ClientFiles:
    checkpoint: Path
    train: Path
    validation: Path


def read_config(path: Path):
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if unknown := config.keys() - {"experiment", "models", "clients"}:
        raise ValueError(f"unknown configuration sections: {sorted(unknown)}")
    values = config.get("experiment", {})
    if "device" in values:
        if "devices" in values:
            raise ValueError("device 和 devices 只能配置其中一项")
        values["devices"] = values.pop("device")
    if "targets" in values:
        values["targets"] = tuple(values["targets"])
    settings = Settings(**values)
    base = (path.parent / config["models"]["base"]).resolve()
    if set(config["clients"]) != set("ABCD"):
        raise ValueError("configure exactly four clients, A, B, C and D")
    clients = {}
    for name, entry in config["clients"].items():
        clients[name] = ClientFiles(**{key: (path.parent / value).resolve() for key, value in entry.items()})
        if clients[name].train == clients[name].validation:
            raise ValueError(f"task {name}: training and validation must be separate files")
    if len({client.checkpoint for client in clients.values()} | {base}) != 5:
        raise ValueError("base and four expert checkpoint directories must be distinct")
    return settings, base, clients
