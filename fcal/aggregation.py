"""LoRA-only messages and CAPB aggregation in effective weight space."""

import json
import math
import struct

import torch
from safetensors.torch import load, save

from .model import Factors


def adapter_bytes(factors: Factors) -> bytes:
    return save({
        f"{name}.{letter}": tensor.cpu().contiguous()
        for name, pair in factors.items()
        for letter, tensor in zip(("A", "B"), pair)
    })


def pack(metadata: dict, factors: Factors | None = None) -> bytes:
    header = json.dumps(metadata, allow_nan=False, separators=(",", ":")).encode()
    return struct.pack(">I", len(header)) + header + (adapter_bytes(factors) if factors else b"")


def unpack(packet: bytes) -> tuple[dict, Factors]:
    size, = struct.unpack(">I", packet[:4])
    if not 0 < size <= len(packet) - 4:
        raise ValueError("invalid message header length")
    metadata = json.loads(packet[4:4 + size])
    data = load(packet[4 + size:]) if 4 + size < len(packet) else {}
    names = {key.rsplit(".", 1)[0] for key in data}
    if data.keys() != {f"{name}.{letter}" for name in names for letter in ("A", "B")}:
        raise ValueError("a model message must contain only matching LoRA A/B pairs")
    return metadata, {name: (data[f"{name}.A"], data[f"{name}.B"]) for name in names}


def difference(pair, parent, scale):
    a, b = pair
    a0, b0 = parent
    return torch.cat((b, -b0), dim=1) * scale, torch.cat((a, a0), dim=0)


def inner(left, right) -> float:
    lb, la = left
    rb, ra = right
    return ((lb.T @ rb) * (la @ ra.T)).sum().item()


def quality(metadata: dict) -> float:
    before, after = metadata["before"]["success"], metadata["after"]["success"]
    loss = max(0.0, metadata["opd_loss"])
    return (math.sqrt(metadata["effective_tokens"]) *
            (0.05 + after + max(0.0, after - before)) / (1.0 + loss))


def check_update(parent: Factors, factors: Factors):
    if parent.keys() != factors.keys():
        raise ValueError("client adapter has different target names")
    for name, pair in factors.items():
        for tensor, previous in zip(pair, parent[name]):
            if tensor.shape != previous.shape or tensor.dtype != previous.dtype:
                raise ValueError(f"invalid client adapter tensor for {name}")


def compress(left, right, rank: int, scale: float):
    """SVD of a product using a QR-reduced core, without building a dense weight."""
    ql, rl = torch.linalg.qr(left, mode="reduced")
    qr, rr = torch.linalg.qr(right.T, mode="reduced")
    u, singular, vh = torch.linalg.svd(rl @ rr.T, full_matrices=False)
    root = (singular[:rank] / scale).sqrt()
    a = (root[:, None] * (vh[:rank] @ qr.T)).contiguous()
    b = ((ql @ u[:, :rank]) * root).contiguous()
    return a, b


def aggregate(parent: Factors, messages: list[tuple[dict, Factors]], *,
              version: int, rank: int, scale: float, strength: float, step: float,
              device: str | torch.device):
    if not messages:
        raise ValueError("aggregation requires at least one client")
    weights = {}
    for metadata, factors in messages:
        task = metadata["task"]
        if task in weights or metadata["parent_version"] != version:
            raise ValueError(f"duplicate or stale upload from task {task} at version {version}")
        check_update(parent, factors)
        weights[task] = quality(metadata)
    total = sum(weights.values())
    if not math.isfinite(total) or total <= 0:
        raise ValueError("invalid or empty behavior quality weights")
    weights = {task: weight / total for task, weight in weights.items()}

    alpha = list(weights.values())

    def aggregate_layer(name):
        a0, b0 = (factor.to(device) for factor in parent[name])
        deltas = []
        # Keep wire payloads on the host and transfer one target layer at a time.
        for _, factors in messages:
            a, b = factors[name]
            a, b = a.to(device), b.to(device)
            if not (torch.isfinite(a).all() & torch.isfinite(b).all()).item():
                raise ValueError(f"invalid client adapter tensor for {name}")
            deltas.append(difference((a, b), (a0, b0), scale))
        norms = [math.sqrt(max(0.0, inner(delta, delta))) for delta in deltas]
        count = len(deltas)
        conflicts = [[0.0] * count for _ in range(count)]
        for i in range(count):
            for j in range(i):
                denom = norms[i] * norms[j]
                value = min(1.0, max(0.0, -inner(deltas[i], deltas[j]) / denom)) if denom > 1e-15 else 0.0
                conflicts[i][j] = conflicts[j][i] = value
        budgets = [
            1.0 / (1.0 + strength * sum(weight * conflict for weight, conflict in zip(alpha, row)))
            for row in conflicts
        ]
        coefficients = [w * budget for w, budget in zip(alpha, budgets)]
        left = torch.cat([b0 * scale] + [
            step * coefficient * delta[0] for coefficient, delta in zip(coefficients, deltas)
        ], dim=1)
        right = torch.cat([a0] + [delta[1] for delta in deltas], dim=0)
        a, b = compress(left, right, rank, scale)
        # Keep a trainable basis for components with exactly zero effective weight.
        zero_rows = a.square().sum(dim=1) == 0
        a[zero_rows] = a0[zero_rows]
        return (a.cpu(), b.cpu()), {
            "device": str(device),
            "budgets": dict(zip(weights, budgets)),
            "harmful_conflict": sum(
                2 * alpha[i] * alpha[j] * conflicts[i][j] for i in range(count) for j in range(i)
            ),
            "budgeted_harmful_conflict": sum(
                2 * coefficients[i] * coefficients[j] * conflicts[i][j]
                for i in range(count) for j in range(i)
            ),
        }
    result, diagnostics = {}, {}
    for name in parent:
        result[name], diagnostics[name] = aggregate_layer(name)
    return result, {"weights": weights, "tensors": diagnostics}
