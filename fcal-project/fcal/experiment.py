"""FCAL clients, server and the 2 → 3 → 4 experiment coordinator."""

from dataclasses import asdict
import csv
import json
from pathlib import Path

import torch

from .aggregation import adapter_bytes, aggregate, difference, inner, pack, unpack
from .config import Settings
from .learning import evaluate, fit_adapter
from .model import Adapter, AdapterSpec, check_expert, load_backbone
from .tasks import Task


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


class Client:
    def __init__(self, task: Task, expert: Path, base: Path, tokenizer, base_model,
                 settings: Settings, storage: Path, group):
        self.task = task
        self.expert_path, self.base_path = expert, base
        self.settings, self.storage = settings, storage
        self.group = group
        self.global_spec = AdapterSpec(settings.rank, settings.alpha, settings.targets)
        self.local_spec = AdapterSpec(settings.local_rank, settings.local_alpha, settings.targets)
        self.dtype = getattr(torch, settings.dtype)
        self.local_factors = None
        storage.mkdir(parents=True, exist_ok=True)
        model = self.load(expert, device="cpu")
        check_expert(base_model, model, tokenizer, expert)

    def load(self, path: Path, device: str | torch.device):
        return load_backbone(path, device, self.dtype)

    def global_adapter(self, packet: bytes, trainable: bool, device: torch.device):
        metadata, factors = unpack(packet)
        if metadata["kind"] != "global":
            raise ValueError("client expected a Global LoRA download")
        adapter = Adapter(self.load(self.base_path, device), self.global_spec, trainable=trainable)
        adapter.load(factors)
        return metadata["version"], adapter

    def validate(self, packet: bytes) -> bytes:
        version, downloaded = self.global_adapter(packet, trainable=False, device=self.group.device)
        score = evaluate(downloaded.model, self.task.validation, self.settings.batch_size, self.group)
        return pack({"kind": "validation", "task": self.task.name, "version": version, "score": asdict(score)})

    def upload(self, packet: bytes, steps: int, role: str) -> bytes:
        device = self.group.device
        version, student = self.global_adapter(packet, trainable=True, device=device)
        parent = student.dump(device=device) if self.group.is_main else None
        expert = self.load(self.expert_path, device).requires_grad_(False)
        batch_size = self.settings.batch_size
        before = evaluate(student.model, self.task.validation, batch_size, self.group)
        train_stats = fit_adapter(
            student, expert, self.task.train, steps=steps, batch_size=batch_size,
            lr=self.settings.global_lr, seed=self.seed(version), group=self.group,
        )
        after = evaluate(student.model, self.task.validation, batch_size, self.group)
        if not self.group.is_main:
            return b""
        factors = student.dump(device=device)
        norm_squared = 0.0
        for name, pair in factors.items():
            delta = difference(pair, parent[name], self.global_spec.scale)
            norm_squared += max(0.0, inner(delta, delta))
        return pack({
            "kind": "update", "task": self.task.name, "role": role, "parent_version": version,
            "before": asdict(before), "after": asdict(after),
            "opd_loss": train_stats.loss,
            "effective_trajectories": train_stats.trajectories,
            "effective_tokens": train_stats.tokens, "update_norm": norm_squared ** 0.5,
        }, factors)

    def seed(self, version: int) -> int:
        return self.settings.seed + 1_003 * version + ord(self.task.name)

    def enhance(self, packet: bytes, stage: int):
        device = self.group.device
        version, teacher = self.global_adapter(packet, trainable=False, device=device)
        student = Adapter(self.load(self.expert_path, device), self.local_spec, trainable=True)
        if self.local_factors is not None:
            student.load(self.local_factors)
        start = self.group.share(student.dump() if self.group.is_main else None)
        student.load(start)
        batch_size = self.settings.batch_size
        before = evaluate(student.model, self.task.validation, batch_size, self.group)
        args = dict(steps=self.settings.local_steps, batch_size=batch_size,
                    lr=self.settings.local_lr, seed=self.seed(version) + 10_000, group=self.group)
        stats = fit_adapter(student, teacher.model, self.task.train,
                            selective_margin=self.settings.selective_margin, **args)
        after = evaluate(student.model, self.task.validation, batch_size, self.group)
        accepted = after.success > before.success and after.reward >= before.reward
        if accepted and self.group.is_main:
            self.local_factors = student.dump()
            (self.storage / f"local-stage-{stage}.safetensors").write_bytes(adapter_bytes(self.local_factors))
        result = {"stage": stage, "teacher_version": version, "ddp_world_size": self.group.world_size,
                  "before": asdict(before),
                  "candidate": asdict(after), "deployed": asdict(after if accepted else before),
                  "accepted": accepted, "selective_opd": asdict(stats)}
        if self.settings.local_comparison:
            student.load(start)
            control_stats = fit_adapter(student, None, self.task.train, **args)
            control = evaluate(student.model, self.task.validation, batch_size, self.group)
            result["control"] = {"candidate": asdict(control), "training": asdict(control_stats)}
        if self.group.is_main:
            write_json(self.storage / f"local-stage-{stage}.json", result)
        return result


class Server:
    def __init__(self, initial, settings: Settings, directory: Path, group):
        self.settings = settings
        self.group = group
        self.storage = directory
        self.storage.mkdir(parents=True, exist_ok=True)
        self.version = 0
        self.candidate_version = 0
        self.factors = initial
        self.baseline = {}
        self.best_success = {}
        self.bytes = {
            "download": 0, "update_upload": 0, "validation_upload": 0,
            "adaptation_download": 0,
        }
        self.spec = AdapterSpec(settings.rank, settings.alpha, settings.targets)
        if self.group.is_main:
            self.save("initial", 0, initial)

    def save(self, name, version, factors):
        (self.storage / f"{name}.safetensors").write_bytes(adapter_bytes(factors))
        write_json(self.storage / f"{name}.json", {
            "version": version, "rank": self.spec.rank, "alpha": self.spec.alpha,
            "targets": self.spec.targets,
        })

    def download(self, version, factors, recipients, channel="download"):
        packet = pack({"kind": "global", "version": version}, factors)
        self.bytes[channel] += len(packet) * recipients
        return packet

    def updates(self, clients, packet, steps, roles):
        messages = []
        for name, role in roles.items():
            payload = clients[name].upload(packet, steps[role], role)
            if not self.group.is_main:
                continue
            self.bytes["update_upload"] += len(payload)
            metadata, factors = unpack(payload)
            if metadata["kind"] != "update" or metadata["task"] != name or metadata["role"] != role:
                raise ValueError("invalid update client or role")
            messages.append((metadata, factors))
        return messages

    def verify(self, clients, packet, version):
        scores = {}
        for name, client in clients.items():
            response = client.validate(packet)
            self.bytes["validation_upload"] += len(response)
            feedback, factors = unpack(response)
            if (factors or feedback["kind"] != "validation" or feedback["task"] != name
                    or feedback["version"] != version):
                raise ValueError("invalid or stale validation feedback")
            scores[name] = feedback["score"]
        return scores

    def stage(self, number: int, clients: dict[str, Client]):
        started = self.bytes.copy()
        settings = self.settings
        settings_steps = {"new": settings.new_steps, "retention": settings.retain_steps,
                          "correction": settings.correction_steps}
        roles = {name: "retention" if name in self.baseline else "new" for name in clients}
        thresholds = {name: max(0.0, self.baseline[name]["success"] - settings.epsilon)
                      if name in self.baseline else settings.new_target for name in clients}
        parent = self.factors
        parent_version = self.version
        packet = self.download(parent_version, parent, len(clients))
        rounds = []
        for attempt in range(settings.correction_rounds + 1):
            messages = self.updates(clients, packet, settings_steps, roles)
            self.candidate_version += 1
            candidate_version = self.candidate_version
            aggregated = None
            if self.group.is_main:
                aggregated = aggregate(
                    parent, messages, version=parent_version, rank=self.spec.rank, scale=self.spec.scale,
                    strength=settings.conflict_strength,
                    step=settings.global_step if attempt == 0 else settings.correction_step,
                    device=self.group.device,
                )
            candidate, diagnostics = self.group.share(aggregated)
            evaluation_packet = self.download(candidate_version, candidate, len(clients))
            scores = self.verify(clients, evaluation_packet, candidate_version)
            failed = [name for name in clients if scores[name]["success"] + 1e-12 < thresholds[name]]
            rounds.append({
                "attempt": attempt, "parent_version": parent_version, "version": candidate_version,
                "updates": [metadata for metadata, _ in messages],
                "ddp_world_size": self.group.world_size,
                "aggregation": diagnostics, "scores": scores, "failed": failed,
            })
            summary = ", ".join(f"{name}={scores[name]['success']:.1%}" for name in clients)
            if self.group.is_main:
                print(f"阶段 {number} · 候选 v{candidate_version} · {summary}"
                      + (f" · 待修正 {','.join(failed)}" if failed else " · 验收通过"), flush=True)
            if not failed or attempt == settings.correction_rounds:
                break
            parent, parent_version = candidate, candidate_version
            roles = dict.fromkeys(failed, "correction")
            packet = evaluation_packet

        accepted = not failed
        outcome = {
            name: {
                "role": "historical" if name in self.baseline else "new",
                "previous_success": self.baseline[name]["success"] if name in self.baseline else None,
                "candidate_success": scores[name]["success"],
                "forgetting_from_best": max(0.0, self.best_success[name] - scores[name]["success"])
                if name in self.best_success else None,
            }
            for name in clients
        }
        if accepted:
            self.version = candidate_version
            self.factors = candidate
            self.baseline = scores
            for name, score in scores.items():
                self.best_success[name] = max(self.best_success.get(name, 0.0), score["success"])
            if self.group.is_main:
                self.save(f"stage-{number}", candidate_version, candidate)
        result = {
            "stage": number, "accepted": accepted, "deployed_version": self.version,
            "thresholds": thresholds, "rounds": rounds, "task_outcomes": outcome,
            "correction_rounds": len(rounds) - 1, "deployed_scores": self.baseline.copy(),
            "traffic_bytes": {key: self.bytes[key] - started[key] for key in started},
        }
        return result


def perform_experiment(server: Server, clients: dict[str, Client], root: Path, participation,
                       *, enhance: bool):
    results = {"stages": [], "local": {}, "status": "running"}
    for number, names in enumerate(participation, 1):
        active = {name: clients[name] for name in names}
        stage = server.stage(number, active)
        results["stages"].append(stage)
        if stage["accepted"] and enhance:
            packet = server.download(server.version, server.factors, len(active), "adaptation_download")
            stage["traffic_bytes"]["adaptation_download"] = len(packet) * len(active)
            for name, client in active.items():
                result = client.enhance(packet, number)
                results["local"].setdefault(name, []).append(result)
        if not stage["accepted"]:
            results["status"] = "rolled_back"
        if server.group.is_main:
            write_json(root / "report.json", results)
        if not stage["accepted"]:
            break
    if results["status"] == "running":
        results["status"] = "completed"
    results["communication_bytes"] = server.bytes
    if not server.group.is_main:
        return results
    write_json(root / "report.json", results)
    with (root / "global-performance.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["stage", "accepted", *[f"{name}_success" for name in clients],
                         *[f"{name}_reward" for name in clients]])
        for stage in results["stages"]:
            scores = stage["deployed_scores"]
            writer.writerow([stage["stage"], stage["accepted"], *[
                scores.get(name, {}).get(metric, "") for metric in ("success", "reward") for name in clients
            ]])
    return results
