import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from fcal.aggregation import adapter_bytes, aggregate, pack, unpack
from fcal.config import Settings
from fcal.cuda import select_devices
from fcal.distributed import Distributed
from fcal.experiment import Client, Server
from fcal.learning import Score, TrainingStats


def score(success):
    return {"success": success, "reward": success, "episodes": 10}


def update(task, version, role="new"):
    return {
        "kind": "update", "task": task, "role": role, "parent_version": version,
        "before": score(0.0), "after": score(1.0),
        "effective_tokens": 10, "opd_loss": 0.1,
    }


class ScriptedClient:
    def __init__(self, task, outcomes):
        self.task = task
        self.outcomes = outcomes
        self.uploads = []

    def upload(self, packet, steps, role):
        metadata, factors = unpack(packet)
        version = metadata["version"]
        self.uploads.append((version, role, steps))
        return pack(update(self.task, version, role), factors)

    def validate(self, packet):
        metadata, _ = unpack(packet)
        version = metadata["version"]
        return pack({"kind": "validation", "task": self.task, "version": version,
                     "score": score(self.outcomes[version])})


class AggregationTests(unittest.TestCase):
    def test_factors_are_aggregated_in_effective_weight_space(self):
        torch.manual_seed(1)
        a, b = torch.randn(2, 5), torch.randn(4, 2)
        parent = {"proj": (a, torch.zeros_like(b))}
        first = {"proj": (a, b)}
        second = {"proj": (-a, -b)}
        report, factors = unpack(pack(update("A", 3), first))
        self.assertEqual(report["parent_version"], 3)
        self.assertEqual(set(factors), {"proj"})
        devices = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                actual, details = aggregate(
                    parent, [(report, factors), (update("B", 3), second)],
                    version=3, rank=2, scale=2.0, strength=2.0, step=1.0, device=device,
                )
                actual_a, actual_b = actual["proj"]
                torch.testing.assert_close(actual_b @ actual_a, b @ a)
                self.assertEqual(details["tensors"]["proj"]["budgets"], {"A": 1.0, "B": 1.0})
                self.assertEqual(details["tensors"]["proj"]["device"], device)

    def test_capb_reduces_conflicting_budget_and_rejects_stale_update(self):
        a = torch.tensor([[1.0, 0.0]])
        b = torch.tensor([[1.0], [0.0]])
        parent = {"proj": (a, torch.zeros_like(b))}
        updates = [(update("A", 3), {"proj": (a, b)}), (update("B", 3), {"proj": (a, -b)})]
        options = dict(rank=1, scale=1.0, strength=2.0, step=1.0, device="cpu")
        result, details = aggregate(parent, updates, version=3, **options)
        self.assertLess(details["tensors"]["proj"]["budgets"]["A"], 1)
        self.assertLess(details["tensors"]["proj"]["budgeted_harmful_conflict"],
                        details["tensors"]["proj"]["harmful_conflict"])
        self.assertTrue(result["proj"][0].abs().sum() > 0)
        self.assertEqual(float(result["proj"][1].abs().sum()), 0.0)
        with self.assertRaisesRegex(ValueError, "stale"):
            aggregate(parent, updates, version=4, **options)


class ServerTests(unittest.TestCase):
    def test_correction_uses_candidate_version_and_rollback_keeps_last_release(self):
        a = torch.tensor([[1.0, 0.0]])
        b = torch.tensor([[0.0], [0.0]])
        settings = Settings(rank=1, alpha=1.0, correction_rounds=1)
        group = Distributed(torch.device("cpu"), rank=0, world_size=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = Server({"proj": (a, b)}, settings, root, group)
            a_client = ScriptedClient("A", {1: 0.9, 2: 0.9, 3: 0.5, 4: 0.5})
            b_client = ScriptedClient("B", {1: 0.3, 2: 0.8, 3: 0.8, 4: 0.8})
            c_client = ScriptedClient("C", {3: 0.9, 4: 0.9})
            stage1 = server.stage(1, {"A": a_client, "B": b_client})
            self.assertTrue(stage1["accepted"])
            self.assertEqual(stage1["rounds"][0]["ddp_world_size"], 1)
            self.assertEqual(b_client.uploads[1], (1, "correction", settings.correction_steps))
            self.assertEqual(stage1["deployed_version"], 2)
            stage2 = server.stage(2, {"A": a_client, "B": b_client, "C": c_client})
            self.assertFalse(stage2["accepted"])
            self.assertEqual(a_client.uploads[-1], (3, "correction", settings.correction_steps))
            self.assertEqual(stage2["deployed_version"], 2)
            self.assertEqual(stage2["deployed_scores"], stage1["deployed_scores"])
            self.assertFalse((root / "stage-2.safetensors").exists())
            self.assertEqual(adapter_bytes(server.factors), (root / "stage-1.safetensors").read_bytes())



class LocalEnhancementTests(unittest.TestCase):
    def test_only_an_improved_local_adapter_is_saved(self):
        for improved in (False, True):
            with self.subTest(improved=improved), tempfile.TemporaryDirectory() as directory:
                client = Client.__new__(Client)
                client.settings = Settings(local_comparison=False)
                client.local_spec = object()
                client.group = Distributed(torch.device("cpu"), rank=0, world_size=1)
                client.task = SimpleNamespace(name="A", train=(), validation=())
                client.storage = Path(directory)
                client.expert_path = client.storage / "expert"
                client.local_factors = None
                client.load = MagicMock()
                client.global_adapter = MagicMock(return_value=(4, SimpleNamespace(model=object())))
                candidate = {"proj": (torch.ones(1, 2), torch.ones(2, 1))}
                student = MagicMock()
                student.dump.return_value = candidate
                before = Score(0.7, 0.8, 10)
                after = Score(0.8 if improved else 0.7, 0.9, 10)
                stats = TrainingStats(10, 15, 5, 0.2)
                with (patch("fcal.experiment.Adapter", return_value=student),
                      patch("fcal.experiment.evaluate", side_effect=[before, after]),
                      patch("fcal.experiment.fit_adapter", return_value=stats) as train):
                    result = client.enhance(b"global message", stage=2)
                self.assertEqual(train.call_args.kwargs["selective_margin"], client.settings.selective_margin)
                self.assertEqual(result["accepted"], improved)
                self.assertEqual((client.storage / "local-stage-2.safetensors").exists(), improved)
                self.assertEqual(client.local_factors is candidate, improved)


class CudaTests(unittest.TestCase):
    def test_cpu_device_and_cpu_wheel_are_rejected(self):
        self.assertEqual(Settings().devices, "auto")
        with self.assertRaisesRegex(ValueError, "GPU 编号"):
            Settings(devices="cpu")
        with self.assertRaisesRegex(ValueError, "重复编号"):
            Settings(devices="0,cuda:0")
        with patch.object(torch.version, "cuda", None):
            with self.assertRaisesRegex(RuntimeError, "缺少 CUDA 支持"):
                select_devices("auto", "float32")

    def test_automatic_selection_skips_incompatible_gpu_and_explicit_selection_is_strict(self):
        def probe(name, dtype):
            if name == "cuda:1":
                raise RuntimeError(f"unsupported {dtype}")
            return f"GPU {name}"

        with (patch.object(torch.version, "cuda", "12.8"), patch.object(torch.cuda, "init"),
              patch.object(torch.cuda, "device_count", return_value=3),
              patch("fcal.cuda.probe_device", side_effect=probe)):
            available, skipped = select_devices("auto", "bfloat16")
            self.assertEqual(tuple(available), ("cuda:0", "cuda:2"))
            self.assertEqual(skipped, {"cuda:1": "unsupported bfloat16"})
            explicit, _ = select_devices("2,0", "bfloat16")
            self.assertEqual(tuple(explicit), ("cuda:2", "cuda:0"))
            with self.assertRaisesRegex(RuntimeError, "cuda:1"):
                select_devices("0,1", "bfloat16")
            with self.assertRaisesRegex(ValueError, "可见 GPU 数量为 3"):
                select_devices("3", "bfloat16")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU unavailable")
    def test_cuda_executes_a_kernel(self):
        selected, skipped = select_devices("cuda:0", "float32")
        self.assertEqual(selected, {"cuda:0": torch.cuda.get_device_name(0)})
        self.assertFalse(skipped)


class DdpTests(unittest.TestCase):
    def test_validation_shards_cover_each_episode_once(self):
        data = tuple(range(7))
        parts = [Distributed(torch.device("cpu"), rank, 3).shard(data) for rank in range(3)]
        self.assertEqual(sorted(episode for part in parts for episode in part), list(data))


if __name__ == "__main__":
    unittest.main()
