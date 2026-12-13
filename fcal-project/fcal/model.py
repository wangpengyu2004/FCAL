"""Frozen Hugging Face Qwen backbones and explicit LoRA factors."""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

Factors = dict[str, tuple[torch.Tensor, torch.Tensor]]  # (A, B)


@dataclass(frozen=True)
class AdapterSpec:
    rank: int
    alpha: float
    targets: tuple[str, ...]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, spec: AdapterSpec):
        super().__init__()
        self.linear = linear
        self.scale = spec.scale
        self.a = nn.Parameter(torch.empty(
            spec.rank, linear.in_features, device=linear.weight.device, dtype=torch.float32,
        ))
        self.b = nn.Parameter(torch.zeros(
            linear.out_features, spec.rank, device=linear.weight.device, dtype=torch.float32,
        ))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        low_rank = nn.functional.linear(x.to(self.a.dtype), self.a)
        update = nn.functional.linear(low_rank, self.b)
        return self.linear(x) + (update * self.scale).to(x.dtype)


class Adapter:
    def __init__(self, model: nn.Module, spec: AdapterSpec, *, trainable: bool):
        self.model = model.eval().requires_grad_(False)
        self.layers: dict[str, LoRALinear] = {}
        found = set()
        for name, layer in list(model.named_modules()):
            target = name.rsplit(".", 1)[-1]
            if target not in spec.targets:
                continue
            if not isinstance(layer, nn.Linear) or spec.rank > min(layer.in_features, layer.out_features):
                raise ValueError(f"LoRA rank {spec.rank} or layer type is invalid for {name}")
            parent, _, child = name.rpartition(".")
            wrapped = LoRALinear(layer, spec)
            wrapped.a.requires_grad_(trainable)
            wrapped.b.requires_grad_(trainable)
            setattr(model.get_submodule(parent), child, wrapped)
            self.layers[name] = wrapped
            found.add(target)
        if found != set(spec.targets):
            raise ValueError(f"missing LoRA targets {sorted(set(spec.targets) - found)}")

    def parameters(self):
        for layer in self.layers.values():
            yield layer.a
            yield layer.b

    def dump(self, *, device: str | torch.device = "cpu") -> Factors:
        return {
            name: (layer.a.detach().to(device, copy=True), layer.b.detach().to(device, copy=True))
            for name, layer in self.layers.items()
        }

    @torch.no_grad()
    def load(self, factors: Factors):
        if factors.keys() != self.layers.keys():
            raise ValueError("adapter target names do not match the local backbone")
        for name, layer in self.layers.items():
            a, b = factors[name]
            if a.shape != layer.a.shape or b.shape != layer.b.shape:
                raise ValueError(f"adapter shape mismatch for {name}")
            layer.a.copy_(a)
            layer.b.copy_(b)


def load_backbone(path: Path, device: str | torch.device, dtype: torch.dtype):
    model, loading = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=dtype, output_loading_info=True,
    )
    incomplete = [key for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
                  if loading.get(key)]
    if incomplete:
        raise ValueError(f"{path}: expected a complete Qwen checkpoint, found {incomplete}")
    if model.config.model_type not in {"qwen2", "qwen3"}:
        raise ValueError(f"{path}: expected a supported Qwen causal LM, got {model.config.model_type}")
    return model.to(device).eval()


def tokenizer_at(path: Path):
    if not path.is_dir():
        raise ValueError(f"checkpoint directory does not exist: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError(f"{path}: expected a fast tokenizer for compatibility checking")
    return tokenizer


def check_expert(base, expert, base_tokenizer, expert_path: Path):
    if type(base) is not type(expert):
        raise ValueError(f"{expert_path}: expert and base use different Qwen architectures")
    architecture = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                    "num_attention_heads", "num_key_value_heads", "head_dim", "hidden_act",
                    "rope_theta", "rope_scaling", "sliding_window", "max_window_layers",
                    "max_position_embeddings", "layer_types", "tie_word_embeddings",
                    "rms_norm_eps", "attention_bias", "num_experts", "num_experts_per_tok")
    mismatch = [
        key for key in architecture
        if getattr(base.config, key, None) != getattr(expert.config, key, None)
    ]
    if mismatch:
        raise ValueError(f"{expert_path}: incompatible configuration fields {mismatch}")
    other = tokenizer_at(expert_path)
    if (base_tokenizer.backend_tokenizer.to_str() != other.backend_tokenizer.to_str()
            or base_tokenizer.special_tokens_map != other.special_tokens_map):
        raise ValueError(f"{expert_path}: expert tokenizer differs from the base tokenizer")
