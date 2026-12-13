"""Create a small offline Qwen2 experiment with four full-weight experts."""

from copy import deepcopy
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from .learning import evaluate, train_demo_backbone
from .tasks import DEMO_VOCAB, demo_task


def prepare_demo(root: Path, seed: int, batch_size: int, group):
    backend = Tokenizer(WordLevel(dict(zip(DEMO_VOCAB, range(len(DEMO_VOCAB)))), unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>"
    )
    base = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(DEMO_VOCAB), hidden_size=128, intermediate_size=192,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=64, pad_token_id=0, eos_token_id=2, bos_token_id=None,
    )).to(group.device)
    base_path = root / "server" / "base"
    train_demo_backbone(base, demo_task(0).train, steps=56, seed=seed, group=group)
    if group.is_main:
        base.save_pretrained(base_path)
        tokenizer.save_pretrained(base_path)

    clients = {}
    for index, name in enumerate("ABCD", 1):
        task = demo_task(index)
        expert = deepcopy(base)
        train_demo_backbone(expert, task.train, steps=136, seed=seed + index, group=group)
        expert_path = root / "clients" / name / "expert"
        if group.is_main:
            expert.save_pretrained(expert_path)
            tokenizer.save_pretrained(expert_path)
        score = evaluate(expert, task.validation, batch_size, group)
        if group.is_main:
            print(f"示例专家 {name} · 验证成功率 {score.success:.1%}", flush=True)
        clients[name] = (expert_path, task)
    return base_path, clients
