"""On-policy rollout, distillation, evaluation and local reward control."""

from dataclasses import dataclass
import math
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import Outcome, State


@dataclass(frozen=True)
class Score:
    success: float
    reward: float
    episodes: int


@dataclass(frozen=True)
class TrainingStats:
    trajectories: int
    tokens: int
    selected: int
    loss: float | None


def distribution(model, states: list[State]) -> torch.Tensor:
    device = next(model.parameters()).device
    lengths = [len(state.history) for state in states]
    widths = [len(state.transitions) for state in states]
    batch = len(states)
    context = max(lengths)
    width = max(widths)
    histories = torch.tensor(
        [state.history + (0,) * (context - length) for state, length in zip(states, lengths)],
        device=device,
    )
    length_tensor = torch.tensor(lengths, device=device)
    mask = torch.arange(context, device=device)[None, :] < length_tensor[:, None]
    # Select the last real token of each history before applying the LM head.
    hidden = model.model(input_ids=histories, attention_mask=mask, use_cache=False).last_hidden_state
    features = hidden[torch.arange(batch, device=device), length_tensor - 1]
    actions = torch.tensor(
        [state.actions + (0,) * (width - count) for state, count in zip(states, widths)],
        device=device,
    )
    # An ordinary Qwen LM head has no bias. Indexing its rows avoids B × vocab logits.
    head = model.get_output_embeddings()
    weights = head.weight[actions]
    logits = torch.einsum("bwh,bh->bw", weights, features).float()
    legal = torch.arange(width, device=device)[None, :] < torch.tensor(widths, device=device)[:, None]
    return F.log_softmax(logits.masked_fill(~legal, torch.finfo(logits.dtype).min), dim=-1)


class DecisionPolicy(nn.Module):
    """Expose the action distribution through DDP's forward call."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, states):
        return distribution(self.model, states)


@torch.no_grad()
def rollout(model, roots, generator=None) -> tuple[list[State], list[Outcome]]:
    frontier = list(roots)
    visits, outcomes = [], []
    while frontier:
        visits.extend(frontier)
        log_probs = distribution(model, frontier)
        if generator is None:
            decisions = log_probs.argmax(-1)
        else:
            decisions = torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(-1)
        following = []
        for state, index in zip(frontier, decisions.tolist()):
            child = state.transitions[index].next_state
            if isinstance(child, Outcome):
                outcomes.append(child)
            else:
                following.append(child)
        frontier = following
    return visits, outcomes


def evaluate(model, split, batch_size: int, group) -> Score:
    outcomes = []
    split = group.shard(split)
    for offset in range(0, len(split), batch_size):
        _, batch = rollout(model, split[offset:offset + batch_size])
        outcomes.extend(batch)
    successes, rewards, episodes = group.sums(
        sum(item.success for item in outcomes), sum(item.reward for item in outcomes), len(outcomes),
    )
    return Score(successes / episodes, rewards / episodes, int(episodes))


def action_values(states: list[State], distribution_tensor: torch.Tensor) -> torch.Tensor:
    width = distribution_tensor.shape[-1]
    return distribution_tensor.new_tensor([
        state.values() + (0.0,) * (width - len(state.transitions)) for state in states
    ])


def fit_adapter(student, teacher, split, *, steps: int, batch_size: int, lr: float,
                seed: int, group, selective_margin: float | None = None) -> TrainingStats:
    """Without a teacher, optimize the local expected action reward as a control."""
    parameters = list(student.parameters())
    # All ranks loaded the same frozen checkpoint and starting adapter.
    policy = group.wrap(DecisionPolicy(student.model), synchronize=False)
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0)
    rng = Random(seed)
    device = next(student.model.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed + 1_000_003 * group.rank)
    trajectories = tokens = selected = 0
    total_loss = 0.0
    for _ in range(steps):
        roots = group.shard(rng.choices(split, k=batch_size * group.world_size))
        states, _ = rollout(student.model, roots, generator)
        trajectories += len(roots)
        tokens += len(states)
        current = policy(states)
        if teacher is None:
            losses = -(current.exp() * action_values(states, current)).sum(-1)
        else:
            with torch.no_grad():
                target = distribution(teacher, states)
                mask = torch.ones(len(states), dtype=torch.bool, device=device)
                if selective_margin is not None:
                    values = action_values(states, current)
                    advantage = ((target.exp() - current.detach().exp()) * values).sum(-1)
                    mask = advantage > selective_margin
            # Masking the distributions before subtracting also handles padded actions.
            current = current[mask]
            target = target[mask]
            losses = (current.exp() * (current - target)).sum(-1)
        loss = losses.sum()
        step_sum, step_count = group.sums(loss.item(), losses.numel())
        if not math.isfinite(step_sum):
            raise RuntimeError("training produced a non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        # DDP averages gradients. Weight by the global count to handle unequal shard
        # lengths and ranks where Selective OPD retained no states.
        (loss * (group.world_size / max(1, step_count))).backward()
        if step_count:
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
        selected += int(step_count)
        total_loss += step_sum
    trajectories, tokens = group.sums(trajectories, tokens)
    return TrainingStats(int(trajectories), int(tokens), selected, total_loss / selected if selected else None)


def train_demo_backbone(model, split, *, steps: int, seed: int, group):
    """Full-parameter pretraining/fine-tuning over the demo action vocabulary."""
    rng = Random(seed)
    states = list(split)
    for root in split:
        states.extend(transition.next_state for transition in root.transitions)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
    model.train().requires_grad_(True)
    policy = group.wrap(DecisionPolicy(model), synchronize=True)
    for _ in range(steps):
        batch = group.shard(rng.choices(states, k=32 * group.world_size))
        current = policy(batch)
        values = action_values(batch, current)
        target = values.argmax(-1)
        loss = F.nll_loss(current, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval().requires_grad_(False)
