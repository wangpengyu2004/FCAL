"""Private deterministic environments with token actions and a finite horizon."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from random import Random


@dataclass(frozen=True)
class Outcome:
    reward: float
    success: bool


@dataclass(frozen=True)
class Transition:
    action: int
    next_state: State | Outcome


@dataclass(frozen=True)
class State:
    history: tuple[int, ...]
    transitions: tuple[Transition, ...]

    @property
    def actions(self) -> tuple[int, ...]:
        return tuple(transition.action for transition in self.transitions)

    def values(self) -> tuple[float, ...]:
        """Optimal continuation reward for each legal action."""
        return tuple(
            child.reward if isinstance(child, Outcome) else max(child.values())
            for child in (transition.next_state for transition in self.transitions)
        )


@dataclass(frozen=True)
class Task:
    name: str
    train: tuple[State, ...]
    validation: tuple[State, ...]


def read_split(path: Path, tokenizer, max_context: int) -> tuple[State, ...]:
    def parse(node, history: tuple[int, ...]) -> State | Outcome:
        if "reward" in node:
            reward = float(node["reward"])
            if not 0 <= reward <= 1 or type(node["success"]) is not bool:
                raise ValueError("terminal reward must be in [0, 1] and success must be boolean")
            return Outcome(reward, node["success"])
        history += tuple(tokenizer.encode(node["observation"], add_special_tokens=False))
        if not 0 < len(history) <= max_context:
            raise ValueError(f"state history must have between 1 and {max_context} tokens")
        transitions = []
        for label, child in node["actions"].items():
            tokens = tokenizer.encode(label, add_special_tokens=False)
            if len(tokens) != 1 or tokens[0] in tokenizer.all_special_ids:
                raise ValueError(f"action {label!r} must encode to one non-special token")
            transitions.append(Transition(tokens[0], parse(child, history + (tokens[0],))))
        if len({transition.action for transition in transitions}) != len(transitions) or not transitions:
            raise ValueError("actions must be nonempty and map to distinct token IDs")
        return State(history, tuple(transitions))

    roots = []
    with path.open(encoding="utf-8") as records:
        for line_number, line in enumerate(records, 1):
            if not line.strip():
                continue
            try:
                state = parse(json.loads(line), ())
                if not isinstance(state, State):
                    raise ValueError("episode must start in a decision state")
            except (KeyError, TypeError, AttributeError, ValueError, RecursionError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            roots.append(state)
    if not roots:
        raise ValueError(f"{path}: empty task split")
    return tuple(roots)


DEMO_VOCAB = (
    ["<pad>", "<unk>", "<eos>", "warmup", "taskA", "taskB", "taskC", "taskD", "next"]
    + [f"key{task}_{i}" for task in range(5) for i in range(4)]
    + [f"variant{i}" for i in range(32)]
    + [f"choice{task}_{i}" for task in range(5) for i in range(4)]
)


def demo_task(task_index: int) -> Task:
    vocab = {word: index for index, word in enumerate(DEMO_VOCAB)}
    tag = 3 + task_index
    choices = tuple(vocab[f"choice{task_index}_{i}"] for i in range(4))
    # All tasks share the format and use different routing rules.
    offset = (0, 0, 1, 2, 3)[task_index]
    direction = (1, 1, -1, 1, -1)[task_index]

    def episode(key: int, variant: int) -> State:
        history = (tag, vocab[f"variant{variant}"], vocab[f"key{task_index}_{key}"])
        target = (direction * key + offset) % len(choices)
        transitions = []
        for first, token in enumerate(choices):
            continuation = history + (token, vocab["next"], tag, vocab[f"key{task_index}_{key}"])
            second_target = (first + offset + 1) % len(choices)
            branch = tuple(
                Transition(
                    action,
                    Outcome((int(first == target) + int(second == second_target)) / 2,
                            first == target and second == second_target),
                )
                for second, action in enumerate(choices)
            )
            transitions.append(Transition(token, State(continuation, branch)))
        return State(history, tuple(transitions))

    def split(validation: bool) -> tuple[State, ...]:
        data = [
            episode(key, variant)
            for variant in range(32)
            for key in range(4)
            if (variant % 4 == key) == validation
        ]
        Random(901 + task_index).shuffle(data)
        return tuple(data)

    return Task("warmup" if task_index == 0 else "ABCD"[task_index - 1],
                split(False), split(True))
