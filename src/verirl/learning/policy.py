"""Constrained next-token inference and LoRA adapters for the released study."""

from __future__ import annotations

import hashlib
import json
import string
from pathlib import Path

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
CONTEXT_TOKENS = 2048
LETTERS = string.ascii_uppercase
GUIDANCE = (
    "Inspect the available evidence and calculate the consequences before acting. "
    "Follow the stated constraints. If an operation fails, reconsider the remaining tools. "
)
BASIC = "Choose the next tool action. Reply with its letter."


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def release_version(registry, variant):
    """Identify the loaded weights, prompt configuration and action decoder."""
    entry = registry["variants"][variant]
    identity = {
        "model": registry["base"],
        "revision": registry["revision"],
        "files": entry.get("files", {}),
        "prompt": (GUIDANCE if entry["guided"] else "") + BASIC,
        "decoder": "greedy-first-label-v1",
        "observation_format": "instruction-context-letter-menu-v1",
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def render(observation, guided):
    actions = observation["actions"]
    if not 1 <= len(actions) <= len(LETTERS):
        raise ValueError("Expected between one and 26 actions")
    choices = "\n".join(f"{LETTERS[i]}. {action}" for i, action in enumerate(actions))
    return (
        f"{observation['instruction']}\n{observation['context']}\n{choices}\n"
        f"{GUIDANCE if guided else ''}{BASIC}"
    )


class Policy:
    """Per-row masking supports different action sets in the same model batch."""

    def __init__(self, device="auto", guided=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        self.guided = guided
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, padding_side="left")
        dtype = (
            torch.bfloat16
            if self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
            else torch.float32
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            BASE, revision=REVISION, torch_dtype=dtype
        )
        self.model.to(self.device).eval()
        letters = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(tokens) != 1 for tokens in letters):
            raise RuntimeError("Policy requires single-token action labels")
        self.labels = torch.tensor([tokens[0] for tokens in letters], device=self.device)
        self.tokens = 0

    def new_adapter(self, rank=4, alpha=8):
        from peft import LoraConfig, get_peft_model

        self.model = get_peft_model(
            self.model,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
                bias="none",
            ),
        )

    def attach(self, path, trainable=False):
        from peft import PeftModel

        self.model = PeftModel.from_pretrained(self.model, path, is_trainable=trainable)
        self.model.eval()

    def logits(self, observations):
        import torch

        # The checkpoint's chat template wraps each question exactly as during generation.
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": render(obs, self.guided)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for obs in observations
        ]
        batch = self.tokenizer(texts, padding=True, add_special_tokens=False, return_tensors="pt")
        if batch.input_ids.shape[1] > CONTEXT_TOKENS:
            raise ValueError("Observation exceeds the study's 2048-token budget")
        self.tokens += int(batch.attention_mask.sum())
        batch = batch.to(self.device)
        model = self.model.get_base_model() if hasattr(self.model, "peft_config") else self.model
        # Avoid allocating vocabulary-sized logits at every prompt position.
        pos = (batch.attention_mask.long().cumsum(1) - 1).clamp_min(0)
        hidden = model.model(**batch, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
        n = max(len(obs["actions"]) for obs in observations)
        weights = model.lm_head.weight.index_select(0, self.labels[:n])
        logits = torch.nn.functional.linear(hidden, weights).float()
        counts = torch.tensor([len(obs["actions"]) for obs in observations], device=self.device)
        return logits.masked_fill(
            torch.arange(n, device=self.device)[None, :] >= counts[:, None], -torch.inf
        )

    def __call__(self, observation):
        import torch

        with torch.inference_mode():
            return int(self.logits([observation]).argmax(dim=-1).item())


def load_policy(variant, study_dir="experiments/release", device="auto"):
    """Load a registered variant, validating adapter files before deserialization."""
    root = Path(study_dir)
    registry = json.loads((root / "registry.json").read_text())
    entry = registry["variants"][variant]
    if (registry["base"], registry["revision"]) != (BASE, REVISION):
        raise ValueError("Incompatible base checkpoint")
    if bool(entry.get("adapter")) != bool(entry.get("files")) or (
        entry.get("run") and not entry.get("adapter")
    ):
        raise ValueError("Incomplete adapter registry entry")
    checkpoint = None
    if entry.get("adapter"):
        checkpoint = (root / entry["adapter"]).resolve()
        if not checkpoint.is_relative_to(root.resolve()):
            raise ValueError("Adapter must be inside the study")
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            file = (checkpoint / name).resolve()
            if not file.is_relative_to(checkpoint) or sha256(file) != entry["files"][name]:
                raise ValueError(f"Adapter checksum mismatch for {name}")
    policy = Policy(device, guided=entry["guided"])
    if checkpoint is not None:
        policy.attach(checkpoint)
    policy.release_version = release_version(registry, variant)
    return policy
