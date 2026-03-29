"""
models/model_loader.py
Unified model loading for inference across all 4 checkpoints.
Handles base models and fine-tuned (merged) checkpoints identically.
"""

import json
import time
import torch
from pathlib import Path
from typing import Optional, Dict, Any

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

BASE_MODEL_IDS = {
    "gemma": "google/gemma-2b-it",
    "phi3":  "microsoft/Phi-3-mini-4k-instruct",
}

# All 4 experimental checkpoints
CHECKPOINT_NAMES = [
    "gemma_base",
    "gemma_finetuned",
    "phi3_base",
    "phi3_finetuned",
]


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper
# ─────────────────────────────────────────────────────────────────────────────

class ModelWrapper:
    """Wraps a causal LM + tokenizer for structured tool-call generation."""

    def __init__(
        self,
        checkpoint_name: str,
        model,
        tokenizer,
        model_family: str,          # "gemma" or "phi3"
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        do_sample: bool = True,
    ):
        self.checkpoint_name = checkpoint_name
        self.model = model
        self.tokenizer = tokenizer
        self.model_family = model_family
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = do_sample

        self.device = next(model.parameters()).device

    def generate(self, prompt: str) -> Dict[str, Any]:
        """Generate a completion for the given prompt.

        Returns a dict with:
            - text: raw generated text
            - latency_ms: generation time in milliseconds
            - prompt_tokens: number of tokens in the prompt
            - generated_tokens: number of new tokens generated
        """
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
        ).to(self.device)

        prompt_tokens = inputs["input_ids"].shape[-1]

        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.do_sample else 1.0,
                do_sample=self.do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - t0) * 1000

        generated_ids = output_ids[0][prompt_tokens:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        generated_tokens = len(generated_ids)

        return {
            "text": text,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
        }

    def build_tool_selection_prompt(
        self,
        task: str,
        tools: list,
        history: Optional[list] = None,
    ) -> str:
        """Build a prompt instructing the model to select and call a tool."""
        tools_json = json.dumps(tools, indent=2)
        history_str = ""
        if history:
            for turn in history:
                history_str += f"\n{turn['role'].upper()}: {turn['content']}"

        system = (
            "You are a helpful assistant with access to tools. "
            "When you need to call a tool, respond ONLY with a JSON object in this exact format:\n"
            '{"tool": "<tool_name>", "args": {<arguments>}}\n'
            "Do not add any text before or after the JSON."
        )

        tools_str = f"Available tools:\n{tools_json}"

        if self.model_family == "gemma":
            prompt = (
                f"<start_of_turn>user\n[System]: {system}\n\n{tools_str}"
                f"{history_str}\n\nTask: {task}<end_of_turn>\n<start_of_turn>model\n"
            )
        else:  # phi3
            prompt = (
                f"<|system|>\n{system}<|end|>\n"
                f"<|user|>\n{tools_str}{history_str}\n\nTask: {task}<|end|>\n"
                f"<|assistant|>\n"
            )

        return prompt

    def build_self_correction_prompt(
        self,
        task: str,
        tool_call: dict,
        tool_output: str,
        tools: list,
    ) -> str:
        """Build a prompt asking the model to verify and optionally retry."""
        if self.model_family == "gemma":
            prompt = (
                f"<start_of_turn>user\n"
                f"You called the tool '{tool_call['tool']}' with args {json.dumps(tool_call['args'])} "
                f"for this task: \"{task}\"\n\n"
                f"The tool returned:\n{tool_output}\n\n"
                "Does this result look correct and complete for the task? "
                "If yes, respond: {\"verdict\": \"ok\", \"final_answer\": <answer>}\n"
                "If no, respond: {\"verdict\": \"retry\", \"reason\": \"<explain>\", "
                "\"new_tool\": \"<name>\", \"new_args\": {<args>}}"
                f"<end_of_turn>\n<start_of_turn>model\n"
            )
        else:
            prompt = (
                f"<|user|>\n"
                f"You called the tool '{tool_call['tool']}' with args {json.dumps(tool_call['args'])} "
                f"for this task: \"{task}\"\n\n"
                f"The tool returned:\n{tool_output}\n\n"
                "Does this result look correct and complete for the task? "
                "If yes, respond: {\"verdict\": \"ok\", \"final_answer\": <answer>}\n"
                "If no, respond: {\"verdict\": \"retry\", \"reason\": \"<explain>\", "
                "\"new_tool\": \"<name>\", \"new_args\": {<args>}}"
                f"<|end|>\n<|assistant|>\n"
            )
        return prompt


# ─────────────────────────────────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────────────────────────────────

def load_checkpoint(
    checkpoint_name: str,
    manifest_path: str = "models/checkpoint_manifest.json",
    use_4bit: bool = True,
) -> ModelWrapper:
    """Load a checkpoint by name using the manifest.

    checkpoint_name must be one of: gemma_base, gemma_finetuned, phi3_base, phi3_finetuned
    """
    assert checkpoint_name in CHECKPOINT_NAMES, (
        f"Unknown checkpoint: {checkpoint_name}. "
        f"Must be one of {CHECKPOINT_NAMES}"
    )

    model_family = "gemma" if "gemma" in checkpoint_name else "phi3"

    # Resolve model path
    if Path(manifest_path).exists():
        with open(manifest_path) as f:
            manifest = json.load(f)
        if checkpoint_name in manifest:
            model_path = manifest[checkpoint_name]
        else:
            # Fall back to HuggingFace base model ID
            model_path = BASE_MODEL_IDS[model_family]
    else:
        model_path = BASE_MODEL_IDS[model_family]

    print(f"Loading checkpoint '{checkpoint_name}' from: {model_path}")

    # Quantisation config for inference
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )

    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return ModelWrapper(
        checkpoint_name=checkpoint_name,
        model=model,
        tokenizer=tokenizer,
        model_family=model_family,
    )


def load_all_checkpoints(
    manifest_path: str = "models/checkpoint_manifest.json",
    use_4bit: bool = True,
) -> Dict[str, ModelWrapper]:
    """Load all 4 experimental checkpoints. Memory-intensive: run on GPU."""
    wrappers = {}
    for name in CHECKPOINT_NAMES:
        wrappers[name] = load_checkpoint(name, manifest_path, use_4bit)
    return wrappers
