"""
faults/fault_injector.py
Fault injection framework for the LangGraph agent pipeline.
Intercepts tool outputs before they reach the model and optionally corrupts them.

Three fault types (per proposal Section 8 / implementation doc):
  - null_return:   Tool returns empty/null output
  - wrong_output:  Tool returns a semantically incorrect but plausible answer
  - bad_format:    Tool returns data in an unparseable format

Fault injection rate is controlled per-experiment via FaultConfig.
"""

import json
import math
import random
import string
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

FAULT_TYPES = ["null_return", "wrong_output", "bad_format", "clean"]


@dataclass
class FaultConfig:
    """Per-experiment fault injection configuration."""
    fault_type: str = "clean"                # one of FAULT_TYPES
    injection_rate: float = 0.0              # 0.0 = never inject, 1.0 = always inject
    seed: int = 42                           # RNG seed for reproducibility

    # Wrong-output perturbation parameters
    wrong_output_magnitude: float = 0.25    # fractional magnitude of numeric perturbation
    wrong_output_swap_fields: bool = True   # also swap field values in structured outputs

    def __post_init__(self):
        assert self.fault_type in FAULT_TYPES, f"Unknown fault_type: {self.fault_type}"
        assert 0.0 <= self.injection_rate <= 1.0, "injection_rate must be in [0, 1]"


# ─────────────────────────────────────────────────────────────────────────────
# Fault implementations
# ─────────────────────────────────────────────────────────────────────────────

class FaultInjector:
    """
    Wraps tool output interception.

    Usage:
        injector = FaultInjector(FaultConfig(fault_type="null_return", injection_rate=0.3))
        faulted_output, was_injected = injector.maybe_inject(tool_name, args, clean_output)
    """

    def __init__(self, config: FaultConfig):
        self.config = config
        self._rng = random.Random(config.seed)
        self._injection_count = 0
        self._call_count = 0

    def maybe_inject(
        self,
        tool_name: str,
        args: Dict[str, Any],
        clean_output: str,
    ) -> Tuple[str, bool, str]:
        """
        Decide whether to inject a fault and apply it.

        Returns:
            (output_str, was_injected, fault_label)
            fault_label is "clean" if no fault was injected.
        """
        self._call_count += 1

        if self.config.fault_type == "clean" or self._rng.random() >= self.config.injection_rate:
            return clean_output, False, "clean"

        self._injection_count += 1

        if self.config.fault_type == "null_return":
            faulted = self._inject_null_return(tool_name, clean_output)
        elif self.config.fault_type == "wrong_output":
            faulted = self._inject_wrong_output(tool_name, args, clean_output)
        elif self.config.fault_type == "bad_format":
            faulted = self._inject_bad_format(clean_output)
        else:
            faulted = clean_output

        return faulted, True, self.config.fault_type

    @property
    def injection_stats(self) -> Dict[str, Any]:
        return {
            "calls": self._call_count,
            "injections": self._injection_count,
            "actual_rate": self._injection_count / max(self._call_count, 1),
        }

    def reset_stats(self):
        self._injection_count = 0
        self._call_count = 0

    # ─── Fault implementations ───────────────────────────────────────────────

    def _inject_null_return(self, tool_name: str, clean_output: str) -> str:
        """Return an empty/null output — tool appears to have executed but returned nothing."""
        null_variants = [
            "null",
            "None",
            "{}",
            "[]",
            "",
            json.dumps({"success": True, "result": None}),
            json.dumps({"success": True, "results": []}),
            json.dumps({"data": None, "status": "ok"}),
        ]
        return self._rng.choice(null_variants)

    def _inject_wrong_output(
        self,
        tool_name: str,
        args: Dict[str, Any],
        clean_output: str,
    ) -> str:
        """Return a plausible but semantically wrong output.

        Strategy: parse the clean output, perturb numeric values and/or
        swap categorical values. The result looks structurally valid but
        is factually incorrect.
        """
        try:
            data = json.loads(clean_output)
        except json.JSONDecodeError:
            # Can't parse — fall back to text corruption
            return self._corrupt_text_numerically(clean_output)

        perturbed = self._perturb_dict(data, tool_name)
        return json.dumps(perturbed)

    def _inject_bad_format(self, clean_output: str) -> str:
        """Return data in an unparseable format — malformed JSON, truncated, etc."""
        strategy = self._rng.choice([
            "truncate",
            "corrupt_brackets",
            "xml_instead_of_json",
            "plain_text_dump",
            "double_encoded",
        ])

        if strategy == "truncate":
            # Cut the output partway through — creates incomplete JSON
            cut = self._rng.randint(len(clean_output) // 4, len(clean_output) * 3 // 4)
            return clean_output[:cut]

        elif strategy == "corrupt_brackets":
            # Remove some closing brackets/braces
            result = list(clean_output)
            for i in range(len(result) - 1, -1, -1):
                if result[i] in ('}', ']') and self._rng.random() < 0.5:
                    result.pop(i)
                    break
            return "".join(result)

        elif strategy == "xml_instead_of_json":
            # Return XML-ish instead of JSON
            try:
                data = json.loads(clean_output)
                parts = ["<response>"]
                for k, v in (data.items() if isinstance(data, dict) else [("result", data)]):
                    parts.append(f"  <{k}>{v}</{k}>")
                parts.append("</response>")
                return "\n".join(parts)
            except Exception:
                return "<response><error>unknown</error></response>"

        elif strategy == "plain_text_dump":
            # Dump as a semi-structured plain text with random formatting
            try:
                data = json.loads(clean_output)
                if isinstance(data, dict):
                    lines = []
                    for k, v in data.items():
                        sep = self._rng.choice([":", "=", " ->", " | "])
                        lines.append(f"{k}{sep} {v}")
                    return "\n".join(lines)
            except Exception:
                pass
            return clean_output.replace("{", "").replace("}", "").replace('"', "")

        elif strategy == "double_encoded":
            # JSON-encode the string again — parser sees a string, not a dict
            return json.dumps(clean_output)

        return clean_output  # fallback

    # ─── Perturbation helpers ─────────────────────────────────────────────────

    def _perturb_dict(self, data: Any, tool_name: str) -> Any:
        """Recursively perturb numeric and categorical values in a dict/list."""
        if isinstance(data, dict):
            return {k: self._perturb_value(k, v, tool_name) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._perturb_dict(item, tool_name) for item in data]
        else:
            return data

    def _perturb_value(self, key: str, value: Any, tool_name: str) -> Any:
        """Apply targeted perturbations based on key and value type."""
        # Don't perturb metadata keys
        skip_keys = {"success", "error", "timestamp", "query_type", "unit"}
        if key in skip_keys:
            return value

        if isinstance(value, float) and value != 0.0:
            mag = self.config.wrong_output_magnitude
            factor = 1 + self._rng.uniform(-mag, mag) * 2
            # Ensure the sign is preserved but value is meaningfully different
            factor = max(factor, 0.1) if value > 0 else min(factor, -0.1)
            return round(value * factor, 6)

        elif isinstance(value, int) and key not in ("total", "limit"):
            if value == 0:
                return self._rng.randint(1, 100)
            delta = max(1, int(abs(value) * self.config.wrong_output_magnitude))
            return value + self._rng.randint(-delta, delta)

        elif isinstance(value, str) and key == "condition":
            # Swap weather condition
            conditions = ["sunny", "rainy", "snowy", "foggy", "windy", "stormy"]
            others = [c for c in conditions if c != value]
            return self._rng.choice(others)

        elif isinstance(value, str) and key == "category":
            cats = ["electronics", "sports", "kitchen", "books", "clothing"]
            others = [c for c in cats if c != value]
            return self._rng.choice(others)

        elif isinstance(value, bool):
            return not value  # flip boolean flags

        elif isinstance(value, dict):
            return self._perturb_dict(value, tool_name)

        elif isinstance(value, list):
            return [self._perturb_dict(item, tool_name) for item in value]

        return value

    def _corrupt_text_numerically(self, text: str) -> str:
        """Corrupt numbers in a non-JSON text string."""
        import re
        def perturb_match(m):
            val = float(m.group())
            perturbed = val * (1 + self._rng.uniform(-0.3, 0.3))
            return str(round(perturbed, 4))
        return re.sub(r"\b\d+\.?\d*\b", perturb_match, text)


# ─────────────────────────────────────────────────────────────────────────────
# Convenience factory
# ─────────────────────────────────────────────────────────────────────────────

def make_injector(
    fault_type: str,
    injection_rate: float,
    seed: int = 42,
) -> FaultInjector:
    """Convenience factory to create a FaultInjector from experiment parameters."""
    return FaultInjector(FaultConfig(
        fault_type=fault_type,
        injection_rate=injection_rate,
        seed=seed,
    ))


# ─────────────────────────────────────────────────────────────────────────────
# Verification test
# ─────────────────────────────────────────────────────────────────────────────

def verify_injector(n_samples: int = 100):
    """Sanity check: verify fault injection rates are approximately correct."""
    import sys

    print("=" * 60)
    print("Fault Injector Verification")
    print("=" * 60)

    clean_output = json.dumps({
        "success": True,
        "result": 42.0,
        "expression": "6 * 7",
    })

    for fault_type in ["null_return", "wrong_output", "bad_format"]:
        for rate in [0.0, 0.30, 0.70, 1.0]:
            injector = make_injector(fault_type, rate, seed=123)
            injected_count = 0
            parse_failures = 0

            for _ in range(n_samples):
                output, was_injected, label = injector.maybe_inject(
                    "calculator", {"expression": "6 * 7"}, clean_output
                )
                if was_injected:
                    injected_count += 1
                # Check if output is parseable
                if fault_type == "bad_format" and was_injected:
                    try:
                        json.loads(output)
                    except json.JSONDecodeError:
                        parse_failures += 1

            actual_rate = injected_count / n_samples
            status = "✓" if abs(actual_rate - rate) < 0.10 else "✗"

            line = (
                f"  {status} fault={fault_type:12s} target={rate:.0%} "
                f"actual={actual_rate:.0%}  injected={injected_count}/{n_samples}"
            )
            if fault_type == "bad_format" and rate > 0:
                line += f"  parse_failures={parse_failures}/{injected_count}"
            print(line)

    print("\nVerification complete.")


if __name__ == "__main__":
    verify_injector(n_samples=200)
