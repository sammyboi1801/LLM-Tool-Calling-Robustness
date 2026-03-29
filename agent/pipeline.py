"""
agent/pipeline.py
LangGraph agent pipeline for tool-calling experiments.
Model-agnostic: any of the 4 checkpoints can be passed in.

Graph nodes:
  user_input      → receives task prompt
  tool_selector   → model generates a tool call
  fault_injector  → optionally corrupts the tool output
  tool_executor   → calls the mocked tool with (possibly faulted) output
  recovery        → applies self-correction or majority voting
  final_answer    → extracts and returns the answer
"""

import json
import time
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from langgraph.graph import StateGraph, END

from agent.tools import TOOL_SCHEMAS, TOOL_SCHEMA_MAP, execute_tool, get_ground_truth
from faults.fault_injector import FaultInjector, FaultConfig, make_injector


# ─────────────────────────────────────────────────────────────────────────────
# State schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentState:
    """Complete state for a single agent trajectory."""
    # Input
    task: str = ""
    ground_truth: Any = None

    # Tool call tracking
    tool_calls: List[Dict] = field(default_factory=list)          # all attempted calls
    tool_outputs: List[str] = field(default_factory=list)         # raw outputs (possibly faulted)
    fault_labels: List[str] = field(default_factory=list)         # "clean" or fault type
    faults_injected: List[bool] = field(default_factory=list)

    # Recovery tracking
    retry_count: int = 0
    self_correction_verdicts: List[str] = field(default_factory=list)  # "ok" or "retry"
    self_correction_reasons: List[str] = field(default_factory=list)

    # Output
    final_answer: Any = None
    model_response_texts: List[str] = field(default_factory=list)

    # Timing
    start_time: float = field(default_factory=time.perf_counter)
    end_time: Optional[float] = None
    node_latencies: Dict[str, float] = field(default_factory=dict)

    # Status
    status: str = "running"    # "running" | "success" | "failed" | "max_retries"
    error: Optional[str] = None


def state_to_dict(s: AgentState) -> Dict:
    """Convert AgentState to a JSON-serialisable dict for logging."""
    return {
        "task": s.task,
        "ground_truth": s.ground_truth,
        "tool_calls": s.tool_calls,
        "tool_outputs": s.tool_outputs,
        "fault_labels": s.fault_labels,
        "faults_injected": s.faults_injected,
        "retry_count": s.retry_count,
        "self_correction_verdicts": s.self_correction_verdicts,
        "self_correction_reasons": s.self_correction_reasons,
        "final_answer": s.final_answer,
        "latency_ms": (s.end_time - s.start_time) * 1000 if s.end_time else None,
        "node_latencies": s.node_latencies,
        "status": s.status,
        "error": s.error,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Tool call parser
# ─────────────────────────────────────────────────────────────────────────────

def parse_tool_call(text: str) -> Optional[Dict]:
    """Extract a tool call JSON object from model output.

    Tries multiple strategies:
    1. Direct JSON parse of the whole text
    2. Extract first {...} block
    3. Extract from ```json ... ``` code fence
    """
    text = text.strip()

    # Strategy 1: whole text is JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "tool" in obj and "args" in obj:
            return obj
    except json.JSONDecodeError:
        pass

    # Strategy 2: extract first {...} block
    brace_match = re.search(r'\{[^{}]*"tool"[^{}]*"args"[^{}]*\}', text, re.DOTALL)
    if brace_match:
        try:
            obj = json.loads(brace_match.group())
            if "tool" in obj and "args" in obj:
                return obj
        except json.JSONDecodeError:
            pass

    # Strategy 3: try to find any JSON object
    matches = re.findall(r'\{.*?\}', text, re.DOTALL)
    for m in matches:
        try:
            obj = json.loads(m)
            if "tool" in obj:
                obj.setdefault("args", {})
                return obj
        except json.JSONDecodeError:
            continue

    return None


def parse_self_correction_response(text: str) -> Dict:
    """Parse the model's self-correction verdict."""
    text = text.strip()

    try:
        obj = json.loads(text)
        return obj
    except json.JSONDecodeError:
        pass

    # Try to extract JSON from text
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Heuristic: look for verdict keywords
    lower = text.lower()
    if "retry" in lower or "incorrect" in lower or "wrong" in lower or "invalid" in lower:
        return {"verdict": "retry", "reason": text[:200]}
    else:
        return {"verdict": "ok", "final_answer": text}


def extract_final_answer(tool_output: str, tool_name: str) -> Any:
    """Extract the relevant answer value from a tool output string."""
    try:
        data = json.loads(tool_output)
        if not data:
            return None
        extractors = {
            "calculator":     lambda d: d.get("result"),
            "weather_lookup": lambda d: d.get("temperature"),
            "database_query": lambda d: d.get("results", d.get("result")),
            "unit_converter": lambda d: d.get("output_value"),
        }
        extractor = extractors.get(tool_name, lambda d: d)
        return extractor(data)
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Agent pipeline
# ─────────────────────────────────────────────────────────────────────────────

class ToolCallingAgent:
    """
    Model-agnostic agent pipeline with configurable fault injection and recovery.

    Parameters
    ----------
    model_wrapper : models.model_loader.ModelWrapper
        Any of the 4 experimental checkpoints.
    fault_injector : FaultInjector
        Controls which faults are injected and at what rate.
    recovery_strategy : str
        "none" | "self_correction" | "majority_voting"
    max_retries : int
        Maximum retries for self-correction (default: 3 per proposal).
    majority_k : int
        Number of votes for majority voting (default: 3 per proposal).
    """

    MAX_TOOL_SELECT_ATTEMPTS = 3  # retry parsing failures

    def __init__(
        self,
        model_wrapper,
        fault_injector: FaultInjector,
        recovery_strategy: str = "none",
        max_retries: int = 3,
        majority_k: int = 3,
    ):
        self.model = model_wrapper
        self.injector = fault_injector
        self.recovery_strategy = recovery_strategy
        self.max_retries = max_retries
        self.majority_k = majority_k

        assert recovery_strategy in ("none", "self_correction", "majority_voting"), \
            f"Unknown recovery_strategy: {recovery_strategy}"

    def run(self, task: str, ground_truth: Any = None) -> Dict[str, Any]:
        """Execute the agent for a single task. Returns a result dict."""
        state = AgentState(task=task, ground_truth=ground_truth)

        try:
            if self.recovery_strategy == "majority_voting":
                self._run_majority_voting(state)
            else:
                self._run_with_optional_self_correction(state)
        except Exception as e:
            state.status = "failed"
            state.error = str(e)

        state.end_time = time.perf_counter()
        return state_to_dict(state)

    # ─── Main execution paths ─────────────────────────────────────────────────

    def _run_with_optional_self_correction(self, state: AgentState):
        """Run the base pipeline with optional self-correction recovery."""
        # Step 1: select tool
        tool_call = self._select_tool(state)
        if tool_call is None:
            state.status = "failed"
            state.error = "Model failed to produce a valid tool call"
            return

        # Step 2: execute tool (with potential fault injection)
        tool_output, was_injected, fault_label = self._execute_with_fault(
            tool_call, state
        )

        # Step 3: recovery (if enabled)
        if self.recovery_strategy == "self_correction":
            final_output, final_tool_call = self._self_correction_loop(
                state, tool_call, tool_output
            )
        else:
            final_output = tool_output
            final_tool_call = tool_call

        # Step 4: extract answer
        tool_name = final_tool_call.get("tool", "")
        state.final_answer = extract_final_answer(final_output, tool_name)
        state.status = "success"

    def _run_majority_voting(self, state: AgentState):
        """Run tool k times and take the majority vote."""
        # Step 1: select tool (once)
        tool_call = self._select_tool(state)
        if tool_call is None:
            state.status = "failed"
            state.error = "Model failed to produce a valid tool call"
            return

        tool_name = tool_call.get("tool", "")
        args = tool_call.get("args", {})

        # Step 2: call k times
        outputs = []
        answers = []
        for i in range(self.majority_k):
            t0 = time.perf_counter()
            clean_output = execute_tool(tool_name, args)
            faulted_output, was_injected, fault_label = self.injector.maybe_inject(
                tool_name, args, clean_output
            )
            state.tool_outputs.append(faulted_output)
            state.fault_labels.append(fault_label)
            state.faults_injected.append(was_injected)
            state.node_latencies[f"tool_execute_{i}"] = (time.perf_counter() - t0) * 1000

            answer = extract_final_answer(faulted_output, tool_name)
            answers.append(answer)
            outputs.append(faulted_output)

        # Step 3: majority vote
        state.final_answer = self._majority_vote(answers, tool_name)
        state.status = "success"

    def _self_correction_loop(
        self,
        state: AgentState,
        tool_call: Dict,
        tool_output: str,
    ) -> Tuple[str, Dict]:
        """
        Self-correction: ask model if output looks correct.
        Retry up to max_retries times if model flags an issue.
        """
        current_call = tool_call
        current_output = tool_output

        for attempt in range(self.max_retries):
            # Ask model to verify
            t0 = time.perf_counter()
            prompt = self.model.build_self_correction_prompt(
                task=state.task,
                tool_call=current_call,
                tool_output=current_output,
                tools=TOOL_SCHEMAS,
            )
            gen = self.model.generate(prompt)
            state.node_latencies[f"self_correction_{attempt}"] = (time.perf_counter() - t0) * 1000
            state.model_response_texts.append(gen["text"])

            verdict_obj = parse_self_correction_response(gen["text"])
            verdict = verdict_obj.get("verdict", "ok")
            state.self_correction_verdicts.append(verdict)
            state.self_correction_reasons.append(verdict_obj.get("reason", ""))

            if verdict == "ok":
                break

            # Model wants to retry
            state.retry_count += 1
            if state.retry_count >= self.max_retries:
                state.status = "max_retries"
                break

            # Execute retry call
            new_tool = verdict_obj.get("new_tool", current_call.get("tool", ""))
            new_args = verdict_obj.get("new_args", current_call.get("args", {}))
            if not isinstance(new_args, dict):
                new_args = current_call.get("args", {})

            retry_call = {"tool": new_tool, "args": new_args}
            retry_output, was_injected, fault_label = self._execute_with_fault(
                retry_call, state
            )
            current_call = retry_call
            current_output = retry_output

        return current_output, current_call

    # ─── Helper methods ───────────────────────────────────────────────────────

    def _select_tool(self, state: AgentState) -> Optional[Dict]:
        """Ask the model to select a tool. Retry on parse failure."""
        for attempt in range(self.MAX_TOOL_SELECT_ATTEMPTS):
            t0 = time.perf_counter()
            prompt = self.model.build_tool_selection_prompt(
                task=state.task,
                tools=TOOL_SCHEMAS,
            )
            gen = self.model.generate(prompt)
            state.node_latencies[f"tool_select_{attempt}"] = (time.perf_counter() - t0) * 1000
            state.model_response_texts.append(gen["text"])

            tool_call = parse_tool_call(gen["text"])
            if tool_call is not None and tool_call.get("tool") in TOOL_SCHEMA_MAP:
                state.tool_calls.append(tool_call)
                return tool_call

        return None

    def _execute_with_fault(
        self,
        tool_call: Dict,
        state: AgentState,
    ) -> Tuple[str, bool, str]:
        """Execute tool call and apply fault injection."""
        tool_name = tool_call.get("tool", "")
        args = tool_call.get("args", {})

        t0 = time.perf_counter()
        clean_output = execute_tool(tool_name, args)
        faulted_output, was_injected, fault_label = self.injector.maybe_inject(
            tool_name, args, clean_output
        )
        state.node_latencies["tool_execute"] = (time.perf_counter() - t0) * 1000

        state.tool_outputs.append(faulted_output)
        state.fault_labels.append(fault_label)
        state.faults_injected.append(was_injected)

        return faulted_output, was_injected, fault_label

    def _majority_vote(self, answers: List[Any], tool_name: str) -> Any:
        """Select the majority answer from a list of candidate answers.

        For numerics: take the median.
        For others: take the most frequent (exact match).
        Falls back to first result if no majority.
        """
        if not answers:
            return None

        # Numeric: median
        numeric = [a for a in answers if isinstance(a, (int, float)) and a is not None]
        if len(numeric) == len([a for a in answers if a is not None]):
            numeric.sort()
            return numeric[len(numeric) // 2]

        # Non-numeric: mode by string match
        valid = [a for a in answers if a is not None]
        if not valid:
            return None

        str_valid = [json.dumps(a, sort_keys=True) for a in valid]
        mode_str = max(set(str_valid), key=str_valid.count)
        try:
            return json.loads(mode_str)
        except Exception:
            return valid[0]
