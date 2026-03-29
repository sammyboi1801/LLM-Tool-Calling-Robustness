"""
smoke_test.py
End-to-end smoke test for all components WITHOUT requiring a GPU or real models.
Replaces the ModelWrapper with a deterministic mock that returns valid JSON tool calls.

Run: python smoke_test.py
Expected: all tests pass, showing the full pipeline is wired correctly.
"""

import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


# ─────────────────────────────────────────────────────────────────────────────
# Mock model
# ─────────────────────────────────────────────────────────────────────────────

class MockModelWrapper:
    """Deterministic mock that returns valid tool call JSON.
    Simulates all 4 tools. Self-correction always says 'ok'.
    """

    def __init__(self, checkpoint_name: str = "gemma_base", model_family: str = "gemma"):
        self.checkpoint_name = checkpoint_name
        self.model_family = model_family
        self._call_count = 0

    def generate(self, prompt: str) -> Dict[str, Any]:
        self._call_count += 1

        # Detect what kind of prompt this is
        if "Does this result look correct" in prompt:
            # Self-correction prompt → say ok
            response = json.dumps({
                "verdict": "ok",
                "final_answer": "looks correct"
            })
        elif "calculator" in prompt.lower() or "What is" in prompt or "Calculate" in prompt:
            # Calculator call
            response = json.dumps({"tool": "calculator", "args": {"expression": "2 + 2"}})
        elif "weather" in prompt.lower() or "temperature" in prompt.lower():
            response = json.dumps({"tool": "weather_lookup", "args": {"city": "london", "units": "celsius"}})
        elif "database" in prompt.lower() or "product" in prompt.lower():
            response = json.dumps({"tool": "database_query", "args": {"query_type": "by_id", "value": "P001"}})
        elif "convert" in prompt.lower() or "unit" in prompt.lower():
            response = json.dumps({"tool": "unit_converter", "args": {"value": 10.0, "from_unit": "km", "to_unit": "miles"}})
        else:
            response = json.dumps({"tool": "calculator", "args": {"expression": "1 + 1"}})

        return {
            "text": response,
            "latency_ms": 50.0,
            "prompt_tokens": 100,
            "generated_tokens": 20,
        }

    def build_tool_selection_prompt(self, task: str, tools: list, history=None) -> str:
        return f"Task: {task}"

    def build_self_correction_prompt(self, task: str, tool_call: dict, tool_output: str, tools: list) -> str:
        return f"Does this result look correct? {tool_output}"


# ─────────────────────────────────────────────────────────────────────────────
# Test functions
# ─────────────────────────────────────────────────────────────────────────────

PASS = "✓"
FAIL = "✗"
results = []


def test(name: str, fn):
    try:
        fn()
        print(f"  {PASS} {name}")
        results.append((name, True, None))
    except Exception as e:
        print(f"  {FAIL} {name}: {e}")
        traceback.print_exc()
        results.append((name, False, str(e)))


# ─────────────────────────────────────────────────────────────────────────────
# Tool tests
# ─────────────────────────────────────────────────────────────────────────────

def test_calculator():
    from agent.tools import tool_calculator, execute_tool
    r = tool_calculator("2 + 2")
    assert r["success"], f"Expected success: {r}"
    assert r["result"] == 4.0, f"Expected 4.0, got {r['result']}"

    r = tool_calculator("math.sqrt(16)")
    assert r["success"]
    assert abs(r["result"] - 4.0) < 0.001

    r = tool_calculator("__import__('os')")
    assert not r["success"], "Should reject dangerous code"

    # Via dispatcher
    out = execute_tool("calculator", {"expression": "3 * 7"})
    data = json.loads(out)
    assert data["result"] == 21.0


def test_weather():
    from agent.tools import tool_weather_lookup, execute_tool
    r = tool_weather_lookup("london", "celsius")
    assert r["success"]
    assert r["temperature"] == 12.0
    assert "°C" in r["temperature_unit"]

    r = tool_weather_lookup("london", "fahrenheit")
    assert r["success"]
    expected_f = 12.0 * 9/5 + 32
    assert abs(r["temperature"] - expected_f) < 0.01


def test_database():
    from agent.tools import tool_database_query
    r = tool_database_query("by_id", "P001")
    assert r["success"]
    assert r["results"][0]["name"] == "Wireless Headphones"

    r = tool_database_query("by_category", "electronics")
    assert r["success"]
    assert len(r["results"]) > 0

    r = tool_database_query("by_id", "ZZZZ")
    assert not r["success"]


def test_converter():
    from agent.tools import tool_unit_converter
    r = tool_unit_converter(1.0, "km", "miles")
    assert r["success"]
    assert abs(r["output_value"] - 0.621371) < 0.001

    r = tool_unit_converter(0.0, "celsius", "kelvin")
    assert r["success"]
    assert abs(r["output_value"] - 273.15) < 0.001

    # Incompatible units
    r = tool_unit_converter(1.0, "km", "kg")
    assert not r["success"]


# ─────────────────────────────────────────────────────────────────────────────
# Fault injector tests
# ─────────────────────────────────────────────────────────────────────────────

def test_fault_injector_null():
    from faults.fault_injector import make_injector
    clean = json.dumps({"success": True, "result": 4.0})
    injector = make_injector("null_return", injection_rate=1.0, seed=42)

    for _ in range(10):
        out, was_injected, label = injector.maybe_inject("calculator", {"expression": "2+2"}, clean)
        assert was_injected
        assert label == "null_return"
        # Output should be a null-ish value
        assert out in ("null", "None", "{}", "[]", "") or '"result": null' in out or '"results": []' in out


def test_fault_injector_rate():
    from faults.fault_injector import make_injector
    clean = json.dumps({"success": True, "result": 4.0})
    injector = make_injector("wrong_output", injection_rate=0.3, seed=99)

    n_injected = sum(
        1 for _ in range(1000)
        if injector.maybe_inject("calculator", {"expression": "2+2"}, clean)[1]
    )
    rate = n_injected / 1000
    assert abs(rate - 0.3) < 0.05, f"Expected ~30%, got {rate:.1%}"


def test_fault_injector_bad_format():
    from faults.fault_injector import make_injector
    import json as _json
    clean = json.dumps({"success": True, "result": 42.0})
    injector = make_injector("bad_format", injection_rate=1.0, seed=7)

    n_unparseable = 0
    for _ in range(20):
        out, was_injected, _ = injector.maybe_inject("calculator", {}, clean)
        assert was_injected
        try:
            _json.loads(out)
        except _json.JSONDecodeError:
            n_unparseable += 1
    # At least some outputs should be unparseable
    assert n_unparseable > 5, f"Only {n_unparseable}/20 were unparseable"


def test_fault_injector_wrong_output():
    from faults.fault_injector import make_injector
    clean = json.dumps({"success": True, "result": 100.0, "expression": "10*10"})
    injector = make_injector("wrong_output", injection_rate=1.0, seed=42)

    out, was_injected, _ = injector.maybe_inject("calculator", {"expression": "10*10"}, clean)
    assert was_injected
    data = json.loads(out)
    assert data.get("result") != 100.0, "Wrong output should perturb the value"


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline tests
# ─────────────────────────────────────────────────────────────────────────────

def test_pipeline_no_recovery():
    from agent.pipeline import ToolCallingAgent
    from faults.fault_injector import make_injector

    model = MockModelWrapper()
    injector = make_injector("clean", 0.0)
    agent = ToolCallingAgent(model, injector, recovery_strategy="none")

    result = agent.run("What is 2 + 2?", ground_truth=4.0)
    assert result["status"] in ("success", "failed")
    assert "final_answer" in result
    assert "latency_ms" in result


def test_pipeline_self_correction():
    from agent.pipeline import ToolCallingAgent
    from faults.fault_injector import make_injector

    model = MockModelWrapper()
    injector = make_injector("null_return", 1.0, seed=42)
    agent = ToolCallingAgent(model, injector, recovery_strategy="self_correction", max_retries=2)

    result = agent.run("What is 2 + 2?", ground_truth=4.0)
    assert result["status"] in ("success", "failed", "max_retries")
    assert "self_correction_verdicts" in result


def test_pipeline_majority_voting():
    from agent.pipeline import ToolCallingAgent
    from faults.fault_injector import make_injector

    model = MockModelWrapper()
    injector = make_injector("clean", 0.0)
    agent = ToolCallingAgent(model, injector, recovery_strategy="majority_voting", majority_k=3)

    result = agent.run("What is 2 + 2?", ground_truth=4.0)
    assert result["status"] in ("success", "failed")
    # Should have 3 tool outputs (one per vote)
    assert len(result.get("tool_outputs", [])) == 3


# ─────────────────────────────────────────────────────────────────────────────
# Metrics tests
# ─────────────────────────────────────────────────────────────────────────────

def test_answer_matching():
    from eval.metrics import answers_match

    # Numeric tolerance
    assert answers_match(4.001, 4.0, tolerance=0.01)
    assert not answers_match(4.1, 4.0, tolerance=0.01)

    # String
    assert answers_match("hello", "Hello")
    assert not answers_match("hello", "world")

    # None
    assert not answers_match(None, 4.0)
    assert not answers_match(4.0, None)

    # List of dicts (database results)
    r1 = [{"id": "P001", "name": "Headphones"}]
    r2 = [{"id": "P001", "name": "Headphones"}]
    assert answers_match(r1, r2)

    r3 = [{"id": "P002", "name": "Shoes"}]
    assert not answers_match(r1, r3)


def test_aggregate_metrics():
    from eval.metrics import aggregate_metrics

    results = [
        {"final_answer": 4.0, "ground_truth": 4.0,
         "fault_labels": ["clean"], "faults_injected": [False],
         "retry_count": 0, "latency_ms": 100.0,
         "self_correction_verdicts": [], "tool_outputs": []},
        {"final_answer": 5.0, "ground_truth": 4.0,   # wrong
         "fault_labels": ["null_return"], "faults_injected": [True],
         "retry_count": 1, "latency_ms": 200.0,
         "self_correction_verdicts": ["retry"], "tool_outputs": ["null"]},
        {"final_answer": 4.0, "ground_truth": 4.0,
         "fault_labels": ["null_return"], "faults_injected": [True],
         "retry_count": 1, "latency_ms": 150.0,
         "self_correction_verdicts": ["retry"], "tool_outputs": ["null"]},
    ]

    agg = aggregate_metrics(results)
    assert agg["n"] == 3
    assert abs(agg["accuracy"] - 2/3) < 0.01
    assert agg["recovery_rate"] is not None
    assert abs(agg["recovery_rate"] - 0.5) < 0.01
    assert agg["avg_retries"] > 0


# ─────────────────────────────────────────────────────────────────────────────
# Task generator tests
# ─────────────────────────────────────────────────────────────────────────────

def test_task_generator():
    from experiments.task_generator import TaskGenerator

    gen = TaskGenerator(seed=42)
    tasks = gen.generate_all(n_per_tool=10)
    assert len(tasks) == 40, f"Expected 40 tasks, got {len(tasks)}"

    tool_counts = {}
    for t in tasks:
        tool_counts[t.expected_tool] = tool_counts.get(t.expected_tool, 0) + 1

    for tool in ["calculator", "weather_lookup", "database_query", "unit_converter"]:
        assert tool in tool_counts, f"Missing tool: {tool}"
        assert tool_counts[tool] == 10, f"Expected 10 tasks for {tool}, got {tool_counts[tool]}"

    # Verify ground truths are computed
    for t in tasks[:5]:
        assert t.ground_truth is not None, f"Task {t.task_id} has no ground truth"


# ─────────────────────────────────────────────────────────────────────────────
# Run all tests
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("CS6180 Smoke Test")
    print("=" * 60)

    print("\n[Tools]")
    test("calculator", test_calculator)
    test("weather_lookup", test_weather)
    test("database_query", test_database)
    test("unit_converter", test_converter)

    print("\n[Fault Injector]")
    test("null_return injection", test_fault_injector_null)
    test("injection rate accuracy", test_fault_injector_rate)
    test("bad_format injection", test_fault_injector_bad_format)
    test("wrong_output injection", test_fault_injector_wrong_output)

    print("\n[Agent Pipeline]")
    test("no recovery", test_pipeline_no_recovery)
    test("self-correction", test_pipeline_self_correction)
    test("majority voting", test_pipeline_majority_voting)

    print("\n[Metrics]")
    test("answer matching", test_answer_matching)
    test("aggregate metrics", test_aggregate_metrics)

    print("\n[Task Generator]")
    test("task generation", test_task_generator)

    print("\n" + "=" * 60)
    n_pass = sum(1 for _, p, _ in results if p)
    n_fail = sum(1 for _, p, _ in results if not p)
    print(f"Results: {n_pass} passed, {n_fail} failed")

    if n_fail > 0:
        print("\nFailed tests:")
        for name, passed, err in results:
            if not passed:
                print(f"  {FAIL} {name}: {err}")
        sys.exit(1)
    else:
        print(f"\nAll {n_pass} tests passed. Pipeline is ready.")
        sys.exit(0)


if __name__ == "__main__":
    main()
