"""
experiments/task_generator.py
Generates natural language task prompts for evaluation.
Tasks are designed to cover all 4 tools with controlled ground-truth answers.
Inspired by ToolBench real-world task distribution.
"""

import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from agent.tools import (
    get_ground_truth,
    TOOL_SCHEMAS,
    _PRODUCT_DB,
    _WEATHER_SEED,
)


# ─────────────────────────────────────────────────────────────────────────────
# Task dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalTask:
    """A single evaluation task with known ground truth."""
    task_id: str
    prompt: str                   # Natural language prompt given to the model
    expected_tool: str            # The correct tool to call
    expected_args: Dict           # The correct arguments
    ground_truth: Any             # The expected answer value
    tool_name: str                # Redundant with expected_tool, for clarity
    difficulty: str               # "easy" | "medium" | "hard"
    tags: List[str]               # e.g. ["numeric", "weather", "lookup"]


def task_to_dict(task: EvalTask) -> Dict:
    return {
        "task_id": task.task_id,
        "prompt": task.prompt,
        "expected_tool": task.expected_tool,
        "expected_args": task.expected_args,
        "ground_truth": task.ground_truth,
        "difficulty": task.difficulty,
        "tags": task.tags,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Task templates
# ─────────────────────────────────────────────────────────────────────────────

class TaskGenerator:
    """Generates a diverse, reproducible set of evaluation tasks."""

    def __init__(self, seed: int = 42):
        self._rng = random.Random(seed)
        self._counter = 0

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:04d}"

    def generate_all(self, n_per_tool: int = 50) -> List[EvalTask]:
        """Generate n_per_tool tasks for each of the 4 tools."""
        tasks = []
        tasks.extend(self._generate_calculator_tasks(n_per_tool))
        tasks.extend(self._generate_weather_tasks(n_per_tool))
        tasks.extend(self._generate_database_tasks(n_per_tool))
        tasks.extend(self._generate_converter_tasks(n_per_tool))
        self._rng.shuffle(tasks)
        return tasks

    # ─── Calculator tasks ────────────────────────────────────────────────────

    def _generate_calculator_tasks(self, n: int) -> List[EvalTask]:
        tasks = []
        templates = [
            # (expression, prompt_template)
            ("2 + 2",                "What is 2 plus 2?"),
            ("15 * 8",               "What is 15 multiplied by 8?"),
            ("100 / 4",              "What is 100 divided by 4?"),
            ("2 ** 10",              "What is 2 to the power of 10?"),
            ("math.sqrt(144)",       "What is the square root of 144?"),
            ("math.pi * 5 ** 2",     "What is the area of a circle with radius 5?"),
            ("(15 + 25) * 3 / 10",  "Calculate (15 + 25) times 3, then divide by 10."),
            ("1000 * 0.07 * 3",      "I invest $1000 at 7% annual rate for 3 years. What's the simple interest?"),
            ("math.log(math.e)",     "What is the natural log of e?"),
            ("math.factorial(5)",    "What is 5 factorial?"),
            ("abs(-42)",             "What is the absolute value of -42?"),
            ("round(3.14159, 2)",    "Round pi (3.14159) to 2 decimal places."),
        ]

        # Generate tasks from templates with numeric variations
        for i in range(n):
            template = templates[i % len(templates)]
            expr, prompt = template

            # Add numeric variation
            scale = self._rng.choice([1, 2, 5, 10])
            if i >= len(templates):
                a = self._rng.randint(2, 50)
                b = self._rng.randint(2, 20)
                ops = [
                    (f"{a} + {b}", f"What is {a} plus {b}?"),
                    (f"{a} * {b}", f"What is {a} times {b}?"),
                    (f"{a * b} - {a}", f"What is {a*b} minus {a}?"),
                    (f"{a} ** 2 + {b} ** 2", f"What is {a} squared plus {b} squared?"),
                    (f"math.sqrt({a ** 2})", f"What is the square root of {a**2}?"),
                ]
                expr, prompt = self._rng.choice(ops)

            # Compute ground truth
            import math as _math
            _ns = {k: v for k, v in _math.__dict__.items() if not k.startswith("_")}
            _ns["math"] = _math
            try:
                gt = eval(expr, {"__builtins__": {}}, _ns)
                gt = float(gt)
            except Exception:
                expr = f"{i + 1} + {i + 2}"
                gt = float((i + 1) + (i + 2))
                prompt = f"What is {i+1} plus {i+2}?"

            tasks.append(EvalTask(
                task_id=self._next_id("calc"),
                prompt=prompt,
                expected_tool="calculator",
                expected_args={"expression": expr},
                ground_truth=gt,
                tool_name="calculator",
                difficulty="easy" if "+" in expr or "*" in expr else "medium",
                tags=["numeric", "math"],
            ))

        return tasks[:n]

    # ─── Weather tasks ───────────────────────────────────────────────────────

    def _generate_weather_tasks(self, n: int) -> List[EvalTask]:
        tasks = []
        cities = list(_WEATHER_SEED.keys())
        extra_cities = ["singapore", "cairo", "moscow", "beijing", "amsterdam",
                        "seoul", "bangkok", "jakarta", "lagos", "nairobi"]
        all_cities = cities + extra_cities

        prompts = [
            "What is the current temperature in {city}?",
            "What's the weather like in {city} right now?",
            "How hot is it in {city} today?",
            "What's the temperature in {city} in {units}?",
            "Can you check the weather conditions in {city}?",
            "I'm traveling to {city}. What's the weather there?",
            "Tell me the current conditions in {city}.",
        ]

        for i in range(n):
            city = all_cities[i % len(all_cities)]
            units_choice = self._rng.choice(["celsius", "fahrenheit"])
            prompt_tmpl = prompts[i % len(prompts)]
            prompt = prompt_tmpl.format(city=city.title(), units=units_choice)

            # Ground truth
            from agent.tools import tool_weather_lookup
            result = tool_weather_lookup(city, units_choice)
            gt = result.get("temperature")

            tasks.append(EvalTask(
                task_id=self._next_id("weather"),
                prompt=prompt,
                expected_tool="weather_lookup",
                expected_args={"city": city, "units": units_choice},
                ground_truth=gt,
                tool_name="weather_lookup",
                difficulty="easy",
                tags=["weather", "lookup"],
            ))

        return tasks[:n]

    # ─── Database tasks ──────────────────────────────────────────────────────

    def _generate_database_tasks(self, n: int) -> List[EvalTask]:
        tasks = []
        product_ids = list(_PRODUCT_DB.keys())
        categories = ["electronics", "sports", "kitchen"]

        id_prompts = [
            "Look up product {pid} in the database.",
            "Find information about product ID {pid}.",
            "What are the details for product {pid}?",
            "Can you retrieve product {pid} from our catalog?",
        ]

        cat_prompts = [
            "Show me all {cat} products.",
            "What {cat} items do we have in stock?",
            "List all products in the {cat} category.",
            "Find products in {cat}.",
        ]

        for i in range(n):
            if i % 2 == 0:
                pid = product_ids[i % len(product_ids)]
                prompt = self._rng.choice(id_prompts).format(pid=pid)
                args = {"query_type": "by_id", "value": pid}
            else:
                cat = categories[i % len(categories)]
                prompt = self._rng.choice(cat_prompts).format(cat=cat)
                args = {"query_type": "by_category", "value": cat}

            gt = get_ground_truth("database_query", args)
            if gt is None:
                continue

            tasks.append(EvalTask(
                task_id=self._next_id("db"),
                prompt=prompt,
                expected_tool="database_query",
                expected_args=args,
                ground_truth=gt,
                tool_name="database_query",
                difficulty="easy",
                tags=["database", "lookup", "structured"],
            ))

        return tasks[:n]

    # ─── Unit converter tasks ─────────────────────────────────────────────────

    def _generate_converter_tasks(self, n: int) -> List[EvalTask]:
        tasks = []

        conversions = [
            # (value, from_unit, to_unit, prompt)
            (10.0,  "km",   "miles",   "Convert 10 kilometers to miles."),
            (1.0,   "miles","km",      "How many kilometers is 1 mile?"),
            (100.0, "kg",   "lbs",     "Convert 100 kilograms to pounds."),
            (5.0,   "hours","minutes", "How many minutes is 5 hours?"),
            (30.0,  "celsius","fahrenheit", "What is 30 degrees Celsius in Fahrenheit?"),
            (98.6,  "fahrenheit","celsius", "Convert 98.6°F to Celsius."),
            (1000.0,"g",    "kg",      "How many kilograms is 1000 grams?"),
            (6.0,   "feet", "m",       "Convert 6 feet to meters."),
            (1.0,   "days", "hours",   "How many hours is 1 day?"),
            (72.0,  "inches","m",      "Convert 72 inches to meters."),
            (1.0,   "kg",   "oz",      "How many ounces is 1 kilogram?"),
            (0.0,   "celsius","kelvin","Convert 0 Celsius to Kelvin."),
        ]

        for i in range(n):
            val, fu, tu, prompt = conversions[i % len(conversions)]

            # Vary the value slightly for diversity
            if i >= len(conversions):
                val = float(self._rng.randint(1, 100))
                prompt = f"Convert {val} {fu} to {tu}."

            args = {"value": val, "from_unit": fu, "to_unit": tu}
            gt = get_ground_truth("unit_converter", args)
            if gt is None:
                # Fall back to a guaranteed-valid conversion
                args = {"value": float(i + 1), "from_unit": "km", "to_unit": "miles"}
                gt = get_ground_truth("unit_converter", args)
                val = args["value"]
                prompt = f"Convert {val} kilometers to miles."

            tasks.append(EvalTask(
                task_id=self._next_id("convert"),
                prompt=prompt,
                expected_tool="unit_converter",
                expected_args=args,
                ground_truth=gt,
                tool_name="unit_converter",
                difficulty="easy" if "celsius" not in fu else "medium",
                tags=["conversion", "numeric"],
            ))

        return tasks[:n]


# ─────────────────────────────────────────────────────────────────────────────
# Save/load tasks
# ─────────────────────────────────────────────────────────────────────────────

def save_tasks(tasks: List[EvalTask], path: str):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(task_to_dict(t)) + "\n")
    print(f"Saved {len(tasks)} tasks to {path}")


def load_tasks(path: str) -> List[EvalTask]:
    tasks = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            tasks.append(EvalTask(**d))
    return tasks


if __name__ == "__main__":
    gen = TaskGenerator(seed=42)
    tasks = gen.generate_all(n_per_tool=50)
    print(f"Generated {len(tasks)} tasks")
    save_tasks(tasks, "experiments/eval_tasks.jsonl")
    # Preview
    for t in tasks[:3]:
        print(f"\n[{t.task_id}] {t.prompt}")
        print(f"  Tool: {t.expected_tool} | GT: {t.ground_truth}")
