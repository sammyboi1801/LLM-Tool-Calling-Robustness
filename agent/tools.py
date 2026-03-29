"""
agent/tools.py
Four simulated tools for the LangGraph agent pipeline.
Tools are mocked (no real API calls) but designed from ToolBench real-world schemas.
Each tool has a defined schema, a clean execution path, and returns typed outputs.
"""

import json
import math
import random
import datetime
from typing import Any, Dict, List, Optional, Union


# ─────────────────────────────────────────────────────────────────────────────
# Tool registry
# ─────────────────────────────────────────────────────────────────────────────

TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": "Evaluates a mathematical expression and returns the numeric result.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A mathematical expression to evaluate, e.g. '2 * (3 + 4)'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "weather_lookup",
        "description": "Returns current weather conditions for a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, e.g. 'Paris' or 'New York'"
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit (default: celsius)"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "database_query",
        "description": "Queries a simulated product database by product ID or category.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_type": {
                    "type": "string",
                    "enum": ["by_id", "by_category"],
                    "description": "How to query the database"
                },
                "value": {
                    "type": "string",
                    "description": "Product ID or category name"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 5)"
                }
            },
            "required": ["query_type", "value"]
        }
    },
    {
        "name": "unit_converter",
        "description": "Converts a value from one unit to another.",
        "parameters": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The numeric value to convert"
                },
                "from_unit": {
                    "type": "string",
                    "description": "Source unit (e.g. 'km', 'kg', 'hours')"
                },
                "to_unit": {
                    "type": "string",
                    "description": "Target unit (e.g. 'miles', 'lbs', 'minutes')"
                }
            },
            "required": ["value", "from_unit", "to_unit"]
        }
    }
]

# Flat dict for lookup
TOOL_SCHEMA_MAP = {s["name"]: s for s in TOOL_SCHEMAS}


# ─────────────────────────────────────────────────────────────────────────────
# Simulated product database
# ─────────────────────────────────────────────────────────────────────────────

_PRODUCT_DB = {
    "P001": {"id": "P001", "name": "Wireless Headphones", "category": "electronics",
             "price": 79.99, "in_stock": True, "rating": 4.3},
    "P002": {"id": "P002", "name": "Running Shoes",       "category": "sports",
             "price": 129.99, "in_stock": True,  "rating": 4.7},
    "P003": {"id": "P003", "name": "Coffee Maker",        "category": "kitchen",
             "price": 49.99, "in_stock": False, "rating": 4.1},
    "P004": {"id": "P004", "name": "Laptop Stand",        "category": "electronics",
             "price": 39.99, "in_stock": True,  "rating": 4.5},
    "P005": {"id": "P005", "name": "Yoga Mat",            "category": "sports",
             "price": 24.99, "in_stock": True,  "rating": 4.6},
    "P006": {"id": "P006", "name": "Blender",             "category": "kitchen",
             "price": 89.99, "in_stock": True,  "rating": 4.2},
    "P007": {"id": "P007", "name": "USB-C Hub",           "category": "electronics",
             "price": 34.99, "in_stock": True,  "rating": 4.4},
    "P008": {"id": "P008", "name": "Water Bottle",        "category": "sports",
             "price": 19.99, "in_stock": True,  "rating": 4.8},
}

_CATEGORIES = {"electronics", "sports", "kitchen"}

# Unit conversion factors (all relative to SI base unit)
_CONVERSIONS: Dict[str, Dict[str, float]] = {
    # Length (base: meters)
    "length": {
        "m": 1.0, "km": 1000.0, "miles": 1609.344, "feet": 0.3048,
        "inches": 0.0254, "cm": 0.01, "mm": 0.001,
    },
    # Mass (base: kg)
    "mass": {
        "kg": 1.0, "g": 0.001, "lbs": 0.453592, "oz": 0.028349,
        "tons": 1000.0,
    },
    # Time (base: seconds)
    "time": {
        "seconds": 1.0, "minutes": 60.0, "hours": 3600.0,
        "days": 86400.0, "weeks": 604800.0,
    },
    # Temperature handled separately
}

_UNIT_CATEGORY: Dict[str, str] = {}
for cat, units in _CONVERSIONS.items():
    for unit in units:
        _UNIT_CATEGORY[unit] = cat
_TEMP_UNITS = {"celsius", "fahrenheit", "kelvin"}


# ─────────────────────────────────────────────────────────────────────────────
# Tool implementations
# ─────────────────────────────────────────────────────────────────────────────

def tool_calculator(expression: str) -> Dict[str, Any]:
    """Evaluate a mathematical expression safely."""
    # Whitelist of safe operations — include math.* explicitly
    allowed_names = {
        k: v for k, v in math.__dict__.items() if not k.startswith("_")
    }
    allowed_names.update({
        "abs": abs, "round": round, "min": min, "max": max,
        "math": math,  # allow math.sqrt(...) style calls
    })

    # Simple safety check: reject anything that looks like code injection
    forbidden = ["import", "exec", "eval", "__", "open", "os", "sys"]
    for f in forbidden:
        if f in expression:
            return {
                "success": False,
                "error": f"Forbidden token '{f}' in expression",
                "result": None,
            }

    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return {
            "success": True,
            "expression": expression,
            "result": float(result),
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "result": None,
        }


# Simulated weather data per city (deterministic for reproducibility)
_WEATHER_SEED = {
    "london":       {"temp_c": 12.0, "condition": "overcast",    "humidity": 82, "wind_kph": 18},
    "paris":        {"temp_c": 15.0, "condition": "partly cloudy","humidity": 65, "wind_kph": 12},
    "new york":     {"temp_c": 18.0, "condition": "sunny",        "humidity": 55, "wind_kph": 14},
    "tokyo":        {"temp_c": 22.0, "condition": "clear",        "humidity": 60, "wind_kph":  8},
    "sydney":       {"temp_c": 25.0, "condition": "sunny",        "humidity": 50, "wind_kph": 20},
    "berlin":       {"temp_c":  8.0, "condition": "cloudy",       "humidity": 78, "wind_kph": 22},
    "dubai":        {"temp_c": 38.0, "condition": "clear",        "humidity": 30, "wind_kph": 10},
    "toronto":      {"temp_c":  5.0, "condition": "light snow",   "humidity": 85, "wind_kph": 25},
    "los angeles":  {"temp_c": 26.0, "condition": "sunny",        "humidity": 40, "wind_kph":  6},
    "mumbai":       {"temp_c": 32.0, "condition": "humid",        "humidity": 88, "wind_kph":  9},
}


def tool_weather_lookup(city: str, units: str = "celsius") -> Dict[str, Any]:
    """Return simulated weather for a city."""
    key = city.lower().strip()
    if key not in _WEATHER_SEED:
        # Generate plausible data for unknown cities
        random.seed(hash(key) % (2**31))
        data = {
            "temp_c": round(random.uniform(-10, 40), 1),
            "condition": random.choice(["sunny", "cloudy", "rainy", "clear"]),
            "humidity": random.randint(30, 95),
            "wind_kph": random.randint(0, 40),
        }
    else:
        data = _WEATHER_SEED[key].copy()

    temp_c = data["temp_c"]
    if units == "fahrenheit":
        temp = round(temp_c * 9 / 5 + 32, 1)
        unit_str = "°F"
    else:
        temp = temp_c
        unit_str = "°C"

    return {
        "success": True,
        "city": city,
        "temperature": temp,
        "temperature_unit": unit_str,
        "condition": data["condition"],
        "humidity_percent": data["humidity"],
        "wind_kph": data["wind_kph"],
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
    }


def tool_database_query(
    query_type: str,
    value: str,
    limit: int = 5,
) -> Dict[str, Any]:
    """Query the simulated product database."""
    if query_type == "by_id":
        product = _PRODUCT_DB.get(value.upper())
        if product is None:
            return {"success": False, "error": f"Product ID '{value}' not found", "results": []}
        return {"success": True, "query_type": "by_id", "results": [product]}

    elif query_type == "by_category":
        cat = value.lower().strip()
        if cat not in _CATEGORIES:
            return {
                "success": False,
                "error": f"Category '{value}' not found. Valid: {sorted(_CATEGORIES)}",
                "results": [],
            }
        results = [p for p in _PRODUCT_DB.values() if p["category"] == cat]
        return {
            "success": True,
            "query_type": "by_category",
            "category": cat,
            "results": results[:limit],
            "total": len(results),
        }

    else:
        return {
            "success": False,
            "error": f"Unknown query_type: '{query_type}'",
            "results": [],
        }


def tool_unit_converter(
    value: float,
    from_unit: str,
    to_unit: str,
) -> Dict[str, Any]:
    """Convert a numeric value between units."""
    fu = from_unit.lower().strip()
    tu = to_unit.lower().strip()

    # Temperature: special case
    if fu in _TEMP_UNITS and tu in _TEMP_UNITS:
        if fu == tu:
            result = value
        elif fu == "celsius" and tu == "fahrenheit":
            result = value * 9 / 5 + 32
        elif fu == "fahrenheit" and tu == "celsius":
            result = (value - 32) * 5 / 9
        elif fu == "celsius" and tu == "kelvin":
            result = value + 273.15
        elif fu == "kelvin" and tu == "celsius":
            result = value - 273.15
        elif fu == "fahrenheit" and tu == "kelvin":
            result = (value - 32) * 5 / 9 + 273.15
        elif fu == "kelvin" and tu == "fahrenheit":
            result = (value - 273.15) * 9 / 5 + 32
        else:
            return {"success": False, "error": "Unsupported temperature conversion"}
        return {
            "success": True, "input_value": value, "input_unit": from_unit,
            "output_value": round(result, 6), "output_unit": to_unit,
        }

    # Standard unit conversion
    if fu not in _UNIT_CATEGORY:
        return {"success": False, "error": f"Unknown unit: '{from_unit}'"}
    if tu not in _UNIT_CATEGORY:
        return {"success": False, "error": f"Unknown unit: '{to_unit}'"}
    if _UNIT_CATEGORY[fu] != _UNIT_CATEGORY[tu]:
        return {
            "success": False,
            "error": (
                f"Cannot convert between '{from_unit}' ({_UNIT_CATEGORY[fu]}) "
                f"and '{to_unit}' ({_UNIT_CATEGORY[tu]})"
            ),
        }

    cat = _UNIT_CATEGORY[fu]
    base = value * _CONVERSIONS[cat][fu]
    result = base / _CONVERSIONS[cat][tu]

    return {
        "success": True,
        "input_value": value, "input_unit": from_unit,
        "output_value": round(result, 8), "output_unit": to_unit,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dispatcher
# ─────────────────────────────────────────────────────────────────────────────

def execute_tool(tool_name: str, args: Dict[str, Any]) -> str:
    """Dispatch a tool call and return the result as a JSON string.

    This is the single entry point that the fault injector wraps.
    """
    dispatchers = {
        "calculator":     lambda a: tool_calculator(**a),
        "weather_lookup": lambda a: tool_weather_lookup(**a),
        "database_query": lambda a: tool_database_query(**a),
        "unit_converter": lambda a: tool_unit_converter(**a),
    }

    if tool_name not in dispatchers:
        return json.dumps({
            "success": False,
            "error": f"Unknown tool: '{tool_name}'. "
                     f"Available tools: {list(dispatchers.keys())}",
        })

    try:
        result = dispatchers[tool_name](args)
        return json.dumps(result)
    except TypeError as e:
        return json.dumps({
            "success": False,
            "error": f"Invalid arguments for '{tool_name}': {str(e)}",
        })
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Tool execution error: {str(e)}",
        })


# ─────────────────────────────────────────────────────────────────────────────
# Ground-truth answer extractor (for evaluation)
# ─────────────────────────────────────────────────────────────────────────────

def get_ground_truth(tool_name: str, args: Dict[str, Any]) -> Any:
    """Return the ground-truth answer for a tool call (used by evaluator)."""
    result_str = execute_tool(tool_name, args)
    result = json.loads(result_str)
    if not result.get("success", False):
        return None

    extractors = {
        "calculator":     lambda r: r["result"],
        "weather_lookup": lambda r: r["temperature"],
        "database_query": lambda r: r["results"],
        "unit_converter": lambda r: r["output_value"],
    }
    return extractors.get(tool_name, lambda r: r)(result)
