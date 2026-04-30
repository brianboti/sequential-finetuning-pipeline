from __future__ import annotations

import json
import re
from datetime import date, timedelta
from random import Random
from typing import Any


JSON_TASK_TYPES = (
    "json_extraction",
    "schema_constrained_generation",
    "exact_label_classification",
    "json_repair",
    "tool_call_argument_generation",
)

NAMES = (
    "Maya Chen",
    "Jordan Alvarez",
    "Priya Patel",
    "Leo Martinez",
    "Ava Thompson",
    "Noah Kim",
    "Sofia Garcia",
    "Ethan Brooks",
    "Grace Nguyen",
    "Daniel Rivera",
)

PRODUCTS = (
    "router",
    "smart thermostat",
    "fitness watch",
    "robot vacuum",
    "bluetooth speaker",
    "security camera",
)

ISSUES = (
    "disconnects every 20 minutes after the firmware update",
    "fails to sync data with the mobile app",
    "emits a loud clicking sound during startup",
    "drops Wi-Fi whenever two devices connect at once",
    "shows the wrong battery percentage after charging",
    "stops recording motion events overnight",
)

PRIORITIES = ("low", "medium", "high")
MEAL_TYPES = ("breakfast", "lunch", "dinner")
DIETS = ("vegetarian", "high-protein", "mediterranean", "gluten-free")
MAIN_COURSES = (
    {"name": "lentil quinoa bowl", "protein_grams": 24},
    {"name": "grilled tofu stir-fry", "protein_grams": 27},
    {"name": "salmon chickpea salad", "protein_grams": 31},
    {"name": "turkey avocado wrap", "protein_grams": 29},
    {"name": "greek yogurt parfait", "protein_grams": 21},
)
SIDES = (
    {"name": "cucumber tomato salad", "fiber_grams": 6},
    {"name": "roasted carrots", "fiber_grams": 5},
    {"name": "apple slices", "fiber_grams": 4},
    {"name": "steamed broccoli", "fiber_grams": 7},
    {"name": "mixed berries", "fiber_grams": 5},
)
DESSERTS = (
    {"name": "chia berry parfait", "sugar_grams": 9},
    {"name": "dark chocolate square", "sugar_grams": 6},
    {"name": "cinnamon baked pear", "sugar_grams": 11},
    {"name": "plain yogurt with walnuts", "sugar_grams": 7},
)
SENTIMENT_REVIEWS = (
    ("positive", 0.94, "The battery lasted all weekend and setup was effortless."),
    ("neutral", 0.72, "The speaker sounds clear, but setup took a while and the manual was vague."),
    ("negative", 0.96, "The laptop overheats in minutes and customer support never replied."),
    ("positive", 0.9, "Delivery was early, the packaging was sturdy, and the device worked immediately."),
    ("neutral", 0.67, "The meal tasted fine, but the portion size was smaller than expected."),
    ("negative", 0.92, "The app crashes every time I open settings and it erased my saved work."),
)
TOOL_CITIES = (
    ("Austin", "Texas"),
    ("San Antonio", "Texas"),
    ("Dallas", "Texas"),
    ("Houston", "Texas"),
    ("Chicago", "Illinois"),
)


def slugify(value: str) -> str:
    collapsed = re.sub(r"[^a-z0-9]+", ".", value.lower()).strip(".")
    return collapsed or "user"


def iso_date(day_offset: int) -> str:
    return (date(2026, 1, 1) + timedelta(days=day_offset)).isoformat()


def dump_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"))


def extraction_example(idx: int, split: str) -> dict[str, Any]:
    ticket_id = 4300 + idx
    name = NAMES[idx % len(NAMES)]
    product = PRODUCTS[(idx * 3) % len(PRODUCTS)]
    issue = ISSUES[(idx * 5) % len(ISSUES)]
    priority = PRIORITIES[idx % len(PRIORITIES)]
    created_at = iso_date(idx)
    email = f"{slugify(name)}{ticket_id}@example.com"
    schema = {
        "ticket_id": "string",
        "customer_name": "string",
        "date": "string",
        "product": "string",
        "issue": "string",
        "priority": "string",
        "contact": "string",
    }
    output = {
        "ticket_id": str(ticket_id),
        "customer_name": name,
        "date": created_at,
        "product": product,
        "issue": issue,
        "priority": priority,
        "contact": email,
    }
    return {
        "prompt_id": f"json_extract_{split}_{idx:03d}",
        "task_type": "json_extraction",
        "instruction": "Extract the customer support ticket details into JSON.",
        "input": (
            f"Support case #{ticket_id} from {name} on {created_at} about the {product}: "
            f"\"It {issue}.\" Priority is {priority}. Reply to {email}."
        ),
        "schema": schema,
        "reference_output": dump_json(output),
        "split": split,
        "metadata": {"source": "synthetic_seed_generator", "template": "support_ticket"},
    }


def schema_generation_example(idx: int, split: str) -> dict[str, Any]:
    meal_type = MEAL_TYPES[idx % len(MEAL_TYPES)]
    diet = DIETS[(idx * 2) % len(DIETS)]
    calories = 420 + (idx % 6) * 60
    main = MAIN_COURSES[(idx * 3) % len(MAIN_COURSES)]
    side = SIDES[(idx * 5) % len(SIDES)]
    dessert = DESSERTS[(idx * 7) % len(DESSERTS)]
    schema = {
        "meal_type": "string",
        "calories": "integer",
        "diet": "string",
        "main_course": {"name": "string", "protein_grams": "integer"},
        "side": {"name": "string", "fiber_grams": "integer"},
        "dessert": {"name": "string", "sugar_grams": "integer"},
    }
    output = {
        "meal_type": meal_type,
        "calories": calories,
        "diet": diet,
        "main_course": main,
        "side": side,
        "dessert": dessert,
    }
    return {
        "prompt_id": f"json_schema_{split}_{idx:03d}",
        "task_type": "schema_constrained_generation",
        "instruction": "Create a meal plan object that follows the required schema.",
        "input": (
            f"Build a {diet} {meal_type} around {calories} calories. "
            "Include one side and one dessert. Return JSON only."
        ),
        "schema": schema,
        "reference_output": dump_json(output),
        "split": split,
        "metadata": {"source": "synthetic_seed_generator", "template": "meal_plan"},
    }


def classification_example(idx: int, split: str) -> dict[str, Any]:
    label, confidence, review = SENTIMENT_REVIEWS[idx % len(SENTIMENT_REVIEWS)]
    schema = {"label": "string", "confidence": "number"}
    output = {"label": label, "confidence": round(confidence, 2)}
    return {
        "prompt_id": f"json_classify_{split}_{idx:03d}",
        "task_type": "exact_label_classification",
        "instruction": (
            "Classify the sentiment of the review using one of these labels: "
            "positive, neutral, negative. Return JSON only."
        ),
        "input": review,
        "schema": schema,
        "reference_output": dump_json(output),
        "split": split,
        "metadata": {"source": "synthetic_seed_generator", "template": "sentiment"},
    }


def malformed_order_json(payload: dict[str, Any]) -> str:
    items = ", ".join(f"'{item}'" for item in payload["items"])
    shipped = "yes" if payload["shipped"] else "no"
    return (
        "{"
        f"customer: '{payload['customer']}', "
        f"order_total: {payload['order_total']}, "
        f"items: [{items},], "
        f"shipped: {shipped}"
        "}"
    )


def repair_example(idx: int, split: str) -> dict[str, Any]:
    customer = NAMES[(idx * 4) % len(NAMES)]
    order_total = round(18.5 + (idx % 8) * 7.25, 2)
    item_a = ("tea", "mug", "lamp", "notebook", "cable")[idx % 5]
    item_b = ("filter", "plate", "charger", "pen set", "case")[(idx * 3) % 5]
    payload = {
        "customer": customer,
        "order_total": order_total,
        "items": [item_a, item_b],
        "shipped": idx % 2 == 0,
    }
    schema = {
        "customer": "string",
        "order_total": "number",
        "items": ["string"],
        "shipped": "boolean",
    }
    return {
        "prompt_id": f"json_repair_{split}_{idx:03d}",
        "task_type": "json_repair",
        "instruction": "Repair the malformed JSON and return the corrected version only.",
        "input": malformed_order_json(payload),
        "schema": schema,
        "reference_output": dump_json(payload),
        "split": split,
        "metadata": {"source": "synthetic_seed_generator", "template": "repair_order"},
    }


def tool_call_example(idx: int, split: str) -> dict[str, Any]:
    scenario = idx % 5
    city, state = TOOL_CITIES[idx % len(TOOL_CITIES)]
    day = iso_date(90 + idx)
    if scenario == 0:
        schema = {
            "tool": "string",
            "arguments": {"city": "string", "state": "string", "date": "string", "unit": "string"},
        }
        output = {
            "tool": "weather_lookup",
            "arguments": {"city": city, "state": state, "date": day, "unit": "fahrenheit"},
        }
        user_input = f"Get the weather forecast for {city}, {state} on {day} in Fahrenheit."
    elif scenario == 1:
        schema = {
            "tool": "string",
            "arguments": {
                "title": "string",
                "date": "string",
                "start_time": "string",
                "duration_minutes": "integer",
                "location": "string",
            },
        }
        output = {
            "tool": "create_calendar_event",
            "arguments": {
                "title": f"Project sync {idx + 1}",
                "date": day,
                "start_time": "14:00",
                "duration_minutes": 45,
                "location": f"{city} office",
            },
        }
        user_input = (
            f"Schedule a 45 minute event called Project sync {idx + 1} on {day} at 2:00 PM in the {city} office."
        )
    elif scenario == 2:
        schema = {
            "tool": "string",
            "arguments": {
                "title": "string",
                "date": "string",
                "time": "string",
                "channel": "string",
            },
        }
        output = {
            "tool": "set_reminder",
            "arguments": {
                "title": f"Submit budget draft {idx + 1}",
                "date": day,
                "time": "09:00",
                "channel": "email",
            },
        }
        user_input = f"Remind me by email at 9:00 AM on {day} to submit budget draft {idx + 1}."
    elif scenario == 3:
        schema = {
            "tool": "string",
            "arguments": {
                "city": "string",
                "state": "string",
                "cuisine": "string",
                "party_size": "integer",
                "price_tier": "string",
            },
        }
        output = {
            "tool": "search_restaurants",
            "arguments": {
                "city": city,
                "state": state,
                "cuisine": "thai",
                "party_size": 4,
                "price_tier": "$$",
            },
        }
        user_input = f"Find a $$ Thai restaurant in {city}, {state} for 4 people."
    else:
        schema = {
            "tool": "string",
            "arguments": {"carrier": "string", "tracking_number": "string"},
        }
        tracking_number = f"TRK{idx:05d}"
        output = {
            "tool": "track_package",
            "arguments": {"carrier": "UPS", "tracking_number": tracking_number},
        }
        user_input = f"Track my UPS package with tracking number {tracking_number}."

    return {
        "prompt_id": f"json_tool_{split}_{idx:03d}",
        "task_type": "tool_call_argument_generation",
        "instruction": "Create the JSON tool-call object with named arguments only.",
        "input": user_input,
        "schema": schema,
        "reference_output": dump_json(output),
        "split": split,
        "metadata": {"source": "synthetic_seed_generator", "template": "tool_call"},
    }


GENERATORS = {
    "json_extraction": extraction_example,
    "schema_constrained_generation": schema_generation_example,
    "exact_label_classification": classification_example,
    "json_repair": repair_example,
    "tool_call_argument_generation": tool_call_example,
}


def generate_json_seed_rows(
    train_per_task: int = 200,
    eval_per_task: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = Random(seed)
    rows: list[dict[str, Any]] = []
    for task_type in JSON_TASK_TYPES:
        generator = GENERATORS[task_type]
        for idx in range(train_per_task):
            rows.append(generator(idx, "train"))
        for idx in range(eval_per_task):
            rows.append(generator(train_per_task + idx, "eval"))
    rng.shuffle(rows)
    return rows
