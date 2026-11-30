"""Natural-language request planner.

A deterministic regex planner always runs. If an OpenAI key is configured an LLM may
refine the *tool arguments only* (never the numbers); every plan is validated against
the actual list of ZIPs, categories, panels and layers before it is applied.
"""
from __future__ import annotations

import json
import re

import pandas as pd

ANY = "Any covered crime"
PANELS = ["Overview", "Trend analysis", "Breakdown", "Forecast", "AI analyst", "Model quality"]
LAYERS = ["Daily forecast", "7-day forecast", "Historical density", "Historical rate per 1,000"]
MAX_COMPARE = 6
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SYNONYMS = {
    "car theft": "Motor vehicle theft", "auto theft": "Motor vehicle theft", "vehicle theft": "Motor vehicle theft",
    "stolen car": "Motor vehicle theft", "break-in": "Theft from a vehicle / vehicle parts",
    "car break": "Theft from a vehicle / vehicle parts", "catalytic": "Theft from a vehicle / vehicle parts",
    "dui": "Driving under the influence", "dwi": "Driving under the influence",
    "homicide": "Murder / nonnegligent manslaughter", "murder": "Murder / nonnegligent manslaughter",
    "shooting": "Shooting / firearm discharge", "assault": "Assault / intimidation",
    "drunk": "Public intoxication", "graffiti": "Vandalism",
}
WEEK_RE = re.compile(r"\b(next|coming|this)\s+(week|seven days|7 days)\b|\b(seven|7)[- ]day\b|\bweek(ly)?\b|week ahead")
RANK_RE = re.compile(r"\b(top|highest|riskiest|worst|most)\b.*\b(zips?|areas?|neighbou?rhoods?|places|locations)\b|\brank\b")
MODEL_RE = re.compile(r"reliab|accura|model quality|calibrat|how good|trust")


def plan_request(question: str, ctx: dict) -> dict:
    """ctx: categories, area, category, forecast_day (date), now (Timestamp), start, end (Timestamps)."""
    q = question.lower()
    codes = list(dict.fromkeys(re.findall(r"(?<![0-9])[0-9]{5}(?![0-9])", question)))
    if codes:
        area = codes[0]
    elif re.search(r"\b(dallas|county|all areas|citywide|all zips?)\b", q) or RANK_RE.search(q):
        area = "All Dallas County"
    else:
        area = ctx["area"]

    categories = ctx["categories"]
    category = ctx["category"]
    if re.search(r"\b(any|all|overall|total)\b.{0,12}\b(crime|events|incidents)\b", q) and ANY in categories:
        category = ANY
    else:
        hit = next((c for c in sorted(categories, key=len, reverse=True) if c.lower() in q), None)
        if hit is None:
            hit = next((v for k, v in SYNONYMS.items() if k in q and v in categories), None)
        category = hit or category

    now, start, end = pd.Timestamp(ctx["now"]), pd.Timestamp(ctx["start"]), pd.Timestamp(ctx["end"])
    date = pd.Timestamp(ctx["forecast_day"])
    if "day after tomorrow" in q:
        date = now + pd.Timedelta(days=2)
    elif "tomorrow" in q:
        date = now + pd.Timedelta(days=1)
    elif "today" in q:
        date = now
    else:
        for i, name in enumerate(WEEKDAYS):
            if re.search(rf"\b{name}\b", q):
                match = [d for d in pd.date_range(start, end) if d.dayofweek == i]
                if match:
                    date = match[0]
                break
    explicit = re.search(r"\b\d{4}-\d{2}-\d{2}\b", q)
    if explicit:
        date = pd.Timestamp(explicit.group())

    horizon = "week" if WEEK_RE.search(q) else "day"
    top = 0
    if RANK_RE.search(q):
        n = re.search(r"\b(?:top|highest|riskiest|worst)\s*(\d{1,2})\b", q)
        top = min(25, max(3, int(n.group(1)))) if n else 10
    compare = codes[:MAX_COMPARE] if len(codes) >= 2 else []

    if MODEL_RE.search(q):
        panel = "Model quality"
    else:
        panel = "AI analyst"
    if re.search(r"per capita|per 1,?000|\brate\b", q):
        layer = LAYERS[3]
    elif "histor" in q and not re.search(r"forecast|predict|future|next", q):
        layer = LAYERS[2]
    elif horizon == "week":
        layer = LAYERS[1]
    else:
        layer = LAYERS[0]
    return dict(area=area, category=category, date=str(date.date()), panel=panel, layer=layer,
                compare=compare, horizon=horizon, top=top)


def validate_plan(plan: dict, all_zips: list, categories: list, start, end):
    """Return (clean_plan, note). Raises ValueError for unsupported requests."""
    plan = dict(plan)
    area, compare = plan["area"], list(plan.get("compare") or [])
    if area not in list(all_zips) + ["All Dallas County"] or any(z not in all_zips for z in compare):
        raise ValueError("That ZIP is outside the mapped Dallas County area.")
    if plan["category"] not in categories or plan["panel"] not in PANELS or plan["layer"] not in LAYERS:
        raise ValueError("Unsupported analytical request.")
    plan["horizon"] = plan.get("horizon") if plan.get("horizon") in ("day", "week") else "day"
    plan["top"] = int(plan.get("top") or 0)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    date, note = pd.Timestamp(plan["date"]).normalize(), ""
    if not start <= date <= end:
        note = (f"{date.date()} is outside the forecast window ({start.date()} to {end.date()}), "
                f"so I used {max(start, min(date, end)).date()}.")
        date = max(start, min(date, end))
    plan["date"] = str(date.date())
    return plan, note


LLM_SCHEMA = {
    "type": "object",
    "properties": {"area": {"type": "string"}, "category": {"type": "string"}, "date": {"type": "string"},
                   "panel": {"type": "string"}, "layer": {"type": "string"},
                   "compare": {"type": "array", "items": {"type": "string"}},
                   "horizon": {"type": "string", "enum": ["day", "week"]}, "top": {"type": "integer"}},
    "required": ["area", "category", "date", "panel", "layer", "compare", "horizon", "top"],
    "additionalProperties": False,
}


def llm_plan(question: str, fallback: dict, ctx: dict, api_key: str, model: str = "gpt-4.1-mini") -> dict:
    """Optional LLM refinement of tool arguments. Raises on any failure (caller falls back)."""
    import requests
    system = (f"Choose analytical tool arguments only. Today is {pd.Timestamp(ctx['now']).date()}. "
              f"Current plan {fallback}. Categories {ctx['categories']}. Area must be a ZIP or 'All Dallas County'. "
              f"Panel one of {PANELS}. Layer one of {LAYERS}. Date ISO. horizon 'day' or 'week'. "
              "top = number of ZIPs to rank, 0 if not a ranking question. Never invent predictions.")
    r = requests.post(
        "https://api.openai.com/v1/chat/completions", headers={"Authorization": "Bearer " + api_key}, timeout=35,
        json={"model": model, "messages": [{"role": "system", "content": system},
                                           {"role": "user", "content": question[:300]}],
              "tools": [{"type": "function", "function": {"name": "analyze_area", "description": "Run geographic and statistical analysis",
                                                          "parameters": LLM_SCHEMA, "strict": True}}],
              "tool_choice": {"type": "function", "function": {"name": "analyze_area"}}})
    r.raise_for_status()
    args = json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
    return {**fallback, **args}
