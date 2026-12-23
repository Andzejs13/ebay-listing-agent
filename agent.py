"""eBay listing draft agent, instrumented for Sentry Agent Tracing.

Baseline (v1) and optimised (v2) share the same tools and model loop.
The only differences are the ones we want to measure in Sentry traces:
v1 has a long prompt, no tool cache and a high step limit.
v2 has a short prompt, a tool-result cache and a low step limit.

Run without any keys:
    python3 agent.py --dry-run --item sample_item.json

Run for real (keys come from the environment, never from chat):
    SENTRY_DSN=... GEMINI_API_KEY=... python3 agent.py --version v1 --item sample_item.json
    SENTRY_DSN=... GEMINI_API_KEY=... python3 agent.py --version v2 --item sample_item.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import time
import uuid
from pathlib import Path

AGENT_NAME = "eBay Draft Agent"
DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


# ---------------------------------------------------------------- tools
# Plain functions with type hints and docstrings, so google-genai can
# build their declarations and Sentry can trace each execution.

def check_title(title: str) -> dict:
    """Check an eBay listing title for length and obvious problems.

    Args:
        title: The proposed listing title.
    """
    problems = []
    if len(title) > 140:
        problems.append(f"title is {len(title)} characters, eBay limit is 140")
    if len(title) < 20:
        problems.append("title is very short, add brand, size and key detail")
    if title.isupper():
        problems.append("title is all caps")
    words = re.findall(r"[A-Za-z0-9]+", title.lower())
    repeated = sorted({w for w in words if words.count(w) > 2})
    if repeated:
        problems.append(f"repeated words look like keyword stuffing: {', '.join(repeated)}")
    return {"length": len(title), "limit": 140, "problems": problems, "ok": not problems}


def estimate_uk_shipping(weight_kg: float, longest_side_cm: float) -> dict:
    """Classify a UK parcel by weight and size for a shipping estimate.

    This is a planning classification only, not a live carrier price.
    Check the actual price with the carrier or in eBay before listing.

    Args:
        weight_kg: Packed weight in kilograms.
        longest_side_cm: Longest side of the packed parcel in centimetres.
    """
    if weight_kg <= 0 or longest_side_cm <= 0:
        raise ValueError("weight and size must be positive")
    if weight_kg <= 1 and longest_side_cm <= 45:
        parcel_class = "small parcel"
    elif weight_kg <= 5 and longest_side_cm <= 61:
        parcel_class = "medium parcel"
    elif weight_kg <= 15 and longest_side_cm <= 120:
        parcel_class = "large parcel"
    else:
        parcel_class = "oversize, needs a courier quote"
    return {
        "parcel_class": parcel_class,
        "weight_kg": weight_kg,
        "longest_side_cm": longest_side_cm,
        "note": "planning estimate only, verify the live price before listing",
    }


def check_price(price_gbp: float, condition: str) -> dict:
    """Sanity-check a proposed listing price in GBP.

    Args:
        price_gbp: Proposed price in pounds.
        condition: Item condition, for example new, used or for parts.
    """
    problems = []
    if price_gbp <= 0:
        problems.append("price must be above zero")
    if condition.strip().lower() in {"for parts", "spares or repairs"} and price_gbp > 200:
        problems.append("high price for a for-parts item, double-check")
    return {"price_gbp": price_gbp, "condition": condition, "problems": problems, "ok": not problems}


def missing_fields(item_json: str) -> dict:
    """List listing fields that are still missing for an item.

    Args:
        item_json: The item details as a JSON string.
    """
    item = json.loads(item_json)
    required = ["brand", "size", "condition", "defects", "measurements", "price_gbp", "weight_kg"]
    missing = [f for f in required if item.get(f) in (None, "", [])]
    return {"missing": missing, "ready_to_draft": not missing}


TOOLS = {
    "check_title": check_title,
    "estimate_uk_shipping": estimate_uk_shipping,
    "check_price": check_price,
    "missing_fields": missing_fields,
}


# ---------------------------------------------------------------- sentry

class _NoopSpan:
    status = "ok"

    def set_attribute(self, *_args):
        pass


@contextlib.contextmanager
def _span(name: str, attributes: dict):
    try:
        import sentry_sdk
    except ImportError:
        yield _NoopSpan()
        return
    if not os.environ.get("SENTRY_DSN"):
        yield _NoopSpan()
        return
    with sentry_sdk.start_span(name=name, attributes=attributes) as span:
        yield span


def init_sentry(version: str) -> bool:
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        return False
    import sentry_sdk
    from sentry_sdk.integrations.google_genai import GoogleGenAIIntegration

    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment=os.environ.get("SENTRY_ENVIRONMENT", "local"),
        release=f"ebay-draft-agent@{version}",
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[GoogleGenAIIntegration()],
    )
    return True


def run_tool(name: str, args: dict, cache: dict | None, stats: dict) -> dict:
    """Execute one tool inside a gen_ai.execute_tool span."""
    cache_key = json.dumps([name, args], sort_keys=True)
    if cache is not None and cache_key in cache:
        stats["cache_hits"] += 1
        return cache[cache_key]
    stats["tool_calls"] += 1
    with _span(
        f"execute_tool {name}",
        {
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.tool.name": name,
            "gen_ai.tool.call.arguments": json.dumps(args),
        },
    ) as span:
        try:
            if name not in TOOLS:
                raise ValueError(f"unknown tool: {name}")
            result = TOOLS[name](**args)
        except Exception as exc:
            stats["tool_errors"] += 1
            span.status = "error"
            span.set_attribute("error.type", type(exc).__name__)
            span.set_attribute("sentry.status.message", repr(exc))
            result = {"error": f"{type(exc).__name__}: {exc}"}
        span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
    if cache is not None:
        cache[cache_key] = result
    return result


# ---------------------------------------------------------------- prompts

PROMPT_V1 = """You are an assistant that prepares a draft eBay listing.
Read the item details carefully. Use the available tools to check the
title, estimate UK shipping, check the price and find missing fields.
Call tools as often as you need to be sure. Explain your reasoning in
detail before each tool call, repeat the item details in your reply,
and at the end write a full listing draft with a title, a long
description, bullet points, shipping notes and a list of anything
that is still missing. Be thorough and do not leave anything out."""

PROMPT_V2 = """Prepare a draft eBay listing from the item details.
Call each needed tool at most once: check_title, estimate_uk_shipping,
check_price, missing_fields. Then reply with a title of at most 140
characters, a short description, and the missing fields list. Nothing else."""


# ---------------------------------------------------------------- runs

def dry_run(item: dict, version: str) -> dict:
    """No model, no keys. Runs the tools once so the logic can be checked."""
    stats = {"model_calls": 0, "tool_calls": 0, "tool_errors": 0, "cache_hits": 0}
    cache = {} if version == "v2" else None
    title = " ".join(str(item.get(k, "")) for k in ("brand", "title_hint", "size")).strip()
    results = {
        "check_title": run_tool("check_title", {"title": title}, cache, stats),
        "estimate_uk_shipping": run_tool(
            "estimate_uk_shipping",
            {"weight_kg": float(item.get("weight_kg", 0)), "longest_side_cm": float(item.get("longest_side_cm", 0))},
            cache, stats,
        ),
        "check_price": run_tool(
            "check_price",
            {"price_gbp": float(item.get("price_gbp", 0)), "condition": str(item.get("condition", ""))},
            cache, stats,
        ),
        "missing_fields": run_tool("missing_fields", {"item_json": json.dumps(item)}, cache, stats),
    }
    return {"mode": "dry-run, no model called", "version": version, "title": title, "tools": results, "stats": stats}


def live_run(item: dict, version: str, model: str, conversation_id: str) -> dict:
    from google import genai
    from google.genai import types

    stats = {"model_calls": 0, "tool_calls": 0, "tool_errors": 0, "cache_hits": 0,
             "input_tokens": 0, "output_tokens": 0}
    cache = {} if version == "v2" else None
    max_steps = 4 if version == "v2" else 8
    prompt = PROMPT_V2 if version == "v2" else PROMPT_V1

    try:
        from sentry_sdk.ai import set_conversation_id

        set_conversation_id(conversation_id)
    except ImportError:
        pass

    client = genai.Client()  # reads GEMINI_API_KEY from the environment
    contents = [types.Content(role="user", parts=[types.Part(text=json.dumps(item))])]
    config = types.GenerateContentConfig(
        system_instruction=prompt,
        tools=list(TOOLS.values()),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    final_text = ""
    with _span(
        f"invoke_agent {AGENT_NAME}",
        {
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": AGENT_NAME,
            "gen_ai.request.model": model,
            "gen_ai.input.messages": json.dumps(
                [{"role": "user", "parts": [{"type": "text", "content": json.dumps(item)}]}]
            ),
        },
    ) as agent_span:
        for _step in range(max_steps):
            stats["model_calls"] += 1
            response = client.models.generate_content(model=model, contents=contents, config=config)
            usage = getattr(response, "usage_metadata", None)
            if usage is not None:
                stats["input_tokens"] += getattr(usage, "prompt_token_count", 0) or 0
                stats["output_tokens"] += getattr(usage, "candidates_token_count", 0) or 0
            calls = response.function_calls or []
            if not calls:
                final_text = response.text or ""
                break
            contents.append(response.candidates[0].content)
            parts = []
            for call in calls:
                result = run_tool(call.name, dict(call.args or {}), cache, stats)
                parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
            contents.append(types.Content(role="user", parts=parts))
        else:
            final_text = f"Stopped at the {max_steps} step limit without a final draft."
        agent_span.set_attribute("gen_ai.output.messages", json.dumps(
            [{"role": "assistant", "parts": [{"type": "text", "content": final_text}]}]
        ))
        agent_span.set_attribute("gen_ai.usage.input_tokens", stats["input_tokens"])
        agent_span.set_attribute("gen_ai.usage.output_tokens", stats["output_tokens"])

    return {"mode": "live", "version": version, "model": model,
            "conversation_id": conversation_id, "draft": final_text, "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=AGENT_NAME)
    parser.add_argument("--item", default="sample_item.json")
    parser.add_argument("--item-json", default=None, help="item details as a JSON string, overrides --item")
    parser.add_argument("--version", choices=["v1", "v2"], default="v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dry-run", action="store_true", help="run tools only, no model, no keys")
    parser.add_argument("--conversation-id", default=None)
    args = parser.parse_args()

    item = json.loads(args.item_json) if args.item_json else json.loads(Path(args.item).read_text(encoding="utf-8"))
    started = time.time()
    if args.dry_run:
        result = dry_run(item, args.version)
    else:
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise SystemExit("GEMINI_API_KEY is not set. Use --dry-run, or set the key in the environment.")
        tracing = init_sentry(args.version)
        try:
            result = live_run(item, args.version, args.model, args.conversation_id or str(uuid.uuid4()))
        finally:
            if tracing:
                # Short-lived script. Flush so the trace is sent before exit.
                import sentry_sdk

                sentry_sdk.flush(timeout=5.0)
        result["sentry_tracing"] = tracing
    result["duration_seconds"] = round(time.time() - started, 3)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
