"""Run the three test items in v1 and v2 and total the numbers for the DEV post.

Safe check, no model, no keys, nothing sent to Sentry:
    python3 run_all.py --dry-run

Live runs, after Sentry and Gemini are ready. Keys come from the
environment, never from chat:
    SENTRY_DSN=... GEMINI_API_KEY=... python3 run_all.py --out live-results.json

Each of the six runs is a separate agent.py process, so Sentry is
initialised and flushed per run. Totals match the placeholders in
dev-post-draft-en.txt, model calls, tool calls, input tokens,
output tokens and run time, separately for v1 and v2.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOTAL_KEYS = ["model_calls", "tool_calls", "tool_errors", "cache_hits",
              "input_tokens", "output_tokens", "duration_seconds"]


def run_one(item: dict, version: str, dry_run: bool) -> dict:
    cmd = [sys.executable, str(HERE / "agent.py"),
           "--version", version,
           "--item-json", json.dumps(item),
           "--conversation-id", f"sentry-challenge-{version}-{item.get('case', 'item')}"]
    if dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if proc.returncode != 0:
        raise SystemExit(f"{version} {item.get('case')} failed:\n{proc.stderr.strip()}")
    result = json.loads(proc.stdout)
    result["case"] = item.get("case")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all Sentry challenge test items")
    parser.add_argument("--dry-run", action="store_true", help="tools only, no model, no keys")
    parser.add_argument("--items", default=str(HERE / "test_items.json"))
    parser.add_argument("--out", default=None, help="write full results JSON to this file")
    args = parser.parse_args()

    if not args.dry_run:
        missing = [name for name in ("SENTRY_DSN",) if not os.environ.get(name)]
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            missing.append("GEMINI_API_KEY")
        if missing:
            raise SystemExit("Not ready for live runs, missing in environment: "
                             + ", ".join(missing)
                             + ". Use --dry-run for a safe check.")

    items = json.loads(Path(args.items).read_text(encoding="utf-8"))
    runs = []
    totals = {}
    for version in ("v1", "v2"):
        totals[version] = {key: 0 for key in TOTAL_KEYS}
        for item in items:
            result = run_one(item, version, args.dry_run)
            runs.append(result)
            stats = result.get("stats", {})
            for key in TOTAL_KEYS:
                value = result.get(key, stats.get(key, 0)) or 0
                totals[version][key] = round(totals[version][key] + value, 3)

    summary = {"mode": "dry-run, no model called" if args.dry_run else "live",
               "items": [item.get("case") for item in items],
               "totals": totals, "runs": runs}
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mode", "items", "totals")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
