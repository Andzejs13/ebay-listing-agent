# eBay Listing Draft Agent, traced with Sentry

A small agent that prepares a draft eBay listing from synthetic item
details. It never touches a real listing. Built for the Sentry Agent
Tracing Challenge.

Tools the model can call: `check_title`, `estimate_uk_shipping`
(planning classification only, not a live carrier price), `check_price`,
`missing_fields`.

## Versions compared

- v1: long prompt, no tool cache, 8 step limit.
- v2: short prompt, each tool at most once, tool-result cache, 4 step limit.

Measured on three synthetic items with Gemini `gemini-3.5-flash-lite`:
v1 used 15 model calls, 14,919 tokens, 34.85 s total.
v2 used 6 model calls, 4,340 tokens, 8.65 s total.
Tool calls were 12 in both, tool errors 0, cache hits 0.

## Run without keys (dry run, tools only)

    pip install -r requirements.txt
    python3 run_all.py --dry-run
    python3 -m pytest test_agent.py   # or: python3 test_agent.py

## Run live with your own keys

You need your own Sentry project (Python, tracing on) and your own
Gemini API key. Nothing in this export contains a key or a DSN.

    export SENTRY_DSN="your own DSN from Sentry project settings"
    export GEMINI_API_KEY="your own Gemini API key"
    export GEMINI_MODEL="gemini-3.5-flash-lite"
    python3 live_rest.py  # benchmark-style REST runner, sends traces to your project
    # Optional alternate SDK-based runner:
    python3 run_all.py --out live-results.json

`agent.py` uses the Google GenAI SDK and Sentry Google GenAI
integration. `live_rest.py` is the variant used for the measured runs:
it calls the Gemini REST API and records manual `gen_ai.chat` spans with
token usage from the API `usageMetadata`, plus `gen_ai.execute_tool`
spans per tool call. In the measured setup the key was held by a secure
connector. The public REST runner swaps only the original connector authentication for a standard environment-provided API key and defaults to the measured model. Its tool loop is unchanged. The live benchmark figures are historical, not a new run of the portable export.

## Important limitations

- This is a synthetic tracing benchmark, not a production eBay integration. The measured title validator used a 140-character threshold; the actual [eBay listing title limit](https://www.developer.ebay.com/api-docs/user-guides/static/trading-user-guide/listing-title.html) is 80. The original tool and prompt were preserved for benchmark transparency. Do not use their output as an actual listing without correcting and validating the title.
- Live runs transmit synthetic prompt/tool data to Gemini and Sentry. Do not submit private or real customer data. The original benchmark enabled detailed tracing and stored tool inputs/results; disable or redact this before production use.
- Model responses and free-tier limits vary; reported timings/tokens are from the measured six runs and are not guaranteed.

## Notes

- Free-tier Gemini can return HTTP 429. The runner waits and retries.
- `gemini-3.8-flash` timed out on the free tier during this work, so
  the measured model was `gemini-3.5-flash-lite`.
- Test items in `test_items.json` are synthetic examples.
