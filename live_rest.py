"""Live runs via Gemini REST using the reader's own environment credentials.

Same tools, prompts and step limits as agent.py. Model calls go to
generativelanguage.googleapis.com with an API key supplied via the GEMINI_API_KEY environment variable. Sentry spans are
manual: invoke_agent transaction, gen_ai.chat per model call with token
usage from usageMetadata, execute_tool per tool call.
"""
from __future__ import annotations
import json, os, sys, time, urllib.request, urllib.error, uuid
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent import TOOLS, PROMPT_V1, PROMPT_V2, AGENT_NAME, run_tool

MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
DECLS = [
 {"name":"check_title","description":"Check an eBay listing title for length and obvious problems.","parameters":{"type":"OBJECT","properties":{"title":{"type":"STRING"}},"required":["title"]}},
 {"name":"estimate_uk_shipping","description":"Classify a UK parcel by weight and size for a shipping estimate. Planning classification only, not a live carrier price.","parameters":{"type":"OBJECT","properties":{"weight_kg":{"type":"NUMBER"},"longest_side_cm":{"type":"NUMBER"}},"required":["weight_kg","longest_side_cm"]}},
 {"name":"check_price","description":"Sanity-check a proposed listing price in GBP.","parameters":{"type":"OBJECT","properties":{"price_gbp":{"type":"NUMBER"},"condition":{"type":"STRING"}},"required":["price_gbp","condition"]}},
 {"name":"missing_fields","description":"List listing fields that are still missing for an item given as a JSON string.","parameters":{"type":"OBJECT","properties":{"item_json":{"type":"STRING"}},"required":["item_json"]}},
]

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a): raise RuntimeError("redirect refused")

def gemini(payload):
    for attempt in range(6):
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
            data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type":"application/json"})
        req.add_header("x-goog-api-key", os.environ["GEMINI_API_KEY"])
        try:
            with urllib.request.build_opener(NoRedirect()).open(req, timeout=120) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = 25 * (attempt + 1)
            print(f"429 rate limit, waiting {wait}s", flush=True)
            time.sleep(wait)
        except Exception as e:
            if attempt == 5:
                raise
            wait = 15 * (attempt + 1)
            print(f"connection error {type(e).__name__}, waiting {wait}s", flush=True)
            time.sleep(wait)

def live(item, version):
    import sentry_sdk
    stats = {"model_calls":0,"tool_calls":0,"tool_errors":0,"cache_hits":0,"input_tokens":0,"output_tokens":0,"thoughts_tokens":0,"total_tokens":0}
    cache = {} if version=="v2" else None
    max_steps = 4 if version=="v2" else 8
    prompt = PROMPT_V2 if version=="v2" else PROMPT_V1
    conv = f"sentry-challenge-{version}-{item.get('case','item')}-{uuid.uuid4().hex[:8]}"
    try:
        from sentry_sdk.ai import set_conversation_id
        set_conversation_id(conv)
    except Exception:
        pass
    sentry_sdk.new_trace()
    contents = [{"role":"user","parts":[{"text":json.dumps(item)}]}]
    final = ""
    started = time.time()
    with sentry_sdk.start_span(name=f"invoke_agent {AGENT_NAME}", attributes={"sentry.op":"gen_ai.invoke_agent"}) as txn:
        txn.set_attribute("gen_ai.operation.name","invoke_agent")
        txn.set_attribute("gen_ai.agent.name",AGENT_NAME)
        txn.set_attribute("gen_ai.request.model",MODEL)
        txn.set_attribute("gen_ai.conversation.id",conv)
        txn.set_attribute("agent.version",version)
        txn.set_attribute("test.case",item.get("case",""))
        trace_id = txn.trace_id
        for step in range(max_steps):
            payload = {"systemInstruction":{"parts":[{"text":prompt}]},
                       "contents":contents,
                       "tools":[{"functionDeclarations":DECLS}]}
            stats["model_calls"] += 1
            with sentry_sdk.start_span(name=f"chat {MODEL}", attributes={"sentry.op":"gen_ai.chat"}) as span:
                span.set_attribute("gen_ai.operation.name","chat")
                span.set_attribute("gen_ai.request.model",MODEL)
                span.set_attribute("gen_ai.agent.name",AGENT_NAME)
                span.set_attribute("gen_ai.conversation.id",conv)
                resp = gemini(payload)
                usage = resp.get("usageMetadata",{})
                inp = usage.get("promptTokenCount",0) or 0
                out = usage.get("candidatesTokenCount",0) or 0
                tho = usage.get("thoughtsTokenCount",0) or 0
                tot = usage.get("totalTokenCount",0) or 0
                stats["input_tokens"]+=inp; stats["output_tokens"]+=out
                stats["thoughts_tokens"]+=tho; stats["total_tokens"]+=tot
                span.set_attribute("gen_ai.usage.input_tokens",inp)
                span.set_attribute("gen_ai.usage.output_tokens",out)
                if tho: span.set_attribute("gen_ai.usage.thoughts_tokens",tho)
                span.set_attribute("gen_ai.response.model",resp.get("modelVersion",MODEL))
            cand = (resp.get("candidates") or [{}])[0]
            content = cand.get("content", {"role":"model","parts":[]})
            parts = content.get("parts",[])
            calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not calls:
                final = "".join(p.get("text","") for p in parts)
                break
            contents.append(content)
            fr = []
            for call in calls:
                result = run_tool(call["name"], dict(call.get("args") or {}), cache, stats)
                fr.append({"functionResponse":{"name":call["name"],"response":{"result":result}}})
            contents.append({"role":"user","parts":fr})
        else:
            final = f"Stopped at the {max_steps} step limit without a final draft."
        txn.set_attribute("gen_ai.usage.input_tokens",stats["input_tokens"])
        txn.set_attribute("gen_ai.usage.output_tokens",stats["output_tokens"])
    return {"case":item.get("case"),"version":version,"model":MODEL,"conversation_id":conv,
            "trace_id":trace_id,"duration_seconds":round(time.time()-started,3),
            "stats":stats,"draft":final}

def main():
    import sentry_sdk
    dsn = os.environ["SENTRY_DSN"]
    sentry_sdk.init(dsn=dsn, traces_sample_rate=1.0, environment="local",
                    release="ebay-draft-agent@live-rest",
                    data_collection={"gen_ai":{"inputs":True,"outputs":True}})
    here = os.path.dirname(os.path.abspath(__file__))
    items = json.load(open(os.path.join(here,"test_items.json")))
    runs, totals = [], {}
    try:
        for version in ("v1","v2"):
            totals[version] = {"model_calls":0,"tool_calls":0,"tool_errors":0,"cache_hits":0,
                               "input_tokens":0,"output_tokens":0,"thoughts_tokens":0,"total_tokens":0,"duration_seconds":0}
            for item in items:
                r = live(item, version)
                runs.append(r)
                for k in totals[version]:
                    totals[version][k] = round(totals[version][k] + (r["duration_seconds"] if k=="duration_seconds" else r["stats"].get(k,0)),3)
                time.sleep(12)
                print(version, r["case"], "trace", r["trace_id"], r["stats"], r["duration_seconds"], flush=True)
    finally:
        sentry_sdk.flush(timeout=10.0)
    out = {"mode":"live","model":MODEL,"totals":totals,"runs":runs}
    path = os.path.join(here,"live-results.json")
    json.dump(out, open(path,"w"), indent=2, ensure_ascii=False)
    print(json.dumps({"totals":totals,"traces":[{"version":r["version"],"case":r["case"],"trace_id":r["trace_id"]} for r in runs]},indent=2))

if __name__ == "__main__":
    main()
