#!/usr/bin/env python3
"""Advanced black-box probes for dsbg10 /v1/responses beyond the basic e2e suite."""
import json, time, urllib.request, urllib.error
BASE = "http://127.0.0.1:9527/v1/responses"
MODEL = "yuelan_qwen_opus_asr_gx_20260421"
passed = failed = 0

def call(payload, method="POST", url=BASE, expect=200):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=240) as r:
            status = r.status; body = r.read()
    except urllib.error.HTTPError as e:
        status = e.code; body = e.read()
    value = json.loads(body)
    return status, value

def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1; print("PASS", name, detail[:250])
    else:
        failed += 1; print("FAIL", name, detail[:800]); print("  RESPONSE", json.dumps(detail if not isinstance(detail,str) else detail)[:1500])

def texts(r):
    out=[]
    for i in r.get("output",[]):
        if i.get("type")=="message":
            for c in i.get("content",[]):
                if c.get("type")=="output_text": out.append(c.get("text",""))
    return "".join(out)

# 1 reasoning summary + encrypted-only replay
s,r = call({"model":MODEL,"input":"What is 2+2? Think briefly, then answer with the number.","reasoning":{"effort":"low","summary":"auto"},"include":["reasoning.encrypted_content"],"store":False,"temperature":0,"max_output_tokens":1024})
rs=[o for o in r.get("output",[]) if o.get("type")=="reasoning"]
check("reasoning_summary_item", s==200 and r.get("status")=="completed" and len(rs)>=1 and rs[0].get("summary") and rs[0]["summary"][0].get("text") and rs[0].get("encrypted_content"), f"status={r.get('status')} types={[o.get('type') for o in r.get('output',[])]} parse={str(r)[:300]}")
if rs and r.get("status")=="completed":
    blob=rs[0]["encrypted_content"]
    inp=[{"role":"user","content":"What is 2+2? Think briefly, then answer with the number."},
         {"type":"reasoning","summary":[],"content":[],"encrypted_content":blob},
         {"role":"assistant","content":[{"type":"output_text","text":texts(r)}]},
         {"role":"user","content":"Repeat only the number from your previous answer."}]
    s2,r2=call({"model":MODEL,"input":inp,"reasoning":{"effort":"low"},"store":False,"temperature":0,"max_output_tokens":512})
    check("reasoning_encrypted_only_replay", s2==200 and r2.get("status")=="completed" and "4" in texts(r2), f"HTTP{s2} status={r2.get('status')} text={texts(r2)!r} err={r2.get('error')}")

# 2 custom tool with named tool_choice
custom_tool={"type":"custom","name":"freeform_note","description":"Store a short freeform note. Call it with the exact note text.","format":{"type":"text"}}
s,r=call({"model":MODEL,"input":"Call the freeform_note tool with the exact text SUNSET-42. Do not answer with plain text.","tools":[custom_tool],"tool_choice":{"type":"custom","name":"freeform_note"},"store":True,"temperature":0,"max_output_tokens":512})
calls=[o for o in r.get("output",[]) if o.get("type") in ("custom_tool_call","function_call")]
check("custom_tool_named_choice", s==200 and r.get("status")=="completed" and any(o.get("type")=="custom_tool_call" and o.get("name")=="freeform_note" and "SUNSET-42" in (o.get("input") or "") for o in calls), f"status={r.get('status')} out={[(o.get('type'),o.get('name'),o.get('input')) for o in r.get('output',[])]}"[:800])
if any(o.get("type")=="custom_tool_call" for o in calls):
    c=next(o for o in calls if o.get("type")=="custom_tool_call")
    s2,r2=call({"model":MODEL,"previous_response_id":r["id"],"input":[{"type":"custom_tool_call_output","call_id":c["call_id"],"output":"saved"}],"temperature":0,"store":False,"max_output_tokens":256})
    check("custom_tool_output_roundtrip", s2==200 and r2.get("status")=="completed" and bool(texts(r2)), f"HTTP{s2} status={r2.get('status')} text={texts(r2)!r}")

# 3 tool_choice required (human-readable prompt plus directive)
wt={"type":"function","name":"get_weather","description":"Get weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":False}}
s,r=call({"model":MODEL,"input":"I need the weather in Paris right now.","tools":[wt],"tool_choice":"required","store":False,"temperature":0,"max_output_tokens":512})
fc=[o for o in r.get("output",[]) if o.get("type")=="function_call"]
check("tool_choice_required", s==200 and r.get("status")=="completed" and len(fc)>=1 and fc[0].get("name")=="get_weather", f"status={r.get('status')} types={[o.get('type') for o in r.get('output',[])]}")

# 4 incomplete
s,r=call({"model":MODEL,"input":"Write a detailed 800-word essay about the history of clocks. Do not stop early.","max_output_tokens":8,"store":False,"temperature":0})
check("incomplete_max_output_tokens", s==200 and r.get("status")=="incomplete" and (r.get("incomplete_details") or {}).get("reason")=="max_output_tokens" and (r.get("usage") or {}).get("output_tokens")==8, f"status={r.get('status')} details={r.get('incomplete_details')} usage={r.get('usage')}")

# 5 structured json_schema
schema={"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":False}
s,r=call({"model":MODEL,"input":"Compute 6*7 and return the result in JSON matching the schema.","text":{"format":{"type":"json_schema","name":"answer_schema","schema":schema,"strict":True}},"store":False,"temperature":0,"max_output_tokens":128})
tx=texts(r)
try: parsed=json.loads(tx); ok=isinstance(parsed,dict) and parsed.get("answer")==42
except Exception: ok=False
check("json_schema_structured_output", s==200 and r.get("status")=="completed" and ok, f"text={tx!r}")

# 6 non-stream logprobs include
s,r=call({"model":MODEL,"input":"Reply with OK only.","include":["message.output_text.logprobs"],"top_logprobs":2,"store":False,"temperature":0,"max_output_tokens":32})
lp=None
for o in r.get("output",[]):
    if o.get("type")=="message":
        for c in o.get("content",[]): lp=c.get("logprobs")
check("nonstream_output_logprobs", s==200 and isinstance(lp,list) and len(lp)>0 and isinstance(lp[0],dict) and "logprob" in lp[0] and "token" in lp[0], f"lp_type={type(lp).__name__} n={len(lp) if isinstance(lp,list) else None} first={lp[0] if isinstance(lp,list) and lp else None}")

# 7 background completes and is retrievable
s,r=call({"model":MODEL,"input":"Reply with OK only.","background":True,"store":True,"temperature":0,"max_output_tokens":32})
if s==200:
    rid=r.get("id"); st=r.get("status")
    deadline=time.time()+60
    while st in ("queued","in_progress") and time.time()<deadline:
        time.sleep(.25); s,r=call(None,method="GET",url=BASE+"/"+rid); st=r.get("status")
    check("background_completes", s==200 and st=="completed" and bool(texts(r)), f"status={st} text={texts(r)!r}")
else:
    check("background_completes", False, f"HTTP{s} {r}")

# 8 validation errors
for name,payload,status_expected in [
    ("reject_hosted_tool",{"model":MODEL,"input":"hi","tools":[{"type":"web_search"}]},400),
    ("reject_required_no_tool",{"model":MODEL,"input":"hi","tool_choice":"required"},400),
    ("reject_stream_logprobs",{"model":MODEL,"input":"hi","stream":True,"include":["message.output_text.logprobs"]},400),
    ("reject_bad_previous_id",{"model":MODEL,"input":"hi","previous_response_id":"resp_deadbeef"},404),
]:
    s,r=call(payload)
    check(name,s==status_expected and isinstance(r,dict) and "error" in r,f"HTTP{s} {str(r)[:160]}")

print("SUMMARY passed=%d failed=%d"%(passed,failed))
raise SystemExit(1 if failed else 0)
