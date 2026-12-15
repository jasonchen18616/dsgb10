#!/usr/bin/env python3
import json, urllib.request, urllib.error
URL="http://127.0.0.1:9527/v1/responses"; MODEL="yuelan_qwen_opus_asr_gx_20260421"
passed=failed=0
def call(payload):
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=180) as r: return r.status,json.load(r)
    except urllib.error.HTTPError as e: return e.code,json.loads(e.read())
def check(name,ok,detail=""):
    global passed,failed
    if ok: passed+=1; print("PASS",name,detail[:220])
    else: failed+=1; print("FAIL",name,detail[:700])
def test(name,payload,want_reasoning,want_summary=False):
    base={"model":MODEL,"input":"What is 17*19? Think step by step briefly, then answer with the number.","temperature":0,"max_output_tokens":1024,"store":False}
    base.update(payload)
    s,r=call(base)
    reasons=[o for o in r.get("output",[]) if o.get("type")=="reasoning"]
    summary_ok=any((o.get("summary") or []) and "".join(p.get("text","") for p in o["summary"]).strip() for o in reasons)
    ok=s==200 and r.get("status")=="completed" and (bool(reasons)==want_reasoning) and (not want_summary or summary_ok)
    u=r.get("usage") or {}
    detail=f"HTTP{s} status={r.get('status')} reasoning_items={len(reasons)} reasoning_tokens={(u.get('output_tokens_details') or {}).get('reasoning_tokens')} summary={summary_ok} text={[c.get('text','') for o in r.get('output',[]) if o.get('type')=='message' for c in o.get('content',[])][:1]}"
    check(name,ok,detail)
    return r
test("effort_none_off",{"reasoning":{"effort":"none"}},False)
test("effort_low_on",{"reasoning":{"effort":"low"}},True)
test("effort_high_on",{"reasoning":{"effort":"high"}},True)
test("effort_max_on",{"reasoning":{"effort":"max"}},True)
test("reasoning_empty_defaults_medium",{"reasoning":{}},True)
test("summary_only_defaults_medium",{"reasoning":{"summary":"auto"}},True,True)
test("effort_low_summary",{"reasoning":{"effort":"low","summary":"concise"}},True,True)
test("thinking_true_extension",{"thinking":True},True)
test("thinking_false_overrides_high",{"reasoning":{"effort":"high"},"thinking":False},False)
test("ctk_thinking_false_overrides_high",{"reasoning":{"effort":"high"},"chat_template_kwargs":{"thinking":False}},False)
test("reasoning_enabled_true_extension",{"reasoning":{"enabled":True}},True)
test("reasoning_enabled_false_overrides_high",{"reasoning":{"effort":"high","enabled":False}},False)
test("reasoning_effort_bad_400",{"reasoning":{"effort":"turbo"}},False) if False else None
s,r=call({"model":MODEL,"input":"hi","reasoning":{"effort":"turbo"},"store":False})
check("bad_effort_rejected",s==400 and "error" in r,f"HTTP{s} {str(r)[:160]}")
print("SUMMARY passed=%d failed=%d"%(passed,failed))
raise SystemExit(1 if failed else 0)
