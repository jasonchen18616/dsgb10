#!/usr/bin/env python3
import json, urllib.request, urllib.error
from probe_config import options
URL, MODEL = options()
def stream(payload):
    req=urllib.request.Request(URL,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=180) as r:
            ev=None; data=[]
            for raw in r:
                line=raw.decode("utf-8").rstrip("\r\n")
                if line.startswith("event:"): ev=line.split(":",1)[1].strip()
                elif line.startswith("data:"): data.append(line.split(":",1)[1].strip())
                elif line=="":
                    if ev is not None:
                        yield ev, json.loads("\n".join(data))
                    ev=None; data=[]
    except urllib.error.HTTPError as e:
        print("HTTP",e.code,e.read()[:1000]); raise

def validate(events):
    for i,(n,p) in enumerate(events):
        assert p["type"]==n,(i,n,p.get("type"))
        assert p["sequence_number"]==i,(i,n,p.get("sequence_number"))
    assert events[0][0]=="response.created" and events[1][0]=="response.in_progress"
    assert events[-1][0] in ("response.completed","response.incomplete"),events[-1][0]
    return events[-1][1]["response"]

ev=list(stream({"model":MODEL,"input":"What is 7*8? Think briefly, then give the number.","reasoning":{"effort":"low","summary":"auto"},"stream":True,"store":False,"temperature":0,"max_output_tokens":512}))
names=[n for n,_ in ev]
r=validate(ev)
print("reasoning_stream names:",", ".join(names))
for n in ("response.output_item.added","response.reasoning_summary_part.added","response.reasoning_summary_text.delta","response.reasoning_summary_text.done","response.reasoning_summary_part.done","response.output_item.done","response.output_text.delta","response.completed"):
    assert n in names,n
rs=[x for x in r["output"] if x.get("type")=="reasoning"]
assert rs and rs[0]["summary"] and rs[0]["summary"][0]["text"].strip(), r.get("output")
assert any(x.get("type")=="message" for x in r["output"])
print("PASS reasoning_summary_stream")

custom={"type":"custom","name":"freeform_note","description":"Store a short freeform note. Call it with the exact note text.","format":{"type":"text"}}
ev=list(stream({"model":MODEL,"input":"Call freeform_note with exact text STREAM-77. Do not answer with plain text.","tools":[custom],"tool_choice":{"type":"custom","name":"freeform_note"},"stream":True,"store":False,"temperature":0,"max_output_tokens":512}))
names=[n for n,_ in ev]; r=validate(ev)
print("custom_stream names:",", ".join(names))
for n in ("response.output_item.added","response.custom_tool_call_input.delta","response.custom_tool_call_input.done","response.output_item.done","response.completed"):
    assert n in names,n
item=next(x for x in r["output"] if x.get("type")=="custom_tool_call")
assert item["name"]=="freeform_note" and "STREAM-77" in item["input"],item
pieces = [p for name, p in ev if name == 'response.custom_tool_call_input.delta']
assert all(p['item_id'] == item['id'] for p in pieces)
assert ''.join(p['delta'] for p in pieces) == item['input']
assert [p['input'] for name, p in ev if name == 'response.custom_tool_call_input.done'] == [item['input']]
print("PASS custom_tool_stream",item["input"])
