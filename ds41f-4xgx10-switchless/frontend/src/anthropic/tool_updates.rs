//! DeepSeek Messages declares each schema once and references it by name in system
//! messages. Replay only this request, never the state of a previous user or branch.

use super::{convert_tool, system_part, DROPPED_SYSTEM_PREFIX};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

pub(super) fn is_update(b: &Value) -> bool {
    matches!(b.get("type").and_then(Value::as_str), Some("tool_addition" | "tool_removal"))
}

pub(super) struct ToolReplay {
    initial: Vec<Value>,
    // Some until the first activation; None once rendered, even if later removed.
    declarations: HashMap<String, Option<Value>>,
    active: HashSet<String>,
    disabled: bool,
    dynamic: bool,
}

impl ToolReplay {
    pub(super) fn new(req: &Value) -> Result<Self, String> {
        let mut state = Self {
            initial: Vec::new(),
            declarations: HashMap::new(),
            active: HashSet::new(),
            disabled: req["tool_choice"]["type"] == "none",
            dynamic: false,
        };
        let tools = match req.get("tools") {
            None | Some(Value::Null) => return Ok(state),
            Some(Value::Array(ts)) => ts,
            _ => return Err("tools must be a list".into()),
        };
        for (i, t) in tools.iter().enumerate() {
            let Some(tool) = convert_tool(i, t)? else { continue };
            let name = t["name"].as_str().expect("checked by convert_tool").to_owned();
            if name.is_empty() || name.trim() != name || name.contains('"') || name.chars().any(char::is_control) {
                return Err(format!("tools[{i}]: invalid tool name"));
            }
            if state.declarations.contains_key(&name) {
                return Err(format!("tools[{i}]: duplicate tool name {name:?}"));
            }
            match t.get("defer_loading") {
                Some(Value::Bool(true)) => {
                    state.dynamic = true;
                    state.declarations.insert(name, Some(tool));
                }
                None | Some(Value::Bool(false)) => {
                    state.active.insert(name.clone());
                    state.declarations.insert(name, None);
                    state.initial.push(tool);
                }
                _ => return Err(format!("tools[{i}].defer_loading must be a boolean")),
            }
        }
        Ok(state)
    }

    /// The encoder renders `tools` on a system message with real DSML control
    /// tokens. Place new schemas there, not on the leading system prompt. Re-adding
    /// a known tool only needs its name; repeated toggles can't multiply large schemas.
    pub(super) fn system(&mut self, i: usize, blocks: &[Value], out: &mut Vec<Value>) -> Result<(), String> {
        self.dynamic = true;
        // A leading removal must follow, not precede, the baseline schemas that
        // prepare() attaches to the first system message.
        if out.is_empty() && !self.initial.is_empty() && !self.disabled {
            out.push(json!({"role":"system", "content":""}));
        }
        let mut text = Vec::new();
        let mut additions = Vec::new();
        let flush = |text: &mut Vec<String>, additions: &mut Vec<Value>, out: &mut Vec<Value>| {
            if text.is_empty() && additions.is_empty() { return; }
            if !additions.is_empty() {
                text.push("Additional tools are now available. Keep all other active tools unchanged.".into());
            }
            let mut msg = json!({"role":"system", "content":text.join("\n\n")});
            text.clear();
            if !additions.is_empty() {
                msg["tools"] = Value::Array(std::mem::take(additions));
            }
            out.push(msg);
        };
        for (j, block) in blocks.iter().enumerate() {
            if !is_update(block) {
                let part = system_part(j, block).map_err(|e| format!("messages[{i}]: {e}"))?;
                if !part.trim_start().starts_with(DROPPED_SYSTEM_PREFIX) {
                    if !additions.is_empty() { flush(&mut text, &mut additions, out); }
                    text.push(part.to_owned());
                }
                continue;
            }
            let at = format!("messages[{i}].content[{j}]");
            let reference = &block["tool"];
            if reference["type"] != "tool_reference" {
                return Err(format!("{at}.tool must be a tool_reference"));
            }
            let name = reference["name"].as_str().filter(|n| !n.trim().is_empty())
                .ok_or_else(|| format!("{at}.tool.name must be a non-empty string"))?;
            let schema = self.declarations.get_mut(name)
                .ok_or_else(|| format!("{at}: unknown tool_reference {name:?}"))?;
            if self.disabled { continue; }
            let adding = block["type"] == "tool_addition";
            if adding {
                if !self.active.insert(name.to_owned()) { continue; }
                if let Some(tool) = schema.take() {
                    additions.push(tool);
                    continue;
                }
            } else if !self.active.remove(name) {
                continue;
            }
            if !additions.is_empty() { flush(&mut text, &mut additions, out); }
            let status = if adding { "available again with its previously declared schema" } else { "no longer available; do not call it" };
            text.push(format!("Tool {} is {status}.", reference["name"]));
        }
        flush(&mut text, &mut additions, out);
        Ok(())
    }

    pub(super) fn finish(self, req: &Value, out: &mut Map<String, Value>) -> Result<Option<HashSet<String>>, String> {
        if !self.initial.is_empty() {
            out.insert("tools".into(), Value::Array(self.initial));
        }
        if !self.dynamic { return Ok(None); }
        if req["tool_choice"]["type"] == "tool" {
            let name = req["tool_choice"]["name"].as_str().ok_or("tool_choice.tool needs a name")?;
            if !self.active.contains(name) {
                return Err(format!("tool_choice.name is not active: {name:?}"));
            }
        }
        Ok(Some(if self.disabled { HashSet::new() } else { self.active }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::to_chat_request;
    use crate::encoding::{render_tool_calls, Encoding, EncodedPrompt, DSML};
    use crate::server::{prepare_with_tools, tests::cfg, Prepared, ServerConfig};

    fn change(op: &str, name: &str) -> Value {
        json!({"type":op,"tool":{"type":"tool_reference","name":name}})
    }

    fn prepare(req: &Value, encoding: Encoding) -> Prepared {
        let t = to_chat_request(req, &|_, _| None).unwrap();
        prepare_with_tools(&ServerConfig { encoding, ..cfg() }, &t.chat, t.active_tools).unwrap()
    }

    #[test]
    fn late_schema_preserves_previous_tool_loop_prefix() {
        for encoding in [Encoding::V41, Encoding::V41_1017, Encoding::V41_1214] {
            let mut r = json!({"thinking":{"type":"enabled"},"tools":[{"name":"install"}],
                "messages":[{"role":"user","content":"install a plugin"}]});
            let before = prepare(&r, encoding);
            r["tools"].as_array_mut().unwrap().push(json!({"name":"inspect","description":"new schema","defer_loading":true}));
            assert_eq!(before.prompt, prepare(&r, encoding).prompt);
            let output = render_tool_calls(&[(json!("install"), json!({}))]);
            r["messages"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","content":[{"type":"thinking","thinking":"plan"},
                    {"type":"tool_use","name":"install","id":"u","input":{}}]}),
                json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"u","content":"installed"}]}),
                json!({"role":"system","content":["before update",change("tool_addition","inspect"),
                    {"type":"text","text":"x-anthropic-billing-header: changes"},"after update"]}),
            ]);
            let after = prepare(&r, encoding);
            assert!(after.prompt.starts_with(&format!("{}plan</think>{output}", before.prompt)));
            let a = &after.prompt;
            assert!(a.find("installed").unwrap() < a.find("before update").unwrap());
            assert!(a.find("before update").unwrap() < a.find("new schema").unwrap());
            assert!(a.find("new schema").unwrap() < a.find("after update").unwrap());
            assert!(!a.contains("billing-header"));
            if encoding == Encoding::V41_1214 {
                let spans = after.special_spans.as_ref().unwrap();
                assert!(spans.starts_with(before.special_spans.as_ref().unwrap()));
                assert!(spans.iter().any(|&(start, end)| start > a.find("before update").unwrap() && &a[start..end] == DSML));
                if let Ok(path) = std::env::var("DSGB10_TEST_TOKENIZER") {
                    let tok = crate::tokenizer::Tokenizer::from_file(&path).unwrap();
                    let ids = |p: Prepared| tok.encode_prompt(&EncodedPrompt { text: p.prompt, special_spans: p.special_spans }, 1);
                    assert!(ids(after).starts_with(&ids(before)));
                }
            }
        }
    }

    #[test]
    fn replay_is_ordered_idempotent_and_scoped_to_this_request() {
        let add = change("tool_addition", "new");
        let remove = change("tool_removal", "new");
        let mut r = json!({"tools":[{"name":"new","defer_loading":true,"description":"schema once"}],
            "messages":[{"role":"user","content":"go"}]});
        let show = |r: &Value| prepare(r, Encoding::V41_1214);
        let isolated = r.clone();
        assert!(!show(&r).tools && !show(&r).prompt.contains("schema once"));
        r["messages"].as_array_mut().unwrap().push(json!({"role":"system","content":[add, add]}));
        let added = show(&r);
        assert!(added.tools && added.prompt.contains("schema once"));
        r["messages"].as_array_mut().unwrap().extend([
            json!({"role":"assistant","content":[{"type":"tool_use","id":"a","name":"new","input":{}}]}),
            json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"worked"}]}),
            json!({"role":"system","content":[remove,remove]}),
        ]);
        let removed = show(&r);
        assert!(!removed.tools && removed.prompt.starts_with(&added.prompt));
        assert!(removed.prompt.contains("worked"));
        assert_eq!(removed.prompt.matches("no longer available").count(), 1);
        r["messages"].as_array_mut().unwrap().push(json!({"role":"system","content":[add]}));
        let again = show(&r);
        assert!(again.tools && again.prompt.contains("available again"));
        assert_eq!(again.prompt.matches("schema once").count(), 1);
        assert!(!show(&isolated).tools);
        r["tool_choice"] = json!({"type":"none"});
        let disabled = show(&r);
        assert!(!disabled.tools && !disabled.prompt.contains("## Tools"));
    }

    #[test]
    fn leading_removal_follows_the_initial_definition() {
        let request = json!({"tools":[{"name":"first","description":"original schema"}],"messages":[
            {"role":"system","content":[change("tool_removal","first")]},
            {"role":"user","content":"hello"}]});
        let p = prepare(&request, Encoding::V41_1214);
        assert!(!p.tools);
        assert!(p.prompt.find("original schema").unwrap() < p.prompt.find("no longer available").unwrap());
    }

    #[test]
    fn mixed_updates_and_schema_replacement() {
        let mut req = json!({"tools":[{"name":"a"},{"name":"b","defer_loading":true},{"name":"c","defer_loading":true}],
            "messages":[{"role":"user","content":"hi"}, {"role":"system","content":[
                change("tool_removal","a"), change("tool_addition","b"), change("tool_addition","c"),
                change("tool_removal","b"), change("tool_addition","a")]}]});
        let t = to_chat_request(&req, &|_, _| None).unwrap();
        assert_eq!(t.active_tools.unwrap(), HashSet::from(["a".to_owned(), "c".to_owned()]));
        let first = prepare(&req, Encoding::V41_1214);
        req["tools"][1]["input_schema"] = json!({"type":"object", "required":["city"]});
        let changed = prepare(&req, Encoding::V41_1214);
        assert!(changed.prompt.contains("city") && !first.prompt.contains("city"));
        assert_eq!(first.prompt.split("Additional tools").next(), changed.prompt.split("Additional tools").next());
    }

    #[test]
    fn invalid_declarations_and_references_are_request_errors() {
        let rejected = |r: Value| to_chat_request(&r, &|_, _| None).err().expect("accepted bad update");
        for b in [change("tool_addition", "absent"), change("tool_removal", "absent"),
            json!({"type":"tool_addition"}), json!({"type":"tool_addition","tool":{"type":"custom","name":"x"}}),
            json!({"type":"tool_removal","tool":{"type":"tool_reference","name":4}})] {
            let e = rejected(json!({"tools":[{"name":"x"}],"messages":[{"role":"user","content":"go"},{"role":"system","content":["hi", b]}]}));
            assert!(e.contains("messages[1].content[1]"), "{e}");
        }
        let add = change("tool_addition", "x");
        for role in ["user", "assistant"] {
            rejected(json!({"tools":[{"name":"x"}],"messages":[{"role":role,"content":[add]}]}));
        }
        for tools in [json!([{"name":"x","defer_loading":1}]), json!([{"name":"x"},{"name":"x","defer_loading":true}])] {
            rejected(json!({"tools":tools,"messages":[{"role":"user","content":"hi"}]}));
        }
        rejected(json!({"tools":[{"name":"x","defer_loading":true}],"tool_choice":{"type":"tool","name":"x"},
            "messages":[{"role":"user","content":"hi"}]}));
    }
}
