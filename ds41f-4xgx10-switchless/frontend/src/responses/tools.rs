//! Lower Responses declarations to the existing DeepSeek tool encoding, without
//! rewriting the request echoed on the wire or retaining the schemas twice.
use super::{bad, ApiError};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Function,
    Custom,
}

/// Both kinds look like functions in DSML. Their full names must be unique even
/// across kinds. The vector, never this lookup table, determines prompt order.
#[derive(Clone, Default)]
pub(super) struct ToolIndex {
    pub(super) grouped: bool,
    kinds: HashMap<String, Kind>,
}

pub(super) fn validate_part(name: &str, at: &str) -> Result<(), String> {
    if name.is_empty()
        || name
            .chars()
            .any(|c| c.is_whitespace() || c.is_control() || matches!(c, ':' | '"' | '<' | '>'))
    {
        return Err(format!("{at} must be a nonempty, unqualified tool name"));
    }
    Ok(())
}

fn namespace_name<'a>(ns: &'a Value, at: &str) -> Result<&'a str, ApiError> {
    let name = ns
        .as_str()
        .or_else(|| ns.get("name").and_then(Value::as_str))
        .ok_or_else(|| bad(format!("{at} needs a namespace name")))?;
    validate_part(name, at).map_err(bad)?;
    Ok(name)
}

fn qualify(name: &str, ns: Option<&Value>, at: &str) -> Result<String, ApiError> {
    let Some(ns) = ns else { return Ok(name.to_owned()) };
    let ns = namespace_name(ns, at)?;
    let bare = if let Some((prefix, bare)) = name.split_once("::") {
        if prefix != ns {
            return Err(bad(format!("{at}: conflicting tool namespaces")));
        }
        bare
    } else {
        name
    };
    validate_part(bare, at).map_err(bad)?;
    Ok(format!("{ns}::{bare}"))
}

impl ToolIndex {
    pub(super) fn is_custom(&self, name: &str) -> Option<bool> {
        match self.kinds.get(name) {
            Some(kind) => Some(*kind == Kind::Custom),
            // Never guess a namespace from an unqualified or invented model call.
            None if self.grouped => None,
            None => Some(false), // legacy ungrouped Responses behaviour
        }
    }

    /// A bare choice targets the top-level tool first, then a unique matching
    /// member. Only a prompt directive is emitted; this is not constrained decoding.
    pub(super) fn choice(&self, choice: &Value) -> Result<Option<String>, ApiError> {
        if choice.is_null() || matches!(choice.as_str(), Some("auto" | "required" | "none")) {
            return Ok(None);
        }
        let kind = match choice.get("type").and_then(Value::as_str) {
            Some("function") => Kind::Function,
            Some("custom") => Kind::Custom,
            _ => {
                return Err(bad(
                    "tool_choice must be auto, none, required, or a function/custom object",
                ))
            }
        };
        let f = &choice["function"];
        let name = choice
            .get("name")
            .or_else(|| f.get("name"))
            .and_then(Value::as_str)
            .ok_or_else(|| bad("tool_choice needs a name"))?;
        let ns = choice
            .get("namespace")
            .or_else(|| f.get("namespace"))
            .filter(|v| !v.is_null());
        let key = qualify(name, ns, "tool_choice")?;
        if self.kinds.get(&key) == Some(&kind) {
            return Ok(Some(key));
        }
        if ns.is_none() && !name.contains("::") && !self.kinds.contains_key(name) {
            let mut candidates = self
                .kinds
                .iter()
                .filter(|(id, k)| **k == kind && id.split_once("::").is_some_and(|(_, bare)| bare == name));
            if let Some((id, _)) = candidates.next() {
                if candidates.next().is_some() {
                    return Err(bad(format!("Ambiguous tool_choice {name:?}; specify a namespace")));
                }
                return Ok(Some(id.clone()));
            }
        }
        Err(bad(format!(
            "Tool {key:?} is not declared in tools with the requested type"
        )))
    }

    fn leaf(&mut self, t: &Value, at: &str, group: Option<&Value>) -> Result<Value, ApiError> {
        let o = t.as_object().ok_or_else(|| bad(format!("{at} must be an object")))?;
        let kind = match o.get("type").and_then(Value::as_str) {
            Some("function") => Kind::Function,
            None if group.is_none() && !o.contains_key("type") => Kind::Function,
            Some("custom") => Kind::Custom,
            Some(other) => {
                return Err(bad(format!(
                    "{at}: unsupported tool type {other:?}; expected function or custom"
                )))
            }
            None => return Err(bad(format!("{at} needs a string tool type"))),
        };
        let src = match kind {
            Kind::Function => o.get("function").and_then(Value::as_object).unwrap_or(o),
            Kind::Custom => o,
        };
        let name = src
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(format!("{at} needs a name")))?;
        let outer = o.get("namespace").filter(|v| !v.is_null());
        let inner = src.get("namespace").filter(|v| !v.is_null());
        if group.is_some() {
            validate_part(name, at).map_err(bad)?;
            if outer.is_some() || inner.is_some() {
                return Err(bad(format!("{at} cannot override its parent namespace")));
            }
            if t["defer_loading"] == true || src.get("defer_loading") == Some(&Value::Bool(true)) {
                return Err(bad(format!("{at}: deferred tool search is not supported")));
            }
        } else if let (Some(a), Some(b)) = (outer, inner) {
            if namespace_name(a, at)? != namespace_name(b, at)? {
                return Err(bad(format!("{at}: conflicting tool namespaces")));
            }
        }
        let ns = group.or(outer).or(inner);
        let key = qualify(name, ns, at)?;
        if self.kinds.insert(key, kind).is_some() {
            return Err(bad(format!("{at}: duplicate qualified tool name")));
        }
        let mut f = Map::new();
        f.insert("name".into(), json!(name));
        match kind {
            Kind::Function => {
                for k in ["description", "parameters", "strict", "namespace"] {
                    if let Some(v) = src.get(k).or_else(|| o.get(k)).filter(|v| !v.is_null()) {
                        f.insert(k.into(), v.clone());
                    }
                }
            }
            Kind::Custom => {
                let mut desc = t["description"].as_str().unwrap_or("").to_string();
                let format = &t["format"];
                if format["type"] == "grammar" {
                    let syntax = format["syntax"].as_str().unwrap_or("lark");
                    let definition = format["definition"].as_str().unwrap_or("");
                    if !desc.is_empty() {
                        desc.push_str("\n\n");
                    }
                    desc.push_str(&format!(
                        "The payload must conform to this {syntax} grammar:\n{definition}"
                    ));
                }
                f.insert("description".into(), json!(desc));
                f.insert("parameters".into(), json!({
                    "type": "object",
                    "properties": {"input": {"type": "string", "description": "The freeform text payload for this tool."}},
                    "required": ["input"], "additionalProperties": false
                }));
            }
        }
        let mut tool = json!({"type": "function", "function": Value::Object(f)});
        if let Some(ns) = group.or(outer) {
            tool["namespace"] = ns.clone();
        }
        Ok(tool)
    }
}

pub(super) fn tools_from_responses(request: &Value) -> Result<(Vec<Value>, ToolIndex), ApiError> {
    let mut index = ToolIndex::default();
    let Some(tools) = request.get("tools").filter(|v| !v.is_null()) else {
        return Ok((Vec::new(), index));
    };
    let arr = tools.as_array().ok_or_else(|| bad("tools must be a list"))?;
    let mut out = Vec::with_capacity(arr.len());
    // A group description is rendered once per member. Bound expansion *before*
    // copying it, and never copy the group's tools array into a child.
    let mut remaining = 4usize << 20;
    for (i, t) in arr.iter().enumerate() {
        let at = format!("tools[{i}]");
        if t.get("type").and_then(Value::as_str) != Some("namespace") {
            out.push(index.leaf(t, &at, None)?);
            continue;
        }
        index.grouped = true;
        let ns = namespace_name(t, &at)?;
        let desc = match t.get("description") {
            Some(Value::String(s)) => s.as_str(),
            None => "",
            _ => return Err(bad(format!("{at}.description must be a string"))),
        };
        let children = t["tools"]
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| bad(format!("{at}.tools must be a nonempty list")))?;
        remaining = remaining
            .checked_sub((ns.len() + desc.len() + 2).saturating_mul(children.len()))
            .ok_or_else(|| bad("expanded namespace metadata exceeds 4 MiB"))?;
        let group = json!({"name": ns, "description": desc});
        for (j, child) in children.iter().enumerate() {
            out.push(index.leaf(child, &format!("{at}.tools[{j}]"), Some(&group))?);
        }
    }
    Ok((out, index))
}
