#!/usr/bin/env python3
"""
mcp_ollama_agent_bench.py

MCP tools -> Ollama tool-calling loop + optional structured final answers for benchmark.

Key options :
1) Allow abstention:
   - Structured answer schema ALWAYS allows null: {"answer": <T> | null}
   - Prompt says: if not confident / not derivable from tool output -> {"answer": null}

2) Tool whitelist (default):
   - Only expose necessary tools (execute_mimic_query + set_dataset + schema/describe helpers)
   - Avoids wasting steps on trace/sleep/fail, etc.
   - Can disable via --tool-mode all

3) Tighten stopping condition:
   - Optional flag --force-non-empty: require at least one NON-EMPTY SQL result before final
"""

import argparse
import asyncio
import ast
import csv
import gc
import json
import os
import re
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastmcp import Client as MCPClient
from ollama import Client as OllamaClient

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


# -----------------------------
# Helpers
# -----------------------------
def _as_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):  # pydantic v2
        return obj.model_dump()
    if hasattr(obj, "dict"):  # pydantic v1
        return obj.dict()
    return getattr(obj, "__dict__", {})

def _normalize_sql(sql: str) -> str:
    s = (sql or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(";").strip()
    return s

def _sql_output_is_failure(out: str) -> bool:
    if out is None:
        return True
    s = str(out).strip()
    if not s:
        return True
    t = s.lower()
    # IMPORTANT: empty result is still a SUCCESSFUL execution (execution-wise),
    # but we may treat it as not unlocking "final" when --force-non-empty.
    bad = [
        "❌",
        "query failed",
        "binder error",
        "catalog error",
        "parser error",
        "conversion error",
        "invalid input error",
        "[tool_error]",
        "did you mean",
        "not found in from clause",
    ]
    return any(b in t for b in bad)

def _sql_output_is_empty(out: str) -> bool:
    """Heuristic: treat common empty outputs as empty."""
    if out is None:
        return True
    s = str(out).strip()
    if not s:
        return True
    t = s.lower()
    if "no results found" in t:
        return True
    if t in ("[]", "{}", "null"):
        return True
    if "0 rows" in t or "rows: 0" in t:
        return True
    return False

def normalize_args(args: Any) -> Dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, dict):
        return args
    if isinstance(args, str):
        s = args.strip()
        if not s:
            return {}
        # strict JSON
        try:
            obj = json.loads(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            pass
        # python literal
        try:
            obj = ast.literal_eval(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}

def mcp_tool_to_ollama_tool(mcp_tool: Any) -> Dict[str, Any]:
    d = _as_dict(mcp_tool)
    name = d.get("name") or d.get("toolName")
    desc = d.get("description") or ""
    params = d.get("inputSchema") or d.get("parameters") or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {"name": name, "description": desc, "parameters": params},
    }

def tool_result_to_text(result: Any) -> str:
    r = result
    if hasattr(r, "content"):
        parts = []
        for item in getattr(r, "content") or []:
            item_d = _as_dict(item)
            txt = item_d.get("text")
            if txt is None and hasattr(item, "text"):
                txt = item.text
            if txt is None:
                txt = json.dumps(item_d, ensure_ascii=False, default=str)
            parts.append(str(txt))
        if parts:
            return "\n".join(parts)

    d = _as_dict(r)
    if d:
        return json.dumps(d, ensure_ascii=False, default=str)

    return str(r)

def safe_ollama_chat(ollama: OllamaClient, **kwargs):
    """
    Drop unsupported kwargs progressively (think/format) across ollama-python versions.
    """
    try:
        return ollama.chat(**kwargs)
    except TypeError as e:
        msg = str(e).lower()
        if "unexpected keyword argument" in msg and "think" in msg and "think" in kwargs:
            kwargs.pop("think", None)
            return ollama.chat(**kwargs)
        if "unexpected keyword argument" in msg and "format" in msg and "format" in kwargs:
            kwargs.pop("format", None)
            return ollama.chat(**kwargs)
        raise

def find_tool_name(tools: List[Any], suffix: str) -> Optional[str]:
    names = []
    for t in tools:
        d = _as_dict(t)
        n = d.get("name") or ""
        if n:
            names.append(n)
    for n in names:
        if n == suffix or n.endswith("." + suffix) or n.endswith(suffix):
            return n
    return None


# -----------------------------
# Tool whitelist
# -----------------------------
DEFAULT_TOOL_SUFFIX_WHITELIST = {
    # core
    "execute_mimic_query",
    "set_dataset",
    # optional schema helpers (keep a few common ones; missing ones won't matter)
    "list_tables",
    "describe_table",
    "get_schema",
    "get_table_schema",
    "get_table_info",
}

def is_allowed_tool(name: str, mode: str, whitelist_suffixes: set) -> bool:
    if mode == "all":
        return True
    # whitelist mode
    return any(name == s or name.endswith("." + s) or name.endswith(s) for s in whitelist_suffixes)


# -----------------------------
# Structured outputs (finalizer)
# -----------------------------
ANY_JSON_SCHEMA = {
    "anyOf": [
        {"type": "string"},
        {"type": "integer"},
        {"type": "number"},
        {"type": "boolean"},
        {"type": "null"},
        {"type": "array", "items": {}},
        {"type": "object", "additionalProperties": True},
    ]
}

def parse_maybe_json_or_literal(s: Any) -> Any:
    if s is None:
        return None
    if not isinstance(s, str):
        return s
    t = s.strip()
    if t == "":
        return ""
    try:
        return json.loads(t)
    except Exception:
        pass
    try:
        return ast.literal_eval(t)
    except Exception:
        return t

def parse_target_value(raw: Any, list_delim: str = ";") -> Any:
    v = parse_maybe_json_or_literal(raw)
    if isinstance(v, str):
        s = v.strip()
        if list_delim and list_delim in s:
            parts = [p.strip() for p in s.split(list_delim)]
            parts = [p for p in parts if p != ""]
            if len(parts) > 1:
                return parts
        return s
    return v

def infer_json_schema(v: Any) -> Dict[str, Any]:
    if v is None:
        return {"type": "null"}
    if isinstance(v, bool):
        return {"type": "boolean"}
    if isinstance(v, int) and not isinstance(v, bool):
        return {"type": "integer"}
    if isinstance(v, float):
        return {"type": "number"}
    if isinstance(v, str):
        return {"type": "string"}
    if isinstance(v, list):
        if len(v) == 0:
            return {"type": "array", "items": {}}
        item_schemas = [infer_json_schema(x) for x in v]
        any_of = []
        for sch in item_schemas:
            if "anyOf" in sch:
                any_of.extend(sch["anyOf"])
            else:
                any_of.append(sch)
        # de-dup
        uniq = []
        seen = set()
        for a in any_of:
            key = json.dumps(a, sort_keys=True)
            if key not in seen:
                seen.add(key)
                uniq.append(a)
        items = uniq[0] if len(uniq) == 1 else {"anyOf": uniq}
        return {"type": "array", "items": items}
    if isinstance(v, dict):
        return {"type": "object", "additionalProperties": True}
    return ANY_JSON_SCHEMA

def build_final_answer_schema(target_value: Any = None, infer_from_target: bool = True) -> Dict[str, Any]:
    """
    ALWAYS allow null for abstention to avoid placeholder 0/[].
    """
    base = infer_json_schema(target_value) if (infer_from_target and target_value is not None) else ANY_JSON_SCHEMA
    answer_schema = {"anyOf": [base, {"type": "null"}]}
    return {
        "type": "object",
        "properties": {"answer": answer_schema},
        "required": ["answer"],
        "additionalProperties": False,
    }

def extract_json_obj(text: str) -> Dict[str, Any]:
    t = (text or "").strip()
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", t, flags=re.S)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

def finalize_structured_answer(
    ollama: OllamaClient,
    model: str,
    messages: List[Dict[str, Any]],
    schema: Dict[str, Any],
    think: bool,
) -> Tuple[Dict[str, Any], str]:
    schema_str = json.dumps(schema, ensure_ascii=False)
    final_messages = list(messages) + [{
        "role": "user",
        "content": (
            "Return the FINAL answer ONLY as a JSON object that matches the JSON Schema below.\n"
            "Rules:\n"
            "- Output ONLY JSON. No markdown, no extra text.\n"
            "- If the answer cannot be determined from tool outputs with high confidence, output: {\"answer\": null}.\n"
            "- If the answer is a list, return only the list (no explanations).\n"
            f"JSON Schema:\n{schema_str}"
        ),
    }]
    resp = safe_ollama_chat(
        ollama,
        model=model,
        messages=final_messages,
        stream=False,
        think=think,
        format=schema,               # dropped automatically if unsupported
        options={"temperature": 0},  # deterministic
    )
    msg = _as_dict(resp.get("message"))
    content = (msg.get("content") or "").strip()
    obj = extract_json_obj(content)
    return obj, content


# -----------------------------
# Core agent loop
# -----------------------------
async def chat_with_mcp_tools(
    prompt: str,
    mcp_config_path: str,
    ollama_host: str,
    model: str,
    dataset: str = "",
    think: bool = True,
    max_steps: int = 400,
    # new knobs
    structured_final: bool = False,
    target_value: Any = None,
    infer_schema_from_target: bool = True,
    list_delim: str = ";",
    tool_mode: str = "whitelist",  # whitelist|all
    force_non_empty: bool = False,
) -> Tuple[str, Dict[str, Any]]:

    with open(mcp_config_path, "r") as f:
        config = json.load(f)

    mcp = MCPClient(config)
    ollama = OllamaClient(host=ollama_host)

    trace: Dict[str, Any] = {
        "prompt": prompt,
        "model": model,
        "ollama_host": ollama_host,
        "mcp_config_path": mcp_config_path,
        "dataset": dataset,
        "steps": [],
        "sql_queries": [],
        "final_answer": "",
        "final_answer_raw": "",
        "final_answer_json": {},
        "final_answer_json_str": "",
        "final_answer_json_error": "",
        "structured_final": structured_final,
        "infer_schema_from_target": infer_schema_from_target,
        "tool_mode": tool_mode,
        "force_non_empty": force_non_empty,
    }

    did_unlock_finish = False  # renamed: unlock to allow final

    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You answer questions using MCP tools for MIMIC-IV.\n"
                "Protocol:\n"
                "- Either call a tool OR give the final answer. Do not mix.\n"
                "- Never invent results. Final answers must be based on tool outputs.\n"
                "- If a query fails, revise and retry.\n"
                "- You MUST execute at least one SUCCESSFUL execute_mimic_query before final answer.\n"
                + ("- If force_non_empty is enabled, you MUST obtain at least one NON-EMPTY result before final answer.\n" if force_non_empty else "")
            ),
        },
        {"role": "user", "content": prompt},
    ]

    async with mcp:
        # list tools
        all_tools = await mcp.list_tools()
        print("TOOLS:", [(_as_dict(t).get("name") or "") for t in all_tools])

        # apply whitelist
        filtered_tools = []
        for t in all_tools:
            name = (_as_dict(t).get("name") or "")
            if is_allowed_tool(name, tool_mode, DEFAULT_TOOL_SUFFIX_WHITELIST):
                filtered_tools.append(t)

        mcp_tools = filtered_tools
        trace["tool_names"] = [(_as_dict(t).get("name") or "") for t in mcp_tools]

        # build allowed keys map
        tool_allowed_keys: Dict[str, set] = {}
        for t in mcp_tools:
            td = _as_dict(t)
            name = td.get("name") or ""
            schema = td.get("inputSchema") or {}
            props = (schema.get("properties") or {}) if schema.get("type") == "object" else {}
            if props:
                tool_allowed_keys[name] = set(props.keys())

        ollama_tools = [mcp_tool_to_ollama_tool(t) for t in mcp_tools]

        # optional set dataset
        if dataset.strip():
            set_ds_name = find_tool_name(mcp_tools, "set_dataset")
            if set_ds_name:
                ds_res = await mcp.call_tool(set_ds_name, {"dataset_name": dataset.strip()})
                ds_text = tool_result_to_text(ds_res)
                trace["steps"].append(
                    {"type": "tool", "tool_name": set_ds_name, "tool_args": {"dataset_name": dataset.strip()}, "tool_output": ds_text}
                )
                messages.append({"role": "tool", "name": set_ds_name, "tool_name": set_ds_name, "content": ds_text})
            else:
                trace["steps"].append({"type": "meta", "warning": "set_dataset tool not found (maybe filtered by whitelist)."})
                # If you need set_dataset, keep tool_mode=whitelist (it is included) OR tool_mode=all.

        for step_idx in range(max_steps):
            resp = safe_ollama_chat(
                ollama,
                model=model,
                messages=messages,
                tools=ollama_tools,
                stream=False,
                think=think,
            )

            raw_msg = resp.get("message")
            msg = _as_dict(raw_msg)

            tool_calls = msg.get("tool_calls") or []
            tool_calls = [_as_dict(tc) for tc in tool_calls]

            # fallback: model prints tool call JSON
            if not tool_calls:
                content = (msg.get("content") or "").strip()
                m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.S | re.I)
                candidate = (m.group(1) if m else content).strip()
                obj = None
                try:
                    obj = json.loads(candidate)
                except Exception:
                    try:
                        obj = ast.literal_eval(candidate)
                    except Exception:
                        obj = None
                if isinstance(obj, dict) and ("name" in obj) and ("arguments" in obj):
                    tool_calls = [{"function": {"name": obj["name"], "arguments": obj.get("arguments", {})}}]

            msg["tool_calls"] = tool_calls
            messages.append(msg)
            trace["steps"].append({"type": "assistant", "step": step_idx, "message": msg})

            # ----- no tool calls => candidate final -----
            if not tool_calls:
                if not did_unlock_finish:
                    # keep it fair: nudge (same policy for all models)
                    nudge = (
                        "You must call execute_mimic_query and use its output to answer.\n"
                        + ("Also ensure you have at least one NON-EMPTY result before final answer.\n" if force_non_empty else "")
                        + "Please call execute_mimic_query now."
                    )
                    messages.append({"role": "user", "content": nudge})
                    trace["steps"].append({"type": "meta", "step": step_idx, "warning": "nudged_continue_not_unlocked"})
                    continue

                raw_final = msg.get("content", "")
                trace["final_answer_raw"] = raw_final
                trace["final_answer"] = raw_final

                # structured finalizer (optional)
                if structured_final:
                    schema = build_final_answer_schema(target_value=target_value, infer_from_target=infer_schema_from_target)
                    try:
                        obj, json_str = finalize_structured_answer(
                            ollama=ollama,
                            model=model,
                            messages=messages,
                            schema=schema,
                            think=think,
                        )
                        trace["final_answer_json"] = obj
                        trace["final_answer_json_str"] = json_str
                    except Exception as e:
                        trace["final_answer_json_error"] = repr(e)

                return raw_final, trace

            # ----- execute tool calls -----
            for tc in tool_calls:
                fn = tc["function"]["name"]
                args = normalize_args(tc["function"].get("arguments"))

                # normalize SQL arg name
                if fn.endswith("execute_mimic_query"):
                    if "sql_query" not in args:
                        if "query" in args:
                            args["sql_query"] = args.pop("query")
                        elif "sql" in args:
                            args["sql_query"] = args.pop("sql")

                # drop None + unexpected keys
                args = {k: v for k, v in args.items() if v is not None}
                allowed = tool_allowed_keys.get(fn)
                if allowed:
                    args = {k: v for k, v in args.items() if k in allowed}

                # tool steps cap
                if sum(1 for s in trace.get("steps", []) if s.get("type") == "tool" and not s.get("cached")) >= 400:
                    trace["error"] = "tool_steps_exceeded"
                    return trace.get("final_answer", ""), trace

                # SQL dedup for execute_mimic_query
                is_sql = fn.endswith("execute_mimic_query") and isinstance(args, dict) and "sql_query" in args
                sql_norm = None
                if is_sql:
                    sql_text = str(args.get("sql_query") or "")
                    sql_norm = _normalize_sql(sql_text)
                    sql_cache = trace.setdefault("sql_cache", {})

                    if sql_norm in sql_cache:
                        out_text = sql_cache[sql_norm]
                        trace["steps"].append({
                            "type": "tool",
                            "step": step_idx,
                            "tool_name": fn,
                            "tool_args": args,
                            "ok": True,
                            "error": None,
                            "cached": True,
                            "tool_output": out_text,
                        })
                        messages.append({"role": "tool", "name": fn, "tool_name": fn, "content": out_text})

                        # unlock logic
                        if (not _sql_output_is_failure(out_text)) and ((not force_non_empty) or (not _sql_output_is_empty(out_text))):
                            did_unlock_finish = True
                        continue

                    trace["sql_queries"].append(sql_text)

                try:
                    result = await mcp.call_tool(fn, args)
                    out_text = tool_result_to_text(result)
                    ok, err = True, None
                except Exception as e:
                    out_text = f"[TOOL_ERROR] {repr(e)}"
                    ok, err = False, repr(e)

                # cache SQL if good execution
                if is_sql and ok and (not _sql_output_is_failure(out_text)) and sql_norm:
                    trace.setdefault("sql_cache", {})[sql_norm] = out_text

                # unlock finish if (success) and (non-empty if required)
                if fn.endswith("execute_mimic_query") and ok and (not _sql_output_is_failure(out_text)):
                    if (not force_non_empty) or (not _sql_output_is_empty(out_text)):
                        did_unlock_finish = True

                trace["steps"].append(
                    {
                        "type": "tool",
                        "step": step_idx,
                        "tool_name": fn,
                        "tool_args": args,
                        "ok": ok,
                        "error": err,
                        "tool_output": out_text,
                    }
                )
                messages.append({"role": "tool", "name": fn, "tool_name": fn, "content": out_text})

        trace["error"] = "max_steps_exceeded"
        return trace.get("final_answer", ""), trace


async def run_benchmark_csv(args) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / f"bench_{ts}.csv"

    traces_dir = out_dir / "traces"
    if args.save_trace:
        safe_model = re.sub(r"[^A-Za-z0-9._-]+", "_", str(args.model))
        traces_dir = traces_dir / safe_model
        traces_dir.mkdir(parents=True, exist_ok=True)

    # read CSV
    rows = []
    with open(args.benchmark_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if args.prompt_col not in reader.fieldnames:
            raise ValueError(f"prompt_col='{args.prompt_col}' not found. Available columns: {reader.fieldnames}")
        if args.target_col and (args.target_col not in reader.fieldnames):
            raise ValueError(f"target_col='{args.target_col}' not found. Available columns: {reader.fieldnames}")
        for r in reader:
            q = (r.get(args.prompt_col) or "").strip()
            if q:
                rows.append(r)

    if args.limit and args.limit > 0:
        rows = rows[: args.limit]

    with open(summary_path, "w", newline="", encoding="utf-8") as wf:
        fieldnames = [
            "row_idx",
            "prompt",
            "answer",
            "answer_json",
            "answer_json_error",
            "target_raw",
            "target_parsed",
            "error",
            "sql_queries_count",
            "tool_steps_count",
            "trace_path",
        ]
        writer = csv.DictWriter(wf, fieldnames=fieldnames)
        writer.writeheader()

        for i, r in enumerate(rows):
            prompt = (r.get(args.prompt_col) or "").strip()

            target_raw = r.get(args.target_col) if args.target_col else None
            target_parsed = parse_target_value(target_raw, list_delim=args.list_delim) if args.target_col else None

            trace_path = ""
            try:
                answer, trace = await chat_with_mcp_tools(
                    prompt=prompt,
                    mcp_config_path=args.config,
                    ollama_host=args.ollama_host,
                    model=args.model,
                    dataset=args.dataset,
                    think=args.think,
                    max_steps=args.max_steps,
                    structured_final=args.structured_final,
                    target_value=target_parsed,
                    infer_schema_from_target=args.infer_schema_from_target,
                    list_delim=args.list_delim,
                    tool_mode=args.tool_mode,
                    force_non_empty=args.force_non_empty,
                )

                if args.save_trace:
                    trace_path = str(traces_dir / f"{ts}_row{i:04d}.json")
                    with open(trace_path, "w", encoding="utf-8") as tf:
                        json.dump(trace, tf, ensure_ascii=False, indent=2)

                writer.writerow(
                    {
                        "row_idx": i,
                        "prompt": prompt,
                        "answer": answer,
                        "answer_json": trace.get("final_answer_json_str", ""),
                        "answer_json_error": trace.get("final_answer_json_error", ""),
                        "target_raw": "" if target_raw is None else str(target_raw),
                        "target_parsed": "" if target_parsed is None else json.dumps(target_parsed, ensure_ascii=False),
                        "error": trace.get("error", ""),
                        "sql_queries_count": len(trace.get("sql_queries", [])),
                        "tool_steps_count": sum(1 for s in trace.get("steps", []) if s.get("type") == "tool"),
                        "trace_path": trace_path,
                    }
                )
                wf.flush()

            except Exception as e:
                writer.writerow(
                    {
                        "row_idx": i,
                        "prompt": prompt,
                        "answer": "",
                        "answer_json": "",
                        "answer_json_error": "",
                        "target_raw": "" if target_raw is None else str(target_raw),
                        "target_parsed": "" if target_parsed is None else json.dumps(target_parsed, ensure_ascii=False),
                        "error": repr(e),
                        "sql_queries_count": 0,
                        "tool_steps_count": 0,
                        "trace_path": "",
                    }
                )
                wf.flush()

    return str(summary_path)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--config", default="/mnt/z/shishuo/mcp-servers.json", help="Path to mcp-servers.json")
    p.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    p.add_argument("--model", default="qwen2.5-coder:14b")
    p.add_argument("--dataset", default="mimic-iv-full", help="Optional: set_dataset before asking")

    p.add_argument("--think", action="store_true", help="Enable think mode if supported.")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--save-trace", action="store_true")
    p.add_argument("--out-dir", default="/mnt/z/shishuo/bench_logs")

    # benchmark
    p.add_argument("--benchmark-csv", default="/mnt/z/shishuo/m4_proj/EHRSQL_benchmark.csv")
    p.add_argument("--prompt-col", default="Query")
    p.add_argument("--target-col", default="Golden Truth")
    p.add_argument("--limit", type=int, default=0, help="run first N rows if >0; 0 means all")

    # structured output
    p.add_argument("--structured-final", action="store_true", help='Force final answer as JSON {"answer": ... | null}')
    p.add_argument("--infer-schema-from-target", action="store_true", help="Infer answer type from target (still allows null)")
    p.add_argument("--list-delim", default=";", help="Parse delimited target strings as list")

    # policy knobs
    p.add_argument("--tool-mode", choices=["whitelist", "all"], default="whitelist",
                   help="Expose only necessary tools (whitelist) or all tools.")
    p.add_argument("--force-non-empty", action="store_true",
                   help="Require at least one NON-EMPTY SQL result before allowing final answer.")

    return p.parse_args()


async def _amain():
    args = parse_args()

    try:
        if args.benchmark_csv:
            if not os.path.exists(args.benchmark_csv):
                raise FileNotFoundError(f"benchmark_csv not found: {args.benchmark_csv}")
            summary_path = await run_benchmark_csv(args)
            print(f"\n✅ Benchmark summary saved: {summary_path}")
            return

    finally:
        await asyncio.sleep(0.2)
        gc.collect()


if __name__ == "__main__":
    asyncio.run(_amain())
