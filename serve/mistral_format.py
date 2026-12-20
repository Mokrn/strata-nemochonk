"""Mistral 5 Nano (Tekken) chat formatter and streaming token parser."""
from __future__ import annotations

import base64
import codecs
import hashlib
import io
import json
import os
import re
import struct
import uuid
from typing import Any

try:
    from PIL import Image, ImageOps
    HAS_PIL = True
except Exception:
    HAS_PIL = False

# Verified from NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf tokenizer.ggml.tokens
BOS_ID = 1
EOS_ID = 2
INST_OPEN_ID = 3
INST_CLOSE_ID = 4
AVAIL_TOOLS_OPEN_ID = 5
AVAIL_TOOLS_CLOSE_ID = 6
TOOL_RESULTS_OPEN_ID = 7
TOOL_RESULTS_CLOSE_ID = 8
TOOL_CALLS_ID = 9
IMG_ID = 10
PAD_ID = 11
SYS_OPEN_ID = 17
SYS_CLOSE_ID = 18
ARGS_ID = 32
CALL_ID_ID = 33
THINK_OPEN_ID = 34
THINK_CLOSE_ID = 35
SETTINGS_OPEN_ID = 36
SETTINGS_CLOSE_ID = 37


def normalize_effort(effort: str | None) -> str:
    if not effort:
        return "high"
    e = str(effort).strip().lower()
    if e in ("minimal", "none", "low", "off"):
        return "low"
    if e in ("max", "xhigh"):
        return "max"
    return "high"


def decode_image_data(url_or_b64: str, media_type: str | None = None) -> tuple[bytes, str]:
    """Decode data URL, base64 payload, or local file path into normalized PNG/JPEG bytes + sha256 hex."""
    s = str(url_or_b64 or "").strip()
    if s.startswith("data:"):
        header, _, payload = s.partition(",")
        if ";base64" in header:
            raw = base64.b64decode(payload)
        else:
            raw = payload.encode("utf-8")
    elif s.startswith("file://"):
        with open(s[7:], "rb") as f:
            raw = f.read()
    elif os.path.exists(s):
        with open(s, "rb") as f:
            raw = f.read()
    else:
        raw = base64.b64decode(s)

    if HAS_PIL:
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im = ImageOps.exif_transpose(im)
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                raw = buf.getvalue()
        except Exception:
            pass
    return raw, hashlib.sha256(raw).hexdigest()


def _normalize_openai_tools(tools: list[dict] | None) -> list[dict]:
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            fn = t["function"]
            out.append({
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                },
            })
        elif "name" in t and "input_schema" in t:
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description") or "",
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            })
        elif "name" in t and ("parameters" in t or "description" in t):
            out.append({
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description") or "",
                    "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                },
            })
    return out


def normalize_openai_messages(messages: list[dict]) -> list[dict]:
    norm = []
    for m in messages or []:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        item: dict[str, Any] = {"role": role, "parts": []}
        content = m.get("content")
        if isinstance(content, str):
            if content:
                item["parts"].append({"type": "text", "text": content})
        elif isinstance(content, list):
            for p in content:
                if not isinstance(p, dict):
                    continue
                pt = p.get("type", "")
                if pt in ("text", "input_text"):
                    txt = p.get("text", "")
                    if txt:
                        item["parts"].append({"type": "text", "text": txt})
                elif pt == "image_url":
                    u = p.get("image_url")
                    url = u.get("url", "") if isinstance(u, dict) else str(u or "")
                    raw, sha = decode_image_data(url)
                    item["parts"].append({"type": "image", "bytes": raw, "sha256": sha})
                elif pt == "input_image":
                    url = p.get("image_url", "")
                    raw, sha = decode_image_data(url)
                    item["parts"].append({"type": "image", "bytes": raw, "sha256": sha})
                elif pt == "thinking" and role == "assistant":
                    item["parts"].append({
                        "type": "thinking",
                        "thinking": p.get("thinking", ""),
                        "closed": p.get("closed", True),
                    })
        if role == "assistant":
            if m.get("reasoning_content"):
                item["reasoning_content"] = str(m["reasoning_content"])
            tcs = m.get("tool_calls") or []
            if tcs:
                item["tool_calls"] = tcs
            if m.get("prefix"):
                item["prefix"] = True
        if role == "tool":
            item["tool_call_id"] = m.get("tool_call_id", "")
        norm.append(item)
    return norm


def normalize_anthropic_request(body: dict) -> tuple[list[dict], list[dict], str, bool]:
    """Convert Anthropic /v1/messages body -> (messages, tools, effort, thinking_disabled)."""
    norm: list[dict] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        norm.append({"role": "system", "parts": [{"type": "text", "text": sys_val}]})
    elif isinstance(sys_val, list):
        parts = []
        for blk in sys_val:
            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                parts.append({"type": "text", "text": blk["text"]})
        if parts:
            norm.append({"role": "system", "parts": parts})

    for m in body.get("messages") or []:
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            norm.append({"role": role, "parts": ([{"type": "text", "text": content}] if content else [])})
            continue
        if not isinstance(content, list):
            continue
        parts: list[dict] = []
        tool_calls: list[dict] = []
        reasoning_buf: list[str] = []
        tool_msgs: list[dict] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            bt = blk.get("type", "")
            if bt == "text":
                if blk.get("text"):
                    parts.append({"type": "text", "text": blk["text"]})
            elif bt == "thinking":
                if blk.get("thinking"):
                    reasoning_buf.append(str(blk["thinking"]))
            elif bt == "image":
                src = blk.get("source") or {}
                if src.get("type") == "base64":
                    raw, sha = decode_image_data(src.get("data", ""), src.get("media_type"))
                    parts.append({"type": "image", "bytes": raw, "sha256": sha})
                elif src.get("type") == "url":
                    raw, sha = decode_image_data(src.get("url", ""))
                    parts.append({"type": "image", "bytes": raw, "sha256": sha})
            elif bt == "tool_use" and role == "assistant":
                tool_calls.append({
                    "id": blk.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": blk.get("name", ""),
                        "arguments": json.dumps(blk.get("input") or {}, ensure_ascii=False),
                    },
                })
            elif bt == "tool_result":
                res_c = blk.get("content")
                tparts: list[dict] = []
                if isinstance(res_c, str):
                    if res_c:
                        tparts.append({"type": "text", "text": res_c})
                elif isinstance(res_c, list):
                    for rb in res_c:
                        if not isinstance(rb, dict):
                            continue
                        if rb.get("type") == "text" and rb.get("text"):
                            tparts.append({"type": "text", "text": rb["text"]})
                        elif rb.get("type") == "image":
                            src = rb.get("source") or {}
                            if src.get("type") == "base64":
                                raw, sha = decode_image_data(src.get("data", ""), src.get("media_type"))
                                tparts.append({"type": "image", "bytes": raw, "sha256": sha})
                tool_msgs.append({
                    "role": "tool",
                    "tool_call_id": blk.get("tool_use_id", ""),
                    "parts": tparts,
                })
        if parts or reasoning_buf or tool_calls:
            item: dict[str, Any] = {"role": role, "parts": parts}
            if reasoning_buf:
                item["reasoning_content"] = "\n".join(reasoning_buf)
            if tool_calls:
                item["tool_calls"] = tool_calls
            norm.append(item)
        norm.extend(tool_msgs)

    tools = _normalize_openai_tools(body.get("tools"))
    thinking_cfg = body.get("thinking")
    thinking_disabled = isinstance(thinking_cfg, dict) and thinking_cfg.get("type") == "disabled"
    effort = normalize_effort(body.get("reasoning_effort") or (body.get("output_config") or {}).get("effort"))
    if thinking_disabled:
        effort = "low"
    return norm, tools, effort, thinking_disabled


def normalize_responses_request(body: dict) -> tuple[list[dict], list[dict], str, dict | None]:
    """Convert OpenAI /v1/responses body -> (messages, tools, effort, json_schema)."""
    msgs: list[dict] = []
    if body.get("instructions"):
        msgs.append({"role": "system", "content": str(body["instructions"])})
    inp = body.get("input")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    elif isinstance(inp, list):
        for item in inp:
            if isinstance(item, str):
                msgs.append({"role": "user", "content": item})
            elif isinstance(item, dict):
                it = item.get("type", "message")
                if it == "function_call":
                    msgs.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:8]}",
                            "type": "function",
                            "function": {
                                "name": item.get("name", ""),
                                "arguments": item.get("arguments", "{}"),
                            },
                        }],
                    })
                elif it == "function_call_output":
                    out_v = item.get("output", "")
                    msgs.append({
                        "role": "tool",
                        "tool_call_id": item.get("call_id", ""),
                        "content": out_v if isinstance(out_v, str) else json.dumps(out_v, ensure_ascii=False),
                    })
                else:
                    msgs.append({
                        "role": item.get("role", "user"),
                        "content": item.get("content", ""),
                    })
    tools = _normalize_openai_tools(body.get("tools"))
    r_cfg = body.get("reasoning") or {}
    effort = normalize_effort(r_cfg.get("effort") if isinstance(r_cfg, dict) else None)
    json_schema = None
    tf = (body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None
    if isinstance(tf, dict) and tf.get("type") == "json_schema" and tf.get("schema"):
        json_schema = tf["schema"]
    return normalize_openai_messages(msgs), tools, effort, json_schema


def build_prompt_segments(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str = "high",
    json_schema: dict | None = None,
    thinking_disabled: bool = False,
) -> list[tuple[str, Any]]:
    """Return ordered segments: [("text", str), ("image", {"bytes": ..., "sha256": ...}), ...]
    matching NemoChonk GGUF tokenizer.chat_template verbatim."""
    tools = _normalize_openai_tools(tools)
    effort = normalize_effort(reasoning_effort)
    segs: list[tuple[str, Any]] = [("text", "<s>")]

    def add_text(s: str) -> None:
        if not s:
            return
        if segs and segs[-1][0] == "text":
            segs[-1] = ("text", segs[-1][1] + s)
        else:
            segs.append(("text", s))

    def emit_parts(parts: list[dict], role: str, state_text: bool) -> bool:
        sep = "\n\n" if state_text else ""
        for p in parts:
            pt = p.get("type")
            if pt == "text":
                t = p.get("text", "")
                if t:
                    add_text(sep + t)
                    sep = ""
                    state_text = True
            elif pt == "image" and role in ("user", "tool"):
                segs.append(("image", {"bytes": p["bytes"], "sha256": p["sha256"]}))
                sep = ""
                state_text = False
            elif pt == "thinking" and role == "assistant":
                add_text("[THINK]" + p.get("thinking", ""))
                if p.get("closed", True):
                    add_text("[/THINK]")
                sep = ""
                state_text = False
        return state_text

    first_user = True
    calls: list[dict] = []
    results: list[dict] = []
    state_text = False
    n = len(messages)

    for idx, msg in enumerate(messages):
        role = msg.get("role", "user")
        first = (idx == 0) or (messages[idx - 1].get("role") != role)
        last = (idx == n - 1) or (messages[idx + 1].get("role") != role)
        if first or role == "system":
            state_text = False

        if role == "system":
            add_text("[SYSTEM_PROMPT]")
            state_text = emit_parts(msg.get("parts") or [], "system", state_text)
            add_text("[/SYSTEM_PROMPT]")
        elif role == "user":
            if first_user:
                first_user = False
                if tools:
                    parts_json = [json.dumps(t, ensure_ascii=False, separators=(",", ": ")) for t in tools]
                    add_text("[AVAILABLE_TOOLS][" + ", ".join(parts_json) + "][/AVAILABLE_TOOLS]")
                settings: dict[str, Any] = {}
                if json_schema is not None:
                    settings["json_schema"] = json_schema
                settings["reasoning_effort"] = effort
                add_text("[MODEL_SETTINGS]" + json.dumps(settings, ensure_ascii=False) + "[/MODEL_SETTINGS]")
            if first:
                add_text("[INST]")
            state_text = emit_parts(msg.get("parts") or [], "user", state_text)
            if last:
                add_text("[/INST]")
        elif role == "assistant":
            rc = msg.get("reasoning_content")
            if rc:
                add_text("[THINK]" + str(rc) + "[/THINK]")
                state_text = False
            state_text = emit_parts(msg.get("parts") or [], "assistant", state_text)
            if first:
                calls = []
            calls = calls + list(msg.get("tool_calls") or [])
            if last:
                for c in calls:
                    fn = c.get("function") or {}
                    args = fn.get("arguments")
                    if args is None:
                        args_str = "{}"
                    elif isinstance(args, str):
                        args_str = args
                    else:
                        args_str = json.dumps(args, ensure_ascii=False)
                    add_text(f"[TOOL_CALLS]{fn.get("name", "")}[ARGS]{args_str}")
                if not msg.get("prefix"):
                    add_text("</s>")
        elif role == "tool":
            results.append(msg)
            if last:
                ordered_ids = [c.get("id") for c in calls if c.get("id")]
                emitted = set()
                for cid in ordered_ids:
                    for ri, r in enumerate(results):
                        if r.get("tool_call_id") == cid:
                            add_text("[TOOL_RESULTS]")
                            emit_parts(r.get("parts") or [], "tool", False)
                            add_text("[/TOOL_RESULTS]")
                            emitted.add(ri)
                for ri, r in enumerate(results):
                    if ri not in emitted:
                        add_text("[TOOL_RESULTS]")
                        emit_parts(r.get("parts") or [], "tool", False)
                        add_text("[/TOOL_RESULTS]")
                results = []
                calls = []

    if thinking_disabled:
        add_text("[THINK][/THINK]")
    return segs


def load_piece_table(path: str) -> tuple[list[bytes], list[bytes]]:
    with open(path, "rb") as f:
        hdr = f.read(8)
        magic, n_vocab = struct.unpack("<II", hdr)
        if magic != 0x544F4B50:
            raise ValueError(f"Bad piece table magic: {hex(magic)}")
        raw_p: list[bytes] = []
        clean_p: list[bytes] = []
        for _ in range(n_vocab):
            rl, cl = struct.unpack("<HH", f.read(4))
            rb = f.read(rl) if rl else b""
            cb = f.read(cl) if cl else b""
            raw_p.append(rb)
            clean_p.append(cb)
        return raw_p, clean_p


class _StopBuffer:
    def __init__(self, stops: list[str] | None):
        self.stops = [s for s in (stops or []) if s]
        self.max_len = max((len(s) for s in self.stops), default=0)
        self.buf = ""
        self.hit = False
        self.matched_stop: str | None = None

    def push(self, chunk: str) -> str:
        if not self.stops or not chunk:
            return chunk
        self.buf += chunk
        earliest = -1
        hit_s = None
        for s in self.stops:
            idx = self.buf.find(s)
            if idx != -1 and (earliest == -1 or idx < earliest):
                earliest = idx
                hit_s = s
        if earliest != -1:
            out = self.buf[:earliest]
            self.buf = ""
            self.hit = True
            self.matched_stop = hit_s
            return out
        hold = max(0, self.max_len - 1)
        if len(self.buf) > hold:
            out = self.buf[: len(self.buf) - hold]
            self.buf = self.buf[len(self.buf) - hold :]
            return out
        return ""

    def flush(self) -> str:
        out = self.buf
        self.buf = ""
        return out



def repair_tool_args_json(raw_args: str, tool_name: str = "") -> tuple[str, bool]:
    """Repair common Tekken/LLM malformed tool-call JSON (e.g. {" -> "{ swap after colon).
    Returns (json_str, was_repaired). Valid dict JSON is returned verbatim."""
    s = (raw_args or "").strip() or "{}"
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return s, False
    except Exception:
        pass

    cand = s
    if cand.startswith("```"):
        cand = re.sub(r'^```(?:json)?\s*', '', cand)
        cand = re.sub(r'\s*```$', '', cand).strip()
        try:
            obj = json.loads(cand, strict=False)
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False), True
        except Exception:
            pass

    try:
        obj = json.loads(cand, strict=False)
        if isinstance(obj, dict):
            return json.dumps(obj, ensure_ascii=False), True
    except Exception:
        pass

    # Fix 1: Tekken single-token swap after ":" — {"... -> "{... and ["... -> "[...
    p1 = re.compile(r'(?<=:)(\s*)\{"((?:[^"\\]|\\.)*)"(\s*[,}])')
    p2 = re.compile(r'(?<=:)(\s*)\["((?:[^"\\]|\\.)*)"(\s*[,}])')
    p3 = re.compile(r',\s*([}\]])')
    for pat, repl in ((p1, r'\1"{\2"\3'), (p2, r'\1"[\2"\3'), (p3, r'\1')):
        nxt = pat.sub(repl, cand)
        if nxt != cand:
            cand = nxt
            try:
                obj = json.loads(cand, strict=False)
                if isinstance(obj, dict):
                    return json.dumps(obj, ensure_ascii=False), True
            except Exception:
                pass

    # Fix 2: Unclosed trailing quote / bracket / brace
    for suffix in ("}", "\"}", "\"]}", "]}"):
        try:
            obj = json.loads(cand + suffix, strict=False)
            if isinstance(obj, dict):
                return json.dumps(obj, ensure_ascii=False), True
        except Exception:
            pass

    return s, False

class MistralStreamParser:
    """Exact token-ID state machine for [THINK]...[/THINK] and [TOOL_CALLS]<name>[ARGS]<json>."""

    def __init__(self, clean_pieces: list[bytes], stop_strings: list[str] | None = None):
        self.clean_pieces = clean_pieces
        self.n_vocab = len(clean_pieces)
        self.state = "init"  # init | reasoning | content | tool_name | tool_call_id | tool_args
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.stop_buf = _StopBuffer(stop_strings)
        self.hit_stop = False
        self.matched_stop: str | None = None
        self.thinking_tokens = 0
        self.answer_tokens = 0
        self.tool_calls_emitted = 0
        self._cur_tool_name = ""
        self._cur_tool_id = ""
        self._cur_tool_args = ""
        self._in_tool = False

    def _decode_piece(self, tid: int) -> str:
        if 0 <= tid < self.n_vocab:
            return self.dec.decode(self.clean_pieces[tid], final=False)
        return ""

    def _flush_dec(self) -> str:
        return self.dec.decode(b"", final=True)

    def _emit_pending_tool(self) -> list[tuple[str, Any]]:
        if not self._in_tool:
            return []
        name = self._cur_tool_name.strip()
        args = self._cur_tool_args.strip() or "{}"
        cid = self._cur_tool_id.strip() or f"call_{uuid.uuid4().hex[:8]}"
        self._cur_tool_name = ""
        self._cur_tool_id = ""
        self._cur_tool_args = ""
        self._in_tool = False
        if not name:
            return []
        args, repaired = repair_tool_args_json(args, name)
        if repaired:
            print(f"[nemochonk] repaired malformed tool args for {name}", flush=True)
        self.tool_calls_emitted += 1
        return [("tool_call", {"id": cid, "name": name, "arguments": args})]

    def feed(self, tid: int) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []

        if tid == EOS_ID:
            rem = self._flush_dec()
            if rem:
                if self.state == "reasoning":
                    events.append(("reasoning", rem))
                elif self.state == "tool_args":
                    self._cur_tool_args += rem
                elif self.state == "tool_name":
                    self._cur_tool_name += rem
                else:
                    s = self.stop_buf.push(rem)
                    if s:
                        events.append(("content", s))
            events.extend(self._emit_pending_tool())
            return events

        if tid == THINK_OPEN_ID:
            if self.state == "init":
                self.state = "reasoning"
                return events
        if tid == THINK_CLOSE_ID:
            if self.state == "reasoning":
                rem = self._flush_dec()
                if rem:
                    events.append(("reasoning", rem))
                self.dec = codecs.getincrementaldecoder("utf-8")("replace")
                self.state = "content"
                return events
        if tid == TOOL_CALLS_ID:
            rem = self._flush_dec()
            if rem:
                if self.state == "reasoning":
                    events.append(("reasoning", rem))
                elif self.state == "tool_args":
                    self._cur_tool_args += rem
                elif self.state == "content":
                    s = self.stop_buf.push(rem)
                    if s:
                        events.append(("content", s))
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
            events.extend(self._emit_pending_tool())
            self._in_tool = True
            self.state = "tool_name"
            return events
        if tid == CALL_ID_ID and self._in_tool:
            self._cur_tool_name += self._flush_dec()
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
            self.state = "tool_call_id"
            return events
        if tid == ARGS_ID and self._in_tool:
            if self.state == "tool_name":
                self._cur_tool_name += self._flush_dec()
            elif self.state == "tool_call_id":
                self._cur_tool_id += self._flush_dec()
            self.dec = codecs.getincrementaldecoder("utf-8")("replace")
            self.state = "tool_args"
            return events

        piece = self._decode_piece(tid)
        if self.state == "reasoning":
            self.thinking_tokens += 1
            if piece:
                events.append(("reasoning", piece))
        elif self.state == "tool_name":
            self._cur_tool_name += piece
        elif self.state == "tool_call_id":
            self._cur_tool_id += piece
        elif self.state == "tool_args":
            self._cur_tool_args += piece
        else:
            if self.state == "init":
                self.state = "content"
            self.answer_tokens += 1
            if piece:
                out = self.stop_buf.push(piece)
                if out:
                    events.append(("content", out))
                if self.stop_buf.hit:
                    self.hit_stop = True
                    self.matched_stop = self.stop_buf.matched_stop
        return events

    def finish(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        rem = self._flush_dec()
        if rem:
            if self.state == "reasoning":
                events.append(("reasoning", rem))
            elif self.state == "tool_args":
                self._cur_tool_args += rem
            elif self.state == "tool_name":
                self._cur_tool_name += rem
            else:
                out = self.stop_buf.push(rem)
                if out:
                    events.append(("content", out))
        if not self.stop_buf.hit and self.state not in ("reasoning", "tool_name", "tool_call_id", "tool_args"):
            tail = self.stop_buf.flush()
            if tail:
                events.append(("content", tail))
        events.extend(self._emit_pending_tool())
        return events
