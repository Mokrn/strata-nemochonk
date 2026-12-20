#!/usr/bin/env python3
"""Production HTTP/SSE server for strata-nemochonk (Mistral 5 Nano MXFP4 + K620 Vision).
Endpoints:
  POST /v1/chat/completions
  POST /v1/messages  (alias: /v1/v1/messages)
  POST /v1/messages/count_tokens  (alias: /v1/v1/messages/count_tokens)
  POST /v1/responses
  GET  /health, /v1/models, /models, /props, /slots, /v1/status, /metrics
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import struct
import os
import signal
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from engine_client import EngineDaemon, VisionTokDaemon, make_cache_key_img, make_cache_key_tok
from guards import ContextOverflowError, LoopDetector, compute_max_tokens, compute_thinking_budget
from mistral_format import (
    EOS_ID,
    MistralStreamParser,
    THINK_CLOSE_ID,
    build_prompt_segments,
    normalize_anthropic_request,
    normalize_effort,
    normalize_openai_messages,
    normalize_responses_request,
)

V1_V1_ALIASES = {
    "/v1/v1/messages": "/v1/messages",
    "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens",
}


class ServerState:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model_name = cfg.get("model_name", "mistral-5-nano-mxfp4")
        self.host = cfg.get("host", "0.0.0.0")
        self.port = int(cfg.get("port", 8080))
        self.fit_max_tokens = bool(cfg.get("fit_max_tokens", True))
        self.cfg_reasoning_budget = int(cfg.get("reasoning_budget_tokens", 8192))
        self.reasoning_close_retry = bool(cfg.get("reasoning_close_retry", True))
        self.reasoning_loop_recovery = cfg.get("reasoning_loop_recovery", "recover")
        self.repeat_stop_tokens = int(cfg.get("repeat_stop_tokens", 128))

        self.vision_tok = VisionTokDaemon(cfg["model"], cfg.get("vision"))
        self.engine = EngineDaemon(cfg)

        self.wrap_up_toks: list[int] = []
        self.loop_wrap_toks: list[int] = []
        self._last_prompt_hash: str = ""
        self._same_prompt_streak: int = 0
        self.default_sampling: dict[str, Any] = dict(cfg.get("sampling") or {})

    def start(self) -> None:
        self.vision_tok.start()
        self.wrap_up_toks = self.vision_tok.encode_text(
            "\n\nI have thought enough. Let me now provide a concise, direct final answer."
        ) + [THINK_CLOSE_ID]
        self.loop_wrap_toks = self.vision_tok.encode_text(
            "\n\nI noticed repetition in my thinking. Let me stop repeating and give the final answer now."
        ) + [THINK_CLOSE_ID]
        self.engine.start()

    def close(self) -> None:
        self.engine.close()
        self.vision_tok.close()

    def encode_segments(self, segs: list[tuple[str, Any]]) -> tuple[list[int], list[int], bytes, int, float, int]:
        """Returns (seq_ids, cache_keys, img_embds_bytes, n_img_total, vision_ms, vision_cache_hits)."""
        seq_ids: list[int] = []
        cache_keys: list[int] = []
        emb_parts: list[bytes] = []
        n_img_total = 0
        vision_ms = 0.0
        vision_hits = 0

        for kind, val in segs:
            if kind == "text":
                toks = self.vision_tok.encode_text(val)
                seq_ids.extend(toks)
                cache_keys.extend(make_cache_key_tok(t) for t in toks)
            elif kind == "image":
                sub_ids, emb_bytes, h64, hit, ms = self.vision_tok.encode_image_bytes(val["bytes"], val["sha256"])
                vision_ms += ms
                if hit:
                    vision_hits += 1
                for sid in sub_ids:
                    if sid < 0:
                        local_idx = ~sid
                        global_idx = n_img_total + local_idx
                        seq_ids.append(~global_idx)
                        cache_keys.append(make_cache_key_img(h64, local_idx))
                    else:
                        seq_ids.append(sid)
                        cache_keys.append(make_cache_key_tok(sid))
                n_img_total += sum(1 for sid in sub_ids if sid < 0)
                if emb_bytes:
                    emb_parts.append(emb_bytes)
        return seq_ids, cache_keys, b"".join(emb_parts), n_img_total, vision_ms, vision_hits

    def execute_generation(
        self,
        *,
        segs: list[tuple[str, Any]],
        requested_max: int | None,
        sampling: dict[str, Any],
        stop_strings: list[str] | None,
        req_reasoning_budget: int | None,
        thinking_disabled: bool,
        cancel_ev: threading.Event,
        on_event: Callable[[str, Any], None] | None = None,
    ) -> dict[str, Any]:
        """Run one full generation with Prefix Cache, reasoning budget forced-close,
        close-retry, and loop recovery."""
        seq_ids, cache_keys, img_bytes, n_img, vision_ms, vision_hits = self.encode_segments(segs)
        prompt_len = len(seq_ids)
        max_new = compute_max_tokens(prompt_len, self.engine.max_ctx, requested_max, self.fit_max_tokens)
        think_budget = compute_thinking_budget(
            req_reasoning_budget, self.cfg_reasoning_budget, max_new, thinking_disabled
        )

        parser = MistralStreamParser(self.vision_tok.clean_pieces, stop_strings)
        loop_det = LoopDetector(self.repeat_stop_tokens)

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        def dispatch(ev_list: list[tuple[str, Any]]) -> None:
            for kind, data in ev_list:
                if kind == "reasoning":
                    reasoning_parts.append(data)
                elif kind == "content":
                    content_parts.append(data)
                elif kind == "tool_call":
                    tool_calls.append(data)
                if on_event:
                    on_event(kind, data)

        cur_seq = list(seq_ids)
        cur_keys = list(cache_keys)
        emitted_toks = 0
        total_pf_ms = 0.0
        total_dec_ms = 0.0
        total_gen_raw = 0
        first_reused = 0
        budget_closed = False
        close_retried = False
        loop_recovered = False
        finish_reason = "stop"
        total_misses = 0
        total_swaps = 0

        prompt_hash = hashlib.sha256(struct.pack(f"<{len(seq_ids)}i", *seq_ids)).hexdigest()
        sampling = dict(sampling)
        if not self.engine.gen_lock.acquire(blocking=True, timeout=600):
            raise TimeoutError("Timed out waiting for inference slot")
        try:
            if prompt_hash == self._last_prompt_hash:
                self._same_prompt_streak += 1
            else:
                self._last_prompt_hash = prompt_hash
                self._same_prompt_streak = 0
            if self._same_prompt_streak >= 1 and sampling.get("temperature", 0.0) <= 0.0:
                sampling["temperature"] = min(0.8, 0.25 * self._same_prompt_streak)
                sampling["top_p"] = min(float(sampling.get("top_p", 1.0)), 0.95)
                sampling["seed"] = 0
                print(
                    f"[nemochonk] identical prompt retry #{self._same_prompt_streak} with temp=0.0 "
                    f"-> bumping temperature={sampling['temperature']:.2f}, top_p={sampling['top_p']:.2f}",
                    flush=True,
                )
            self.engine.active_request = {
                "prompt_tokens": prompt_len,
                "max_tokens": max_new,
                "started_at": time.time(),
            }
            round_idx = 0
            while emitted_toks < max_new and not cancel_ev.is_set():
                rem_max = max_new - emitted_toks
                round_toks: list[int] = []
                stopped_for_inject: list[int] | None = None
                stop_tag = ""
                done_info: dict[str, Any] = {}
                stopping = False

                for ev_k, ev_v in self.engine.run_gen(
                    cur_seq, cur_keys, img_bytes, n_img, rem_max, [EOS_ID], sampling
                ):
                    if ev_k == "resume":
                        if round_idx == 0:
                            first_reused = ev_v["matched"]
                        if on_event:
                            on_event("resume", ev_v)
                    elif ev_k == "pp":
                        if on_event:
                            on_event("pp", ev_v)
                    elif ev_k == "tok":
                        tid = ev_v
                        if stopping:
                            # Keep non-EOS in-flight tokens so next round hits exact checkpoint
                            if stopped_for_inject is not None and tid != EOS_ID:
                                round_toks.append(tid)
                                emitted_toks += 1
                            continue

                        round_toks.append(tid)
                        emitted_toks += 1

                        if cancel_ev.is_set():
                            stopping = True
                            self.engine.send_stop()
                            finish_reason = "stop"
                            continue

                        dispatch(parser.feed(tid))

                        if parser.hit_stop:
                            stopping = True
                            self.engine.send_stop()
                            finish_reason = "stop"
                            continue

                        # Guard 1: reasoning_budget_tokens forced close
                        if (
                            think_budget > 0
                            and not budget_closed
                            and parser.state == "reasoning"
                            and parser.thinking_tokens >= think_budget
                            and tid != EOS_ID
                            and (max_new - emitted_toks) >= 24
                        ):
                            budget_closed = True
                            stopping = True
                            stopped_for_inject = self.wrap_up_toks
                            stop_tag = "reasoning_budget"
                            self.engine.send_stop()
                            print(
                                f"[nemochonk] thinking budget reached ({parser.thinking_tokens}/{think_budget}): "
                                f"injecting [/THINK]",
                                flush=True,
                            )
                            continue

                        # Guard 2: repetition / loop detection
                        if tid != EOS_ID:
                            loop_hit = loop_det.push(tid, parser.state == "reasoning")
                            if loop_hit:
                                stopping = True
                                self.engine.send_stop()
                                if (
                                    parser.state == "reasoning"
                                    and self.reasoning_loop_recovery == "recover"
                                    and not loop_recovered
                                    and (max_new - emitted_toks) >= 24
                                ):
                                    loop_recovered = True
                                    loop_det.reset_after_recovery()
                                    stopped_for_inject = self.loop_wrap_toks
                                    stop_tag = f"loop_recover:{loop_hit}"
                                    print(
                                        f"[nemochonk] reasoning loop ({loop_hit}): recovering with [/THINK]",
                                        flush=True,
                                    )
                                else:
                                    finish_reason = "length"
                                    stop_tag = f"loop_stop:{loop_hit}"
                                    print(
                                        f"[nemochonk] repeat/loop stop ({loop_hit}): ending reply",
                                        flush=True,
                                    )
                    elif ev_k == "done":
                        done_info = ev_v

                total_pf_ms += done_info.get("pf_ms", 0.0)
                total_dec_ms += done_info.get("dec_ms", 0.0)
                total_gen_raw += done_info.get("n_gen", len(round_toks))
                total_misses += done_info.get("misses", 0)
                total_swaps += done_info.get("swaps", 0)

                if stopped_for_inject is not None and not cancel_ev.is_set():
                    cur_seq = cur_seq + round_toks + stopped_for_inject
                    cur_keys = cur_keys + [make_cache_key_tok(t) for t in round_toks + stopped_for_inject]
                    # Feed injected [/THINK] into parser so state switches cleanly to content
                    for t in stopped_for_inject:
                        if t == THINK_CLOSE_ID:
                            dispatch(parser.feed(t))
                    round_idx += 1
                    continue

                reason = done_info.get("reason", "stop")
                # Guard 3: reasoning_close_retry when EOS hits inside [THINK] with no answer
                if (
                    reason == "eos"
                    and self.reasoning_close_retry
                    and not close_retried
                    and parser.state == "reasoning"
                    and parser.answer_tokens == 0
                    and parser.tool_calls_emitted == 0
                    and (max_new - emitted_toks) >= 24
                    and not cancel_ev.is_set()
                ):
                    close_retried = True
                    trimmed = [t for t in round_toks if t != EOS_ID]
                    cur_seq = cur_seq + trimmed + [THINK_CLOSE_ID]
                    cur_keys = cur_keys + [make_cache_key_tok(t) for t in trimmed] + [make_cache_key_tok(THINK_CLOSE_ID)]
                    dispatch(parser.feed(THINK_CLOSE_ID))
                    print("[nemochonk] EOS inside [THINK] with empty answer: close-retry with [/THINK]", flush=True)
                    round_idx += 1
                    continue

                if stop_tag.startswith("loop_stop"):
                    finish_reason = "length"
                elif parser.hit_stop:
                    finish_reason = "stop"
                elif reason == "length":
                    finish_reason = "length"
                else:
                    finish_reason = "stop"
                break

            dispatch(parser.finish())
            if tool_calls and finish_reason == "stop":
                finish_reason = "tool_calls"

            # Telemetry accounting
            self.engine.total_requests += 1
            self.engine.total_prompt_tokens += prompt_len
            self.engine.total_cached_tokens += first_reused
            self.engine.total_gen_tokens += emitted_toks
            pf_new = max(1, prompt_len - first_reused)
            pf_tps = (1000.0 * pf_new / total_pf_ms) if total_pf_ms > 0 else 0.0
            gen_tps = (1000.0 * max(1, total_gen_raw - 1) / total_dec_ms) if total_dec_ms > 0 else 0.0
            timings = {
                "cache_n": first_reused,
                "prompt_n": pf_new,
                "prompt_ms": round(total_pf_ms, 2),
                "prompt_per_second": round(pf_tps, 2),
                "predicted_n": emitted_toks,
                "predicted_ms": round(total_dec_ms, 2),
                "predicted_per_second": round(gen_tps, 2),
                "vision_ms": round(vision_ms, 2),
                "vision_cache_hits": vision_hits,
                "expert_misses": total_misses,
                "expert_swaps": total_swaps,
            }
            self.engine.last_timings = timings
            print(
                f"[nemochonk] done: prompt={prompt_len} (cached={first_reused}), "
                f"gen={emitted_toks}, pf={total_pf_ms:.1f}ms ({pf_tps:.1f} t/s), "
                f"dec={total_dec_ms:.1f}ms ({gen_tps:.1f} t/s), "
                f"vision={vision_ms:.1f}ms (hits={vision_hits}), reason={finish_reason}",
                flush=True,
            )
            return {
                "reasoning_content": "".join(reasoning_parts),
                "content": "".join(content_parts),
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "prompt_tokens": prompt_len,
                "cached_tokens": first_reused,
                "completion_tokens": emitted_toks,
                "timings": timings,
            }
        finally:
            self.engine.active_request = None
            self.engine.gen_lock.release()


def _parse_sampling(body: dict, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    d = defaults or {}
    return {
        "temperature": float(body["temperature"] if body.get("temperature") is not None else d.get("temperature", 0.0)),
        "top_p": float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0),
        "min_p": float(body.get("min_p", 0.0) or 0.0),
        "top_k": int(body.get("top_k", 0) or 0),
        "repeat_penalty": float(body.get("repeat_penalty", body.get("repetition_penalty", 1.0)) or 1.0),
        "repeat_last_n": int(body.get("repeat_last_n", body.get("penalty_last_n", 64)) or 64),
        "presence_penalty": float(body.get("presence_penalty", 0.0) or 0.0),
        "frequency_penalty": float(body.get("frequency_penalty", 0.0) or 0.0),
        "seed": int(body.get("seed", 0) or 0),
    }


def _parse_stops(body: dict) -> list[str]:
    s = body.get("stop") or body.get("stop_sequences")
    if isinstance(s, str):
        return [s] if s else []
    if isinstance(s, list):
        return [str(x) for x in s if x]
    return []


def _parse_json_schema(body: dict) -> dict | None:
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        return js.get("schema") if isinstance(js, dict) else None
    return None


def make_handler(svc: ServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")

        def _json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._cors()
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def _read_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = []
                while True:
                    line = self.rfile.readline()
                    if not line:
                        break
                    sz = int(line.split(b";")[0].strip(), 16)
                    if sz == 0:
                        self.rfile.readline()
                        break
                    chunks.append(self.rfile.read(sz))
                    self.rfile.readline()
                return b"".join(chunks)
            cl = int(self.headers.get("Content-Length") or "0")
            return self.rfile.read(cl) if cl > 0 else b""

        def _sse_start(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self._cors()
            self.end_headers()

        def _sse_write(self, data: str) -> None:
            self.wfile.write(data.encode("utf-8"))
            self.wfile.flush()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/health":
                self._json(200, {
                    "status": "ok",
                    "model": svc.model_name,
                    "max_context": svc.engine.max_ctx,
                    "vision": svc.vision_tok.enabled,
                    "vision_backend": svc.vision_tok.backend,
                })
            elif path in ("/v1/models", "/models"):
                self._json(200, {
                    "object": "list",
                    "data": [{
                        "id": svc.model_name,
                        "object": "model",
                        "created": int(svc.engine.started_at),
                        "owned_by": "local-z4g4",
                        "context_length": svc.engine.max_ctx,
                        "max_context": svc.engine.max_ctx,
                        "vision": svc.vision_tok.enabled,
                    }],
                })
            elif path == "/props":
                self._json(200, {
                    "default_generation_settings": {
                        "n_ctx": svc.engine.max_ctx,
                        "model": svc.model_name,
                    },
                    "total_slots": 1,
                    "model_alias": svc.model_name,
                    "modalities": {"vision": svc.vision_tok.enabled},
                })
            elif path == "/slots":
                act = svc.engine.active_request
                self._json(200, [{
                    "id": 0,
                    "n_ctx": svc.engine.max_ctx,
                    "is_processing": act is not None,
                    "prompt_tokens": act["prompt_tokens"] if act else 0,
                }])
            elif path == "/v1/status":
                self._json(200, {
                    "status": "ok",
                    "engine": "strata-nemochonk",
                    "model": svc.model_name,
                    "max_context": svc.engine.max_ctx,
                    "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
                    "vision": {
                        "enabled": svc.vision_tok.enabled,
                        "backend": svc.vision_tok.backend,
                        "max_tokens": svc.vision_tok.max_img_tokens,
                        "cache_hits": svc.vision_tok.img_cache_hits,
                        "cache_misses": svc.vision_tok.img_cache_misses,
                    },
                    "expert_cache": {
                        "vram_slots": svc.engine.vram_slots,
                        "cold_slots": svc.engine.cold_slots,
                    },
                    "prefix_cache": svc.engine.cache_stats(),
                    "guards": {
                        "fit_max_tokens": svc.fit_max_tokens,
                        "reasoning_budget_tokens": svc.cfg_reasoning_budget,
                        "reasoning_close_retry": svc.reasoning_close_retry,
                        "reasoning_loop_recovery": svc.reasoning_loop_recovery,
                        "repeat_stop_tokens": svc.repeat_stop_tokens,
                    },
                    "totals": {
                        "requests": svc.engine.total_requests,
                        "prompt_tokens": svc.engine.total_prompt_tokens,
                        "cached_tokens": svc.engine.total_cached_tokens,
                        "completion_tokens": svc.engine.total_gen_tokens,
                    },
                    "last_timings": svc.engine.last_timings,
                })
            elif path == "/metrics":
                body = (
                    f"# TYPE strata_requests_total counter\n"
                    f"strata_requests_total {svc.engine.total_requests}\n"
                    f"strata_prompt_tokens_total {svc.engine.total_prompt_tokens}\n"
                    f"strata_cached_tokens_total {svc.engine.total_cached_tokens}\n"
                    f"strata_completion_tokens_total {svc.engine.total_gen_tokens}\n"
                    f"strata_context_length {svc.engine.max_ctx}\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                self.wfile.write(body)
            else:
                self._json(404, {"error": {"message": f"Unknown endpoint {path}", "type": "not_found"}})

        def do_POST(self) -> None:
            path = urllib.parse.urlsplit(self.path).path.rstrip("/")
            path = V1_V1_ALIASES.get(path, path)
            try:
                raw = self._read_body()
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as e:
                self._json(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
                return

            try:
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                elif path == "/v1/messages":
                    self._handle_anthropic_messages(body)
                elif path == "/v1/messages/count_tokens":
                    self._handle_anthropic_count(body)
                elif path == "/v1/responses":
                    self._handle_openai_responses(body)
                else:
                    self._json(404, {"error": {"message": f"Unknown endpoint {path}", "type": "not_found"}})
            except ContextOverflowError as e:
                self._json(400, {"error": {"message": str(e), "type": "invalid_request_error", "code": "context_length_exceeded"}})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self._json(500, {"error": {"message": str(e), "type": "server_error"}})

        def _handle_openai_chat(self, body: dict) -> None:
            msgs = normalize_openai_messages(body.get("messages") or [])
            tools = body.get("tools")
            effort = normalize_effort(body.get("reasoning_effort"))
            json_schema = _parse_json_schema(body)
            thinking_disabled = body.get("reasoning_effort") == "none"
            segs = build_prompt_segments(msgs, tools, effort, json_schema, thinking_disabled)

            req_max = body.get("max_tokens") or body.get("max_completion_tokens")
            if req_max is not None:
                req_max = int(req_max)
            req_budget = body.get("reasoning_budget_tokens")
            if req_budget is not None:
                req_budget = int(req_budget)
            stream = bool(body.get("stream", False))
            sampling = _parse_sampling(body, svc.default_sampling)
            stops = _parse_stops(body)

            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            cancel_ev = threading.Event()

            if not stream:
                res = svc.execute_generation(
                    segs=segs, requested_max=req_max, sampling=sampling,
                    stop_strings=stops, req_reasoning_budget=req_budget,
                    thinking_disabled=thinking_disabled, cancel_ev=cancel_ev,
                )
                msg: dict[str, Any] = {"role": "assistant", "content": res["content"]}
                if res["reasoning_content"]:
                    msg["reasoning_content"] = res["reasoning_content"]
                if res["tool_calls"]:
                    msg["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc["arguments"]},
                        }
                        for tc in res["tool_calls"]
                    ]
                    if not msg["content"]:
                        msg["content"] = None
                self._json(200, {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": svc.model_name,
                    "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
                    },
                    "timings": res["timings"],
                })
                return

            self._sse_start()
            wlock = threading.Lock()
            tc_idx = 0

            def emit_chunk(delta: dict[str, Any], finish: str | None = None, extra: dict | None = None) -> None:
                payload: dict[str, Any] = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": svc.model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if extra:
                    payload.update(extra)
                with wlock:
                    self._sse_write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")

            sent_role = False
            last_ping = time.monotonic()

            def on_ev(kind: str, data: Any) -> None:
                nonlocal tc_idx, sent_role, last_ping
                try:
                    if kind in ("pp", "resume"):
                        now = time.monotonic()
                        if now - last_ping >= 10.0:
                            last_ping = now
                            with wlock:
                                self._sse_write(": keepalive\n\n")
                        return
                    if not sent_role:
                        emit_chunk({"role": "assistant", "content": ""})
                        sent_role = True
                    if kind == "reasoning":
                        emit_chunk({"reasoning_content": data})
                    elif kind == "content":
                        emit_chunk({"content": data})
                    elif kind == "tool_call":
                        emit_chunk({
                            "tool_calls": [{
                                "index": tc_idx,
                                "id": data["id"],
                                "type": "function",
                                "function": {"name": data["name"], "arguments": data["arguments"]},
                            }]
                        })
                        tc_idx += 1
                except (BrokenPipeError, ConnectionResetError):
                    cancel_ev.set()

            res = svc.execute_generation(
                segs=segs, requested_max=req_max, sampling=sampling,
                stop_strings=stops, req_reasoning_budget=req_budget,
                thinking_disabled=thinking_disabled, cancel_ev=cancel_ev, on_event=on_ev,
            )
            if not cancel_ev.is_set():
                emit_chunk({}, finish=res["finish_reason"], extra={
                    "usage": {
                        "prompt_tokens": res["prompt_tokens"],
                        "completion_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": res["cached_tokens"]},
                    },
                    "timings": res["timings"],
                })
                with wlock:
                    self._sse_write("data: [DONE]\n\n")

        def _handle_anthropic_count(self, body: dict) -> None:
            msgs, tools, effort, td = normalize_anthropic_request(body)
            segs = build_prompt_segments(msgs, tools, effort, None, td)
            seq_ids, _, _, _, _, _ = svc.encode_segments(segs)
            self._json(200, {"input_tokens": len(seq_ids)})

        def _handle_anthropic_messages(self, body: dict) -> None:
            msgs, tools, effort, thinking_disabled = normalize_anthropic_request(body)
            segs = build_prompt_segments(msgs, tools, effort, None, thinking_disabled)
            req_max = int(body.get("max_tokens", 4096))
            req_budget = body.get("reasoning_budget_tokens")
            if req_budget is None and isinstance(body.get("thinking"), dict):
                bt = body["thinking"].get("budget_tokens")
                if bt is not None:
                    req_budget = int(bt)
            stream = bool(body.get("stream", False))
            sampling = _parse_sampling(body, svc.default_sampling)
            stops = _parse_stops(body)
            msg_id = f"msg_{uuid.uuid4().hex[:16]}"
            cancel_ev = threading.Event()

            def map_stop(fr: str) -> str:
                if fr == "tool_calls":
                    return "tool_use"
                if fr == "length":
                    return "max_tokens"
                return "end_turn"

            if not stream:
                res = svc.execute_generation(
                    segs=segs, requested_max=req_max, sampling=sampling,
                    stop_strings=stops, req_reasoning_budget=req_budget,
                    thinking_disabled=thinking_disabled, cancel_ev=cancel_ev,
                )
                content_blks = []
                if res["reasoning_content"]:
                    content_blks.append({"type": "thinking", "thinking": res["reasoning_content"]})
                if res["content"]:
                    content_blks.append({"type": "text", "text": res["content"]})
                for tc in res["tool_calls"]:
                    try:
                        inp_obj = json.loads(tc["arguments"])
                    except Exception:
                        inp_obj = {}
                    content_blks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": inp_obj,
                    })
                self._json(200, {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": svc.model_name,
                    "content": content_blks,
                    "stop_reason": map_stop(res["finish_reason"]),
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": max(0, res["prompt_tokens"] - res["cached_tokens"]),
                        "cache_read_input_tokens": res["cached_tokens"],
                        "cache_creation_input_tokens": 0,
                        "output_tokens": res["completion_tokens"],
                    },
                })
                return

            self._sse_start()
            wlock = threading.Lock()
            blk_idx = -1
            cur_blk_type: str | None = None

            def sse(ev: str, obj: dict) -> None:
                with wlock:
                    self._sse_write(f"event: {ev}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n")

            def close_blk() -> None:
                nonlocal cur_blk_type
                if cur_blk_type is not None:
                    sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                    cur_blk_type = None

            sse("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant",
                    "model": svc.model_name, "content": [], "stop_reason": None,
                    "usage": {"input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0},
                },
            })

            def on_ev(kind: str, data: Any) -> None:
                nonlocal blk_idx, cur_blk_type
                try:
                    if kind in ("pp", "resume"):
                        return
                    if kind == "reasoning":
                        if cur_blk_type != "thinking":
                            close_blk()
                            blk_idx += 1
                            cur_blk_type = "thinking"
                            sse("content_block_start", {
                                "type": "content_block_start", "index": blk_idx,
                                "content_block": {"type": "thinking", "thinking": ""},
                            })
                        sse("content_block_delta", {
                            "type": "content_block_delta", "index": blk_idx,
                            "delta": {"type": "thinking_delta", "thinking": data},
                        })
                    elif kind == "content":
                        if cur_blk_type != "text":
                            close_blk()
                            blk_idx += 1
                            cur_blk_type = "text"
                            sse("content_block_start", {
                                "type": "content_block_start", "index": blk_idx,
                                "content_block": {"type": "text", "text": ""},
                            })
                        sse("content_block_delta", {
                            "type": "content_block_delta", "index": blk_idx,
                            "delta": {"type": "text_delta", "text": data},
                        })
                    elif kind == "tool_call":
                        close_blk()
                        blk_idx += 1
                        sse("content_block_start", {
                            "type": "content_block_start", "index": blk_idx,
                            "content_block": {"type": "tool_use", "id": data["id"], "name": data["name"], "input": {}},
                        })
                        sse("content_block_delta", {
                            "type": "content_block_delta", "index": blk_idx,
                            "delta": {"type": "input_json_delta", "partial_json": data["arguments"]},
                        })
                        sse("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                except (BrokenPipeError, ConnectionResetError):
                    cancel_ev.set()

            res = svc.execute_generation(
                segs=segs, requested_max=req_max, sampling=sampling,
                stop_strings=stops, req_reasoning_budget=req_budget,
                thinking_disabled=thinking_disabled, cancel_ev=cancel_ev, on_event=on_ev,
            )
            if not cancel_ev.is_set():
                close_blk()
                sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": map_stop(res["finish_reason"]), "stop_sequence": None},
                    "usage": {
                        "input_tokens": max(0, res["prompt_tokens"] - res["cached_tokens"]),
                        "cache_read_input_tokens": res["cached_tokens"],
                        "cache_creation_input_tokens": 0,
                        "output_tokens": res["completion_tokens"],
                    },
                })
                sse("message_stop", {"type": "message_stop"})

        def _handle_openai_responses(self, body: dict) -> None:
            msgs, tools, effort, json_schema = normalize_responses_request(body)
            segs = build_prompt_segments(msgs, tools, effort, json_schema, False)
            req_max = body.get("max_output_tokens") or body.get("max_tokens")
            if req_max is not None:
                req_max = int(req_max)
            stream = bool(body.get("stream", False))
            sampling = _parse_sampling(body, svc.default_sampling)
            resp_id = f"resp_{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            cancel_ev = threading.Event()

            if not stream:
                res = svc.execute_generation(
                    segs=segs, requested_max=req_max, sampling=sampling,
                    stop_strings=[], req_reasoning_budget=body.get("reasoning_budget_tokens"),
                    thinking_disabled=False, cancel_ev=cancel_ev,
                )
                output = []
                if res["reasoning_content"]:
                    output.append({
                        "type": "reasoning",
                        "id": f"rs_{uuid.uuid4().hex[:8]}",
                        "summary": [{"type": "summary_text", "text": res["reasoning_content"]}],
                    })
                if res["content"]:
                    output.append({
                        "type": "message",
                        "id": f"msg_{uuid.uuid4().hex[:8]}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": res["content"], "annotations": []}],
                    })
                for tc in res["tool_calls"]:
                    output.append({
                        "type": "function_call",
                        "id": f"fc_{uuid.uuid4().hex[:8]}",
                        "call_id": tc["id"],
                        "name": tc["name"],
                        "arguments": tc["arguments"],
                        "status": "completed",
                    })
                self._json(200, {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created,
                    "status": "completed",
                    "model": svc.model_name,
                    "output": output,
                    "output_text": res["content"],
                    "usage": {
                        "input_tokens": res["prompt_tokens"],
                        "output_tokens": res["completion_tokens"],
                        "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                        "input_tokens_details": {"cached_tokens": res["cached_tokens"]},
                    },
                })
                return

            self._sse_start()
            wlock = threading.Lock()

            def sse(ev: str, obj: dict) -> None:
                with wlock:
                    self._sse_write(f"event: {ev}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n")

            sse("response.created", {"type": "response.created", "response": {"id": resp_id, "status": "in_progress", "model": svc.model_name}})

            def on_ev(kind: str, data: Any) -> None:
                try:
                    if kind == "reasoning":
                        sse("response.reasoning_summary_text.delta", {"type": "response.reasoning_summary_text.delta", "delta": data})
                    elif kind == "content":
                        sse("response.output_text.delta", {"type": "response.output_text.delta", "delta": data})
                    elif kind == "tool_call":
                        sse("response.function_call_arguments.delta", {"type": "response.function_call_arguments.delta", "call_id": data["id"], "name": data["name"], "delta": data["arguments"]})
                except (BrokenPipeError, ConnectionResetError):
                    cancel_ev.set()

            res = svc.execute_generation(
                segs=segs, requested_max=req_max, sampling=sampling,
                stop_strings=[], req_reasoning_budget=body.get("reasoning_budget_tokens"),
                thinking_disabled=False, cancel_ev=cancel_ev, on_event=on_ev,
            )
            if not cancel_ev.is_set():
                sse("response.completed", {
                    "type": "response.completed",
                    "response": {
                        "id": resp_id,
                        "status": "completed",
                        "model": svc.model_name,
                        "output_text": res["content"],
                        "usage": {
                            "input_tokens": res["prompt_tokens"],
                            "output_tokens": res["completion_tokens"],
                            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                            "input_tokens_details": {"cached_tokens": res["cached_tokens"]},
                        },
                    },
                })

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.host:
        cfg["host"] = args.host
    if args.port:
        cfg["port"] = args.port

    svc = ServerState(cfg)
    svc.start()
    httpd = ThreadingHTTPServer((svc.host, svc.port), make_handler(svc))
    httpd.daemon_threads = True

    def handle_sig(signum, frame):
        print(f"[nemochonk] received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, handle_sig)
    signal.signal(signal.SIGINT, handle_sig)

    print(
        f"ready: http://{svc.host}:{svc.port}/v1  "
        f"(OpenAI: /v1/chat/completions, /v1/responses; Anthropic: /v1/messages; "
        f"ctx={svc.engine.max_ctx}, vision={svc.vision_tok.backend})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        svc.close()


if __name__ == "__main__":
    main()
