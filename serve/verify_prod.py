#!/usr/bin/env python3
"""Comprehensive end-to-end production verification suite for strata-nemochonk."""
from __future__ import annotations

import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:8080"


def http_get(path: str) -> tuple[int, str]:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=30) as r:
        return r.status, r.read().decode("utf-8")


def http_post(path: str, payload: dict, timeout: int = 180) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def http_post_sse(path: str, payload: dict, timeout: int = 180) -> list[tuple[str, str]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: list[tuple[str, str]] = []
    cur_ev = ""
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8").rstrip("\r\n")
            if line.startswith("event: "):
                cur_ev = line[7:]
            elif line.startswith("data: "):
                events.append((cur_ev, line[6:]))
                cur_ev = ""
    return events


def make_test_png_b64() -> str:
    img = Image.new("RGB", (512, 512), (245, 247, 250))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 492, 492], outline=(30, 64, 175), width=6)
    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = font_lg
    d.text((60, 120), "Z4G4 PROD 2026", fill=(15, 23, 42), font=font_lg)
    d.text((60, 240), "CODE: DELTA-902", fill=(185, 28, 28), font=font_md)
    d.text((60, 340), "19 + 23 = ?", fill=(21, 128, 61), font=font_lg)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> int:
    fails = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal fails
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"[{status}] {name}" + (f" | {detail}" if detail else ""), flush=True)

    # 0. Health & metadata endpoints
    print("=== 0. Metadata Endpoints ===", flush=True)
    for ep in ("/health", "/v1/models", "/props", "/slots", "/v1/status", "/metrics"):
        code, body = http_get(ep)
        check(f"GET {ep}", code == 200, f"http={code} len={len(body)}")
        if ep == "/health":
            h = json.loads(body)
            check("health ctx=1048576 & vision=gpu", h.get("max_context") == 1048576 and h.get("vision") is True and h.get("vision_backend") == "gpu", str(h))

    # 1. OpenAI non-stream & stream (greedy + sampled)
    print("\n=== 1. OpenAI /v1/chat/completions ===", flush=True)
    code, r1 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": [{"role": "user", "content": "What is 17 * 19? Give a short final answer."}],
        "reasoning_effort": "low",
        "max_tokens": 256,
        "temperature": 0.0,
    })
    m1 = r1["choices"][0]["message"]
    t1 = r1.get("timings", {})
    check("OpenAI non-stream greedy", code == 200 and "323" in (m1.get("content") or ""),
          f"pf={t1.get('prompt_per_second')}t/s gen={t1.get('predicted_per_second')}t/s rc_len={len(m1.get('reasoning_content',''))} ans={m1.get('content','')[:60]!r}")

    evs = http_post_sse("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": [{"role": "user", "content": "Write a 2-sentence haiku-style note about dual GPUs."}],
        "reasoning_effort": "low",
        "max_tokens": 256,
        "temperature": 0.6,
        "top_p": 0.9,
        "seed": 42,
        "stream": True,
    })
    s_rc, s_ct, s_timings = [], [], {}
    for _, d in evs:
        if d == "[DONE]":
            continue
        obj = json.loads(d)
        delta = obj["choices"][0].get("delta", {})
        if delta.get("reasoning_content"):
            s_rc.append(delta["reasoning_content"])
        if delta.get("content"):
            s_ct.append(delta["content"])
        if obj.get("timings"):
            s_timings = obj["timings"]
    check("OpenAI SSE stream sampled (temp=0.6)", len("".join(s_ct)) > 10 and evs[-1][1] == "[DONE]",
          f"gen={s_timings.get('predicted_per_second')}t/s rc_len={len(''.join(s_rc))} ans={''.join(s_ct)[:60]!r}")

    # 2. Anthropic /v1/messages & count_tokens
    print("\n=== 2. Anthropic /v1/messages ===", flush=True)
    code, cnt = http_post("/v1/messages/count_tokens", {
        "model": "mistral-5-nano-mxfp4",
        "messages": [{"role": "user", "content": "Hello Anthropic API!"}],
    })
    check("Anthropic count_tokens", code == 200 and cnt.get("input_tokens", 0) > 0, str(cnt))

    a_evs = http_post_sse("/v1/messages", {
        "model": "mistral-5-nano-mxfp4",
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
        "max_tokens": 256,
        "stream": True,
        "reasoning_effort": "low",
    })
    ev_names = [e for e, _ in a_evs]
    a_text = "".join(json.loads(d).get("delta", {}).get("text", "") for e, d in a_evs if e == "content_block_delta")
    check("Anthropic /v1/messages SSE",
          "message_start" in ev_names and "message_delta" in ev_names and "message_stop" in ev_names and "Paris" in a_text,
          f"events={len(a_evs)} text={a_text[:60]!r}")

    # 3. OpenAI /v1/responses
    print("\n=== 3. OpenAI /v1/responses ===", flush=True)
    code, rr = http_post("/v1/responses", {
        "model": "mistral-5-nano-mxfp4",
        "instructions": "Answer directly.",
        "input": "Name the largest planet in our solar system.",
        "reasoning": {"effort": "low"},
        "max_output_tokens": 256,
    })
    check("OpenAI /v1/responses non-stream", code == 200 and "Jupiter" in rr.get("output_text", ""),
          f"status={rr.get('status')} text={rr.get('output_text','')[:60]!r}")

    # 4. Prefix Cache (Live + Multi-Conv Parked LRU)
    print("\n=== 4. Prefix Cache (Live + Parked LRU) ===", flush=True)
    big_ctx = ("The quick brown fox monitors GPU telemetry on server Z4G4 node 13. " * 260) + " Remember the secret codeword: SAPPHIRE-404."
    conv_a = [{"role": "user", "content": big_ctx + "\nReply with OK."}]
    code, pa1 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": conv_a,
        "reasoning_effort": "low",
        "max_tokens": 160,
        "temperature": 0.0,
    })
    c1 = pa1["usage"]["prompt_tokens_details"]["cached_tokens"]
    p1 = pa1["usage"]["prompt_tokens"]
    pf1 = pa1["timings"]["prompt_ms"]
    check("Prefix Cache Conv A Turn 1 (miss)", code == 200 and c1 == 0 and p1 >= 4000,
          f"prompt={p1} cached={c1} pf={pf1:.1f}ms ({pa1['timings']['prompt_per_second']}t/s)")

    conv_a_t2 = conv_a + [
        {"role": "assistant", "content": pa1["choices"][0]["message"].get("content") or "OK"},
        {"role": "user", "content": "What was the secret codeword mentioned above?"},
    ]
    code, pa2 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": conv_a_t2,
        "reasoning_effort": "low",
        "max_tokens": 128,
        "temperature": 0.0,
    })
    c2 = pa2["usage"]["prompt_tokens_details"]["cached_tokens"]
    pf2 = pa2["timings"]["prompt_ms"]
    ans2 = pa2["choices"][0]["message"].get("content") or ""
    check("Prefix Cache Conv A Turn 2 (LIVE HIT)", code == 200 and c2 >= p1 - 5 and "SAPPHIRE-404" in ans2,
          f"prompt={pa2['usage']['prompt_tokens']} cached={c2} pf={pf2:.1f}ms (speedup={pf1/max(pf2,0.1):.1f}x) ans={ans2[:60]!r}")

    # Conv B to force parking Conv A in host RAM
    conv_b = [{"role": "user", "content": ("Server rack ventilation check alpha beta gamma. " * 150) + "\nReply with DONE."}]
    code, pb1 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": conv_b,
        "reasoning_effort": "low",
        "max_tokens": 160,
        "temperature": 0.0,
    })
    check("Prefix Cache Conv B (parks Conv A)", code == 200,
          f"prompt={pb1['usage']['prompt_tokens']} pf={pb1['timings']['prompt_ms']:.1f}ms")

    # Conv A Turn 3 -> should restore parked slot!
    conv_a_t3 = conv_a_t2 + [
        {"role": "assistant", "content": ans2},
        {"role": "user", "content": "Repeat only the secret codeword once more."},
    ]
    code, pa3 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": conv_a_t3,
        "reasoning_effort": "low",
        "max_tokens": 128,
        "temperature": 0.0,
    })
    c3 = pa3["usage"]["prompt_tokens_details"]["cached_tokens"]
    pf3 = pa3["timings"]["prompt_ms"]
    ans3 = pa3["choices"][0]["message"].get("content") or ""
    check("Prefix Cache Conv A Turn 3 (PARKED RESTORE HIT)", code == 200 and c3 >= p1 - 5 and "SAPPHIRE-404" in ans3,
          f"prompt={pa3['usage']['prompt_tokens']} cached={c3} pf={pf3:.1f}ms ans={ans3[:60]!r}")

    # Test 4b: Shared-Prefix Multi-Agent Ping-Pong (reproduces dsh main + subagent!)
    print("\n=== 4b. Shared-Prefix Multi-Agent Ping-Pong ===", flush=True)
    shared_sys = "SHARED_SYS: " + ("Always follow repository coding conventions and write clean modular code. " * 380)
    uniq_a = "AGENT_A_TASK: " + ("Build the physics engine collision module for asteroid game. " * 400) + " Secret code A: TITAN-771."
    uniq_b = "AGENT_B_TASK: " + ("Build the audio synthesizer and particle renderer module. " * 400) + " Secret code B: ORION-882."
    ma = [{"role": "system", "content": shared_sys}, {"role": "user", "content": uniq_a + " Reply OK."}]
    mb = [{"role": "system", "content": shared_sys}, {"role": "user", "content": uniq_b + " Reply OK."}]
    code, ra1 = http_post("/v1/chat/completions", {"model": "mistral-5-nano-mxfp4", "messages": ma, "reasoning_effort": "low", "max_tokens": 32, "temperature": 0.0})
    pa_tok = ra1["usage"]["prompt_tokens"]
    check("Ping-Pong A1 (miss)", code == 200 and pa_tok >= 8000, f"prompt={pa_tok} cached={ra1['usage']['prompt_tokens_details']['cached_tokens']} pf={ra1['timings']['prompt_ms']:.1f}ms")

    code, rb1 = http_post("/v1/chat/completions", {"model": "mistral-5-nano-mxfp4", "messages": mb, "reasoning_effort": "low", "max_tokens": 32, "temperature": 0.0})
    pb_tok = rb1["usage"]["prompt_tokens"]
    cb1 = rb1["usage"]["prompt_tokens_details"]["cached_tokens"]
    check("Ping-Pong B1 (shared-prefix HIT + parks A)", code == 200 and cb1 >= 4096, f"prompt={pb_tok} cached={cb1} pf={rb1['timings']['prompt_ms']:.1f}ms")

    ma2 = ma + [{"role": "assistant", "content": ra1["choices"][0]["message"].get("content") or "OK"}, {"role": "user", "content": "What is Secret code A?"}]
    code, ra2 = http_post("/v1/chat/completions", {"model": "mistral-5-nano-mxfp4", "messages": ma2, "reasoning_effort": "low", "max_tokens": 160, "temperature": 0.0})
    ca2 = ra2["usage"]["prompt_tokens_details"]["cached_tokens"]
    pfa2 = ra2["timings"]["prompt_ms"]
    ansa2 = ra2["choices"][0]["message"].get("content") or ""
    check("Ping-Pong A2 (PARKED RESTORE HIT >96%)", code == 200 and ca2 >= pa_tok - 16 and "TITAN-771" in ansa2,
          f"prompt={ra2['usage']['prompt_tokens']} cached={ca2} pf={pfa2:.1f}ms ans={ansa2[:60]!r}")

    mb2 = mb + [{"role": "assistant", "content": rb1["choices"][0]["message"].get("content") or "OK"}, {"role": "user", "content": "What is Secret code B?"}]
    code, rb2 = http_post("/v1/chat/completions", {"model": "mistral-5-nano-mxfp4", "messages": mb2, "reasoning_effort": "low", "max_tokens": 160, "temperature": 0.0})
    cb2 = rb2["usage"]["prompt_tokens_details"]["cached_tokens"]
    pfb2 = rb2["timings"]["prompt_ms"]
    ansb2 = rb2["choices"][0]["message"].get("content") or ""
    check("Ping-Pong B2 (PARKED RESTORE HIT >96%)", code == 200 and cb2 >= pb_tok - 16 and "ORION-882" in ansb2,
          f"prompt={rb2['usage']['prompt_tokens']} cached={cb2} pf={pfb2:.1f}ms ans={ansb2[:60]!r}")

    # 5. reasoning_budget_tokens forced-close
    print("\n=== 5. reasoning_budget_tokens ===", flush=True)
    code, rb = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": [{"role": "user", "content": "Carefully derive and explain every step of solving the diophantine equation 7x + 11y = 100 for positive integers, and list all solutions."}],
        "reasoning_effort": "max",
        "reasoning_budget_tokens": 128,
        "max_tokens": 512,
        "temperature": 0.0,
    })
    mb = rb["choices"][0]["message"]
    check("reasoning_budget_tokens forced [/THINK] close",
          code == 200 and len(mb.get("reasoning_content") or "") > 50 and len(mb.get("content") or "") > 20,
          f"rc_chars={len(mb.get('reasoning_content',''))} ans_chars={len(mb.get('content',''))} ans={mb.get('content','')[:80]!r}")

    # 6. fit_max_tokens
    print("\n=== 6. fit_max_tokens ===", flush=True)
    code, rf = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": [{"role": "user", "content": "Say hi in one word."}],
        "max_tokens": 1200000,
        "reasoning_effort": "low",
        "temperature": 0.0,
    })
    check("fit_max_tokens (max_tokens=1200000 -> 200 OK)", code == 200, f"http={code}")

    # 7. Tool Calling Round-Trip
    print("\n=== 7. Tool Calling Round-Trip ===", flush=True)
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    t_msgs = [{"role": "user", "content": "What is the weather in Tokyo right now? Use the tool."}]
    code, tc1 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": t_msgs,
        "tools": tools,
        "reasoning_effort": "low",
        "max_tokens": 256,
        "temperature": 0.0,
    })
    tcs = tc1["choices"][0]["message"].get("tool_calls") or []
    fr = tc1["choices"][0]["finish_reason"]
    check("Tool call emitted (Turn 1)",
          code == 200 and fr == "tool_calls" and len(tcs) >= 1 and tcs[0]["function"]["name"] == "get_weather",
          f"finish={fr} tool_calls={tcs} content={tc1['choices'][0]['message'].get('content')!r}")
    if tcs:
        t_msgs2 = t_msgs + [
            tc1["choices"][0]["message"],
            {"role": "tool", "tool_call_id": tcs[0]["id"], "content": "{\"city\":\"Tokyo\",\"temp_c\":22,\"condition\":\"Sunny\"}"},
        ]
        code, tc2 = http_post("/v1/chat/completions", {
            "model": "mistral-5-nano-mxfp4",
            "messages": t_msgs2,
            "tools": tools,
            "reasoning_effort": "low",
            "max_tokens": 256,
            "temperature": 0.0,
        })
        ans_tc = tc2["choices"][0]["message"].get("content") or ""
        check("Tool result follow-up (Turn 2)", code == 200 and ("22" in ans_tc and ("Sunny" in ans_tc or "sunny" in ans_tc or "晴" in ans_tc)),
              f"ans={ans_tc[:100]!r}")

    # 7b. Anthropic Tool Calling Round-Trip
    anth_tools = [{
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }]
    at_msgs = [{"role": "user", "content": "Check the weather in Osaka using the tool."}]
    code, at1 = http_post("/v1/messages", {
        "model": "mistral-5-nano-mxfp4",
        "messages": at_msgs,
        "tools": anth_tools,
        "max_tokens": 256,
        "reasoning_effort": "low",
        "temperature": 0.0,
    })
    tu_blks = [b for b in at1.get("content", []) if b.get("type") == "tool_use"]
    check("Anthropic tool_use emitted (Turn 1)",
          code == 200 and at1.get("stop_reason") == "tool_use" and len(tu_blks) >= 1 and tu_blks[0]["name"] == "get_weather",
          f"stop_reason={at1.get('stop_reason')} tool_use={tu_blks}")
    if tu_blks:
        at_msgs2 = at_msgs + [
            {"role": "assistant", "content": at1["content"]},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": tu_blks[0]["id"],
                "content": "Osaka: 19C, Cloudy",
            }]},
        ]
        code, at2 = http_post("/v1/messages", {
            "model": "mistral-5-nano-mxfp4",
            "messages": at_msgs2,
            "tools": anth_tools,
            "max_tokens": 256,
            "reasoning_effort": "low",
            "temperature": 0.0,
        })
        at2_txt = "".join(b.get("text", "") for b in at2.get("content", []) if b.get("type") == "text")
        check("Anthropic tool_result follow-up (Turn 2)", code == 200 and "19" in at2_txt and ("Cloudy" in at2_txt or "cloudy" in at2_txt),
              f"text={at2_txt[:100]!r}")

    # 8. Multimodal K620 Vision + Image RAM Cache + Prefix Cache
    print("\n=== 8. Multimodal K620 Vision ===", flush=True)
    img_b64 = make_test_png_b64()
    v_msgs = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": img_b64}},
            {"type": "text", "text": "Read the exact title, CODE, and compute the math expression shown in the image."},
        ],
    }]
    code, v1 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": v_msgs,
        "reasoning_effort": "low",
        "max_tokens": 256,
        "temperature": 0.0,
    })
    vt1 = v1.get("timings", {})
    va1 = v1["choices"][0]["message"].get("content") or ""
    check("Vision K620 Turn 1 (encode + infer)",
          code == 200 and "DELTA-902" in va1 and "42" in va1,
          f"vision={vt1.get('vision_ms')}ms hits={vt1.get('vision_cache_hits')} pf={vt1.get('prompt_ms')}ms ans={va1[:100]!r}")

    v_msgs2 = v_msgs + [
        {"role": "assistant", "content": va1},
        {"role": "user", "content": "What was the year in the top title?"},
    ]
    code, v2 = http_post("/v1/chat/completions", {
        "model": "mistral-5-nano-mxfp4",
        "messages": v_msgs2,
        "reasoning_effort": "low",
        "max_tokens": 128,
        "temperature": 0.0,
    })
    vt2 = v2.get("timings", {})
    va2 = v2["choices"][0]["message"].get("content") or ""
    check("Vision K620 Turn 2 (RAM img cache + Prefix Cache HIT)",
          code == 200 and vt2.get("vision_cache_hits", 0) >= 1 and vt2.get("cache_n", 0) >= 350 and "2026" in va2,
          f"vision={vt2.get('vision_ms')}ms hits={vt2.get('vision_cache_hits')} cached={vt2.get('cache_n')} pf={vt2.get('prompt_ms')}ms ans={va2[:80]!r}")

    # Final status snapshot
    _, st = http_get("/v1/status")
    print("\n=== Final /v1/status ===", flush=True)
    print(st, flush=True)
    print(f"\nSUMMARY: {fails} FAIL(s)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
