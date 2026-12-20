"""Subprocess wrappers for resident Vision+Tokenizer daemon and Strata-NemoChonk engine daemon."""
from __future__ import annotations

import base64
from collections import OrderedDict
import json
import os
import struct
import subprocess
import threading
import time
from typing import Any, Iterator

from mistral_format import load_piece_table


def make_cache_key_tok(tid: int) -> int:
    return int(tid) & 0xFFFFFFFF


def make_cache_key_img(img_hash64: int, local_idx: int) -> int:
    return (1 << 63) | ((int(img_hash64) & 0x7FFFFFFF) << 20) | (int(local_idx) & 0xFFFFF)


class VisionTokDaemon:
    """Persistent vision_k620 --daemon process (tokenizer + K620/CPU mmproj encoder + RAM image LRU)."""

    def __init__(self, model_path: str, vision_cfg: dict | None):
        self.model_path = model_path
        self.vision_cfg = vision_cfg or {}
        self.enabled = bool(self.vision_cfg.get("enabled", True)) and bool(self.vision_cfg.get("mmproj"))
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.n_vocab = 0
        self.n_embd = 3072
        self.backend = "none"
        self.max_img_tokens = int(self.vision_cfg.get("max_tokens", 1024))
        self.raw_pieces: list[bytes] = []
        self.clean_pieces: list[bytes] = []
        self._img_cache: OrderedDict[str, tuple[list[int], bytes, int]] = OrderedDict()
        self._img_cache_max = 16
        self.img_cache_hits = 0
        self.img_cache_misses = 0

    def start(self) -> None:
        exe = self.vision_cfg.get("exe", "/data/strata-nemochonk/build/vision_k620")
        args = [exe, "--daemon", "--model", self.model_path]
        env = os.environ.copy()
        ld = env.get("LD_LIBRARY_PATH", "")
        add_ld = "/data/strata-nemochonk/build-vision-sm50/bin:/usr/local/cuda-12.8/lib64"
        env["LD_LIBRARY_PATH"] = f"{add_ld}:{ld}" if ld else add_ld

        if self.enabled:
            args += [
                "--mmproj", self.vision_cfg["mmproj"],
                "--max-img-tokens", str(self.max_img_tokens),
                "--threads", str(int(self.vision_cfg.get("threads", 8))),
            ]
            if not self.vision_cfg.get("gpu", True):
                args.append("--cpu")
                env["CUDA_VISIBLE_DEVICES"] = ""
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(self.vision_cfg.get("cuda_device", 2))
        else:
            args.append("--vocab-only")
            env["CUDA_VISIBLE_DEVICES"] = ""

        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("READY "):
            raise RuntimeError(f"vision_k620 --daemon failed to start: {ready!r}")
        kv = dict(tok.split("=", 1) for tok in ready.split()[1:] if "=" in tok)
        self.n_vocab = int(kv.get("vocab", 131072))
        self.n_embd = int(kv.get("n_embd", 3072))
        self.backend = kv.get("backend", "none")

        # Load Tekken piece table once into RAM
        tmp_pieces = f"/dev/shm/snc_pieces_{os.getpid()}.bin"
        try:
            resp = self._cmd(f"DUMP_PIECES {tmp_pieces}")
            if not resp.startswith("OK "):
                raise RuntimeError(f"DUMP_PIECES failed: {resp}")
            self.raw_pieces, self.clean_pieces = load_piece_table(tmp_pieces)
        finally:
            if os.path.exists(tmp_pieces):
                os.unlink(tmp_pieces)

        print(f"[vision-tok] READY vocab={self.n_vocab} vision={self.enabled} backend={self.backend} max_img_tokens={self.max_img_tokens}", flush=True)

    def _cmd(self, line: str) -> str:
        assert self.proc and self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            raise RuntimeError("vision_k620 daemon exited unexpectedly")
        return resp.strip()

    def encode_text(self, text: str) -> list[int]:
        if not text:
            return []
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        with self.lock:
            resp = self._cmd(f"ENC_TEXT {b64}")
        if not resp.startswith("TOKS"):
            raise RuntimeError(f"ENC_TEXT failed: {resp}")
        tail = resp[4:].strip()
        if not tail:
            return []
        return [int(x) for x in tail.split(",") if x]

    def decode_text(self, ids: list[int]) -> str:
        if not ids:
            return ""
        csv = ",".join(str(int(x)) for x in ids)
        with self.lock:
            resp = self._cmd(f"DEC_TEXT {csv}")
        if not resp.startswith("TEXT"):
            raise RuntimeError(f"DEC_TEXT failed: {resp}")
        b64 = resp[4:].strip()
        return base64.b64decode(b64).decode("utf-8", errors="replace") if b64 else ""

    def encode_image_bytes(self, raw_bytes: bytes, sha256_hex: str) -> tuple[list[int], bytes, int, bool, float]:
        """Returns (sub_seq_ids, img_embds_f32_bytes, img_hash64, cache_hit, ms)."""
        if not self.enabled:
            raise RuntimeError("Vision encoder is disabled in configuration")
        with self.lock:
            cached = self._img_cache.get(sha256_hex)
            if cached is not None:
                self._img_cache.move_to_end(sha256_hex)
                self.img_cache_hits += 1
                sub_ids, emb_bytes, h64 = cached
                return list(sub_ids), emb_bytes, h64, True, 0.0

            self.img_cache_misses += 1
            pid = os.getpid()
            img_path = f"/dev/shm/snc_img_{pid}_{time.monotonic_ns()}.png"
            out_path = f"/dev/shm/snc_emb_{pid}_{time.monotonic_ns()}.bin"
            try:
                with open(img_path, "wb") as f:
                    f.write(raw_bytes)
                resp = self._cmd(f"ENC_IMG {img_path} {out_path}")
                if not resp.startswith("OK "):
                    raise RuntimeError(f"ENC_IMG failed: {resp}")
                parts = resp.split()
                enc_ms = float(parts[3]) if len(parts) >= 4 else 0.0
                with open(out_path, "rb") as f:
                    hdr = f.read(16)
                    magic, n_sub, n_img, n_embd = struct.unpack("<iiii", hdr)
                    if magic != 0x494D4745:
                        raise RuntimeError(f"Bad IMGE magic: {hex(magic)}")
                    sub_ids = list(struct.unpack(f"<{n_sub}i", f.read(n_sub * 4)))
                    emb_bytes = f.read(n_img * n_embd * 4)
            finally:
                for p in (img_path, out_path):
                    if os.path.exists(p):
                        os.unlink(p)

            h64 = int(sha256_hex[:16], 16)
            self._img_cache[sha256_hex] = (sub_ids, emb_bytes, h64)
            while len(self._img_cache) > self._img_cache_max:
                self._img_cache.popitem(last=False)
            return list(sub_ids), emb_bytes, h64, False, enc_ms

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                with self.lock:
                    if self.proc.stdin:
                        self.proc.stdin.write("QUIT\n")
                        self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


class EngineDaemon:
    """Persistent strata-nemochonk --serve process (dual RTX 2080 Ti TP=2)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.exe = cfg.get("exe", "/data/strata-nemochonk/build/strata-nemochonk")
        self.model = cfg["model"]
        self.max_ctx = int(cfg.get("max_context", 262144))
        self.vram_reserve_mib = int(cfg.get("vram_reserve_mib", 220))
        self.cache_slots = int(cfg.get("conversation_cache_slots", 8))
        self.cache_ram_mb = int(cfg.get("conversation_cache_ram_mb", 4096))
        self.mtp = bool(cfg.get("mtp", False))
        self.proc: subprocess.Popen[str] | None = None
        self.gen_lock = threading.Lock()
        self.stdin_lock = threading.Lock()
        self.n_vocab = 131072
        self.vram_slots = 0
        self.cold_slots = 0

        # Telemetry
        self.started_at = time.time()
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_cached_tokens = 0
        self.total_gen_tokens = 0
        self.last_timings: dict[str, Any] | None = None
        self.active_request: dict[str, Any] | None = None

    def start(self) -> None:
        args = [
            self.exe,
            "--model", self.model,
            "--serve",
            "--max-ctx", str(self.max_ctx),
            "--vram-reserve-mib", str(self.vram_reserve_mib),
            "--cache-slots", str(self.cache_slots),
            "--cache-ram-mb", str(self.cache_ram_mb),
        ]
        if self.mtp:
            args += ["--mtp", "1"]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in self.cfg.get("gpu", [0, 1]))
        ld = env.get("LD_LIBRARY_PATH", "")
        add_ld = "/usr/local/cuda-12.8/lib64"
        env["LD_LIBRARY_PATH"] = f"{add_ld}:{ld}" if ld else add_ld

        self.proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("strata-nemochonk exited before READY")
            line = line.strip()
            if line.startswith("READY "):
                kv = dict(tok.split("=", 1) for tok in line.split()[1:] if "=" in tok)
                self.max_ctx = int(kv.get("ctx", self.max_ctx))
                self.n_vocab = int(kv.get("vocab", 131072))
                self.vram_slots = int(kv.get("vram_slots", 0))
                self.cold_slots = int(kv.get("cold_slots", 0))
                print(f"[engine] {line}", flush=True)
                return

    def send_stop(self) -> None:
        if not self.proc or not self.proc.stdin:
            return
        try:
            with self.stdin_lock:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
        except Exception:
            pass

    def cache_stats(self) -> dict[str, Any]:
        if not self.gen_lock.acquire(blocking=False):
            return {"busy": True}
        try:
            assert self.proc and self.proc.stdin and self.proc.stdout
            with self.stdin_lock:
                self.proc.stdin.write("STATS\n")
                self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            if line.startswith("STATS "):
                return json.loads(line[6:])
            return {}
        except Exception:
            return {}
        finally:
            self.gen_lock.release()

    def run_gen(
        self,
        seq_ids: list[int],
        cache_keys: list[int],
        img_embds_bytes: bytes,
        n_img: int,
        max_new: int,
        eos_ids: list[int],
        sampling: dict[str, Any],
    ) -> Iterator[tuple[str, Any]]:
        """Must be called with self.gen_lock held."""
        assert self.proc and self.proc.stdin and self.proc.stdout
        req_path = f"/dev/shm/snc_req_{os.getpid()}_{threading.get_ident()}_{time.monotonic_ns()}.bin"
        hdr = struct.pack(
            "<IIIIIffffffiiQ",
            0x534E4352,
            int(max_new),
            len(seq_ids),
            int(n_img),
            len(eos_ids),
            float(sampling.get("temperature", 0.0)),
            float(sampling.get("top_p", 1.0)),
            float(sampling.get("min_p", 0.0)),
            float(sampling.get("repeat_penalty", 1.0)),
            float(sampling.get("presence_penalty", 0.0)),
            float(sampling.get("frequency_penalty", 0.0)),
            int(sampling.get("top_k", 0)),
            int(sampling.get("repeat_last_n", 64)),
            int(sampling.get("seed", 0)) & 0xFFFFFFFFFFFFFFFF,
        )
        try:
            with open(req_path, "wb") as f:
                f.write(hdr)
                if eos_ids:
                    f.write(struct.pack(f"<{len(eos_ids)}i", *[int(x) for x in eos_ids]))
                f.write(struct.pack(f"<{len(seq_ids)}i", *[int(x) for x in seq_ids]))
                f.write(struct.pack(f"<{len(cache_keys)}Q", *[int(x) & 0xFFFFFFFFFFFFFFFF for x in cache_keys]))
                if img_embds_bytes:
                    f.write(img_embds_bytes)

            with self.stdin_lock:
                self.proc.stdin.write(f"GEN {req_path}\n")
                self.proc.stdin.flush()

            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("strata-nemochonk exited during generation")
                line = line.strip()
                if not line:
                    continue
                if line.startswith("T "):
                    yield ("tok", int(line[2:]))
                elif line.startswith("RESUME "):
                    p = line.split()
                    yield ("resume", {"matched": int(p[1]), "total": int(p[2]), "slot_id": int(p[3])})
                elif line.startswith("PP "):
                    p = line.split()
                    yield ("pp", {"done": int(p[1]), "total": int(p[2]), "ms": float(p[3])})
                elif line.startswith("DONE "):
                    p = line.split()
                    yield (
                        "done",
                        {
                            "n_gen": int(p[1]),
                            "pf_ms": float(p[2]),
                            "dec_ms": float(p[3]),
                            "reason": p[4],
                            "matched": int(p[5]),
                            "misses": int(p[6]),
                            "swaps": int(p[7]),
                        },
                    )
                    return
                elif line.startswith("ERR "):
                    raise RuntimeError(f"Engine error: {line[4:]}")
        finally:
            if os.path.exists(req_path):
                try:
                    os.unlink(req_path)
                except OSError:
                    pass

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                with self.stdin_lock:
                    if self.proc.stdin:
                        self.proc.stdin.write("QUIT\n")
                        self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
