#!/usr/bin/env bash
set -euo pipefail

export LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
BIN="/data/strata-nemochonk/build/strata-nemochonk"
REF="/data/strata-nemochonk/ref/golden.json"
MODEL="/data/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-MXFP4-DenseQ4KM.gguf"

MTP=1
VERIFY=0
TOKENS=128
MAX_CTX=262144
PPS=()
CTXS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mtp)
            MTP="$2"; shift 2 ;;
        --verify)
            VERIFY=1; shift ;;
        --tokens)
            TOKENS="$2"; shift 2 ;;
        --max-ctx)
            MAX_CTX="$2"; shift 2 ;;
        --pp)
            PPS+=("$2"); shift 2 ;;
        --ctx)
            CTXS+=("$2"); shift 2 ;;
        --model)
            MODEL="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--mtp 0|1|2] [--verify] [--tokens N] [--max-ctx M] [--pp N]... [--ctx K]... [--model PATH]"
            exit 0 ;;
        *)
            echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

ARGS=(--model "$MODEL" --max-ctx "$MAX_CTX" --mtp "$MTP")
if [[ "$VERIFY" -eq 1 ]]; then
    ARGS+=(--verify-ref "$REF")
fi
for pp in "${PPS[@]}"; do
    ARGS+=(--bench-pp "$pp")
done
for ctx in "${CTXS[@]}"; do
    ARGS+=(--bench-ctx "$ctx")
done
if [[ "$TOKENS" -gt 0 ]]; then
    if [[ "$MTP" -eq 0 ]]; then
        ARGS+=(--bench-tg "$TOKENS")
    else
        if [[ "$VERIFY" -eq 0 ]]; then
            ARGS+=(--verify-ref "$REF")
        fi
        ARGS+=(--bench-mtp "$TOKENS")
    fi
fi

exec "$BIN" "${ARGS[@]}"
