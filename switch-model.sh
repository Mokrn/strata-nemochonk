#!/bin/sh
set -e
ACTION="${1:-status}"
case "$ACTION" in
  mistral)
    echo "[switch] Stopping strata-q4kxl.service ..."
    sudo systemctl stop strata-q4kxl.service 2>/dev/null || true
    sleep 2
    echo "[switch] Starting strata-nemochonk.service ..."
    sudo systemctl start strata-nemochonk.service
    echo "[switch] Waiting for http://127.0.0.1:8080/health ..."
    for i in $(seq 1 90); do
      if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo "[switch] READY:"
        curl -s http://127.0.0.1:8080/health; echo ""
        exit 0
      fi
      sleep 2
    done
    echo "[switch] TIMEOUT waiting for health endpoint"
    exit 1
    ;;
  qwen)
    echo "[switch] Stopping strata-nemochonk.service ..."
    sudo systemctl stop strata-nemochonk.service 2>/dev/null || true
    sleep 2
    echo "[switch] Starting strata-q4kxl.service ..."
    sudo systemctl start strata-q4kxl.service
    echo "[switch] Waiting for http://127.0.0.1:8080/health ..."
    for i in $(seq 1 180); do
      if curl -sf http://127.0.0.1:8080/health >/dev/null 2>&1; then
        echo "[switch] READY:"
        curl -s http://127.0.0.1:8080/health; echo ""
        exit 0
      fi
      sleep 2
    done
    echo "[switch] TIMEOUT waiting for health endpoint"
    exit 1
    ;;
  stop)
    sudo systemctl stop strata-nemochonk.service strata-q4kxl.service 2>/dev/null || true
    echo "[switch] Both services stopped."
    ;;
  status)
    printf "strata-nemochonk: %s\n" "$(systemctl is-active strata-nemochonk.service 2>/dev/null || echo inactive)"
    printf "strata-q4kxl:     %s\n" "$(systemctl is-active strata-q4kxl.service 2>/dev/null || echo inactive)"
    curl -sf http://127.0.0.1:8080/health && echo "" || echo "health: unreachable"
    ;;
  *)
    echo "Usage: $0 {mistral|qwen|stop|status}"
    exit 1
    ;;
esac
