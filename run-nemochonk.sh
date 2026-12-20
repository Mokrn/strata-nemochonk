#!/bin/sh
cd "/data/strata-nemochonk"
ulimit -l unlimited 2>/dev/null || ulimit -l 65536000
sudo -n /usr/local/bin/strata-power-cap.sh || true
exec "/data/strata-src/.venv/bin/python" -u "/data/strata-nemochonk/serve/server.py" \
     --config "/data/strata-nemochonk/strata-nemochonk.json"
