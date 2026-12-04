#!/usr/bin/env bash
# Starts the coordinator with TLS inside a GitHub Codespace (port 50050 must be forwarded as https/public).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[ -f /tmp/fl_cert.pem ] || openssl req -x509 -newkey rsa:2048 -nodes -keyout /tmp/fl_key.pem \
  -out /tmp/fl_cert.pem -days 7 -subj /CN=localhost 2>/dev/null
cd "$ROOT/phase2_distributed/python/coordinator"
exec python3 -u coordinator.py --tls-cert /tmp/fl_cert.pem --tls-key /tmp/fl_key.pem
