#!/usr/bin/env bash
# Deploy circuitree to Modal, then check that the live app answers.
#
# Credentials, either:
#   - locally: a Modal profile, e.g.  MODAL_PROFILE=my-profile scripts/deploy.sh
#   - in CI:   MODAL_TOKEN_ID and MODAL_TOKEN_SECRET environment variables
set -euo pipefail
cd "$(dirname "$0")/.."

log=$(mktemp)
trap 'rm -f "$log"' EXIT

uv run modal deploy modal_app.py 2>&1 | tee "$log"

url=$(grep -oE 'https://[A-Za-z0-9.-]+\.modal\.run' "$log" | head -1 || true)
if [[ -z "$url" ]]; then
  echo "Deployed, but could not find the app URL in Modal's output; skipping the check." >&2
  exit 0
fi

# The container loads GPT-2 before serving, so give it a few minutes to come up.
echo "Checking $url ..."
for _ in $(seq 1 36); do
  if curl -sf --max-time 30 "$url/api/info" | grep -q '"models"'; then
    echo "Live: $url"
    exit 0
  fi
  sleep 10
done
echo "The app did not answer at $url/api/info within 6 minutes." >&2
exit 1
