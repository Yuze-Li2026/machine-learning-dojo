#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "========================================================================"
echo "  Machine Learning Dojo — Local Research Workbench Launcher"
echo "========================================================================"

if [ ! -d "node_modules" ]; then
  echo "[setup] Installing frontend dependencies via npm install..."
  npm install
fi

(
  sleep 3
  if command -v open >/dev/null 2>&1; then
    open "http://localhost:5173"
  elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "http://localhost:5173"
  fi
) &

exec npm run dev
