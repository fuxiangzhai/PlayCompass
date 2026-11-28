#!/usr/bin/env bash
# One-command environment setup for PlayCompass.
#   bash scripts/setup.sh                # full setup: Python package, Godot, GameCraft-Bench, assets, Codex
#   bash scripts/setup.sh --minimal      # Python package + Godot only (enough for mock mode and tests)
#   bash scripts/setup.sh --skip-assets  # full setup without the ~7 GB upstream asset libraries
set -euo pipefail
cd "$(dirname "$0")/.."

MINIMAL=0
SKIP_ASSETS=0
for arg in "$@"; do
  case "$arg" in
    --minimal) MINIMAL=1 ;;
    --skip-assets) SKIP_ASSETS=1 ;;
    -h|--help)
      sed -n '2,5p' "$0" | sed 's/^# *//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --minimal or --skip-assets)" >&2
      exit 1
      ;;
  esac
done

bash scripts/bootstrap.sh

if [[ $MINIMAL == 0 ]]; then
  if [[ $SKIP_ASSETS == 1 ]]; then
    bash scripts/setup_gamecraft.sh --skip-assets
  else
    bash scripts/setup_gamecraft.sh
  fi
fi
