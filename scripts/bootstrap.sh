#!/usr/bin/env bash
# Install the pinned Godot binary and the PlayCompass Python package in this checkout.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -s)" != Linux ]]; then
  echo "Run bootstrap on Linux with bubblewrap support." >&2
  exit 1
fi

case "$(uname -m)" in
  x86_64)
    godot_arch=x86_64
    godot_sha=30e6b6d141f0cd5bebd629ad1d0ef1324e60091bb20662d026b402ba58c59937
    ;;
  aarch64|arm64)
    godot_arch=arm64
    godot_sha=c9154154de14acb1f38a6c8618f01f4111ecbd1cdbcecd0a5151be42de2bd1c9
    ;;
  *) echo "Unsupported Linux architecture: $(uname -m)" >&2; exit 1 ;;
esac

for tool in bwrap Xvfb rg taskset curl; do
  if ! command -v "$tool" >/dev/null; then
    echo "Missing $tool. Install the system packages listed in README.md." >&2
    exit 1
  fi
done

python_executable="${1:-python3}"
if [[ ! -x .venv/bin/python ]]; then
  "$python_executable" -m venv .venv
fi
.venv/bin/python -m pip install -e '.[test]'

mkdir -p tools/godot tools/sysroot/usr/bin .cache
for tool in bwrap Xvfb rg; do
  install -m 755 "$(command -v "$tool")" "tools/sysroot/usr/bin/$tool"
done
archive="Godot_v4.6.2-stable_linux.$godot_arch.zip"
if ! [[ -f ".cache/$archive" ]] || ! sha256sum --check --status <<<"$godot_sha  .cache/$archive"; then
  curl -fL --retry 2 -o ".cache/$archive.part" \
    "https://github.com/godotengine/godot-builds/releases/download/4.6.2-stable/$archive"
  sha256sum --check <<<"$godot_sha  .cache/$archive.part"
  mv ".cache/$archive.part" ".cache/$archive"
fi
.venv/bin/python -m zipfile -e ".cache/$archive" tools/godot
install -m 755 "tools/godot/${archive%.zip}" tools/godot/godot
bin/playcompass doctor
