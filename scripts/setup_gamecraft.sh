#!/usr/bin/env bash
# Prepare everything the GameCraft-Bench experiments need, on top of scripts/bootstrap.sh:
#   upstream/gamecraft-bench          official benchmark at the pinned commit (tasks, rubrics, verifier, judge)
#   data/codex-runtime/gamecraft-bench writable copy used inside the Native sandbox, with one local patch
#   data/assets/library{,-oga}        Kenney and OpenGameArt asset libraries (upstream fetchers)
#   data/codex-runtime/assets         the same libraries, hard-linked, for the Native and Developer sandboxes
#   tools/codex/                      Codex CLI package (pinned version; bin/codex and bin/codex-code-mode-host)
#   tools/harbor-env                  Python 3.12 venv with Harbor and gamecraft-bench (Native generation)
#   tools/verifier-venv               Python 3.10 venv for the official judge phase
#   tools/verifier-bin                ffmpeg, xdotool, godot and Xvfb on one PATH for the verifier
# Safe to re-run; finished steps are skipped.
#   scripts/setup_gamecraft.sh [--skip-assets]
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

GCB_URL=https://github.com/FreedomIntelligence/gamecraft-bench.git
GCB_COMMIT=a43347534374df9a0c1a6c001aa9380862783f6d
CODEX_VERSION=0.161.0
# sha256 of the codex binary used for the reported runs (x86_64 musl build)
CODEX_SHA=9a820c17865fa825d04db416818679a9d63bd72e50835c396f496e5684626c9c
PY312=${PYTHON312:-python3.12}
PY310=${PYTHON310:-python3.10}
SKIP_ASSETS=0
[[ "${1:-}" == --skip-assets ]] && SKIP_ASSETS=1

die() { echo "setup_gamecraft: $*" >&2; exit 1; }
[[ "$(uname -s)" == Linux ]] || die "run on Linux"
[[ -x tools/godot/godot && -x tools/sysroot/usr/bin/bwrap ]] || die "run scripts/bootstrap.sh first"
for tool in git ffmpeg xdotool "$PY312" "$PY310"; do
  command -v "$tool" >/dev/null || die "missing $tool (see README.md, GameCraft-Bench section)"
done

echo "== upstream/gamecraft-bench @ $GCB_COMMIT"
if [[ ! -d upstream/gamecraft-bench/.git ]]; then
  mkdir -p upstream
  git clone "$GCB_URL" upstream/gamecraft-bench
fi
git -C upstream/gamecraft-bench fetch -q origin "$GCB_COMMIT" 2>/dev/null || true
git -C upstream/gamecraft-bench checkout -q "$GCB_COMMIT"
[[ "$(git -C upstream/gamecraft-bench rev-parse HEAD)" == "$GCB_COMMIT" ]] || die "upstream checkout is not $GCB_COMMIT"

echo "== data/codex-runtime/gamecraft-bench (patched copy)"
RT=data/codex-runtime
if [[ ! -f $RT/gamecraft-bench/.playcompass-patched ]]; then
  rm -rf "$RT/gamecraft-bench"; mkdir -p "$RT/gamecraft-bench"
  git -C upstream/gamecraft-bench archive "$GCB_COMMIT" | tar -x -C "$RT/gamecraft-bench"
  patch -d "$RT/gamecraft-bench" -p1 < third_party/patches/gamecraft-bench-local_env.patch
  echo "$GCB_COMMIT" > "$RT/gamecraft-bench/.playcompass-patched"
fi

if [[ $SKIP_ASSETS == 0 ]]; then
  echo "== asset libraries (large download; the fetchers are idempotent)"
  mkdir -p data/assets
  "$PY312" upstream/gamecraft-bench/scripts/fetch_assets.py --dest data/assets/library
  "$PY312" upstream/gamecraft-bench/scripts/fetch_oga_assets.py --dest data/assets/library-oga
  mkdir -p "$RT/assets"
  for lib in library library-oga; do
    rm -rf "$RT/assets/$lib"; cp -al "data/assets/$lib" "$RT/assets/$lib"
  done
fi

echo "== Codex CLI $CODEX_VERSION"
if [[ -z "${PLAYCOMPASS_CODEX_BIN:-}" && ! -x tools/codex/bin/codex ]]; then
  [[ "$(uname -m)" == x86_64 ]] || die "set PLAYCOMPASS_CODEX_BIN to a codex $CODEX_VERSION bin directory"
  # The full package: bin/codex needs bin/codex-code-mode-host next to it.
  mkdir -p tools/codex .cache
  curl -fL --retry 2 -o .cache/codex-package.tar.gz \
    "https://github.com/openai/codex/releases/download/rust-v$CODEX_VERSION/codex-package-x86_64-unknown-linux-musl.tar.gz"
  tar -xzf .cache/codex-package.tar.gz -C tools/codex
  rm -f .cache/codex-package.tar.gz
fi
CODEX_DIR=${PLAYCOMPASS_CODEX_BIN:-$ROOT/tools/codex/bin}
"$CODEX_DIR/codex" --version
[[ -x $CODEX_DIR/codex-code-mode-host ]] || die "$CODEX_DIR lacks codex-code-mode-host (install the full codex package)"
if [[ "$(sha256sum "$CODEX_DIR/codex" | cut -d' ' -f1)" != "$CODEX_SHA" ]]; then
  echo "note: codex binary differs from the one used for the reported runs (version is what matters most)" >&2
fi

echo "== tools/harbor-env (Python 3.12)"
if [[ ! -x tools/harbor-env/bin/harbor ]]; then
  "$PY312" -m venv tools/harbor-env
  tools/harbor-env/bin/pip install -q -r requirements/harbor.txt
  tools/harbor-env/bin/pip install -q --no-deps upstream/gamecraft-bench
fi

echo "== tools/verifier-venv (Python 3.10)"
if [[ ! -x tools/verifier-venv/bin/python ]]; then
  "$PY310" -m venv tools/verifier-venv
  tools/verifier-venv/bin/pip install -q -r requirements/verifier.txt
fi

echo "== tools/verifier-bin"
mkdir -p tools/verifier-bin tools/verifier-sysroot/usr/lib/x86_64-linux-gnu
# Copies, not links: the offline replay sandbox sees only /usr, /lib and tools/ (mounted at /tools).
install -m 755 "$(readlink -f "$(command -v ffmpeg)")" tools/verifier-bin/ffmpeg
install -m 755 "$(readlink -f "$(command -v xdotool)")" tools/verifier-bin/xdotool
ln -sfn ../godot/godot tools/verifier-bin/godot
ln -sfn ../sysroot/usr/bin/Xvfb tools/verifier-bin/Xvfb

echo "setup_gamecraft: done"
