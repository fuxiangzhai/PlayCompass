#!/usr/bin/env bash
# Native baseline: the official GameCraft-Bench Harbor harness runs Codex on each task, inside a bubblewrap sandbox.
#   scripts/gamecraft/run_native.sh task  <task> <jobs-dir> [extra harbor args]   one task
#   scripts/gamecraft/run_native.sh batch [jobs-root] [concurrency=6] [task ...]  every task of the main split (or the
#                                                                                  listed ones), then import them as `native`
# Default jobs-root: results/gamecraft/native-jobs. A task whose newest trial already left a project.godot is skipped,
# so an interrupted batch can be re-run. Needs scripts/bootstrap.sh and scripts/setup_gamecraft.sh.
#
# Harbor runs Codex with approvals and the Codex sandbox disabled, so the whole Harbor + Codex process tree runs inside
# bwrap: no home directory, read-only system, Harbor env, Godot and Codex; writable runtime copy of gamecraft-bench and
# the asset libraries (data/codex-runtime) and the jobs directory. The environment is rebuilt with env -i, so only the
# API key and base URL from .env (PLAYCOMPASS_API_KEY, PLAYCOMPASS_BASE_URL) reach the agent; the key is never put on a
# command line. Verification is disabled here; scoring is done later by score.py.
# Settings of the reported runs: model gpt-5.6-sol, reasoning_effort=high (override with NATIVE_MODEL / NATIVE_EFFORT).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RT=$ROOT/data/codex-runtime
CODEX_BIN=${PLAYCOMPASS_CODEX_BIN:-$ROOT/tools/codex/bin}
MODEL=${NATIVE_MODEL:-gpt-5.6-sol}
EFFORT=${NATIVE_EFFORT:-high}

env_value() { [[ -f $ROOT/.env ]] && (set -a; . "$ROOT/.env"; eval "printf %s \"\${$1:-}\"") || true; }

# bwrap arguments that make the Harbor venv's base Python visible inside the sandbox when it lives outside /usr
# (pyenv, uv, conda, ~/.local): its symlink chain is recreated with --symlink and its prefix is bound read-only.
python_binds() {
  "$ROOT/tools/harbor-env/bin/python" - "$ROOT/tools/harbor-env" <<'PY'
import os, sys
env = os.path.realpath(sys.argv[1])
system = ("/usr/", "/lib/", "/lib64/", "/bin/", "/sbin/", "/etc/")
args, done = [], set()
def inside(p):
    return p.startswith(system) or p == env or p.startswith(env + "/")
def walk(path):
    parts, cur = path.strip("/").split("/"), ""
    for i, part in enumerate(parts):
        cur += "/" + part
        if os.path.islink(cur):
            target = os.readlink(cur)
            if not inside(cur) and cur not in done:
                done.add(cur); args.extend(["--symlink", target, cur])
            rest = "/".join(parts[i + 1:])
            nxt = os.path.normpath(os.path.join(os.path.dirname(cur), target))
            return walk(nxt + ("/" + rest if rest else ""))
    return path
for start in (os.path.join(sys.argv[1], "bin", "python3"), sys.base_prefix, sys.base_exec_prefix):
    real = walk(os.path.abspath(start))
    if start != sys.argv[1] and start.endswith("python3"):
        real = os.path.dirname(os.path.dirname(real))
    if not inside(real + "/") and real not in done:
        done.add(real); args.extend(["--ro-bind", real, real])
print("\n".join(args))
PY
}

run_task() {
  local task=$1 jobs; jobs=$(realpath -m "$2"); shift 2
  mkdir -p "$jobs"
  local key base
  key=${PLAYCOMPASS_API_KEY:-$(env_value PLAYCOMPASS_API_KEY)}
  base=${PLAYCOMPASS_BASE_URL:-$(env_value PLAYCOMPASS_BASE_URL)}
  [[ -n $key && -n $base ]] || { echo "set PLAYCOMPASS_API_KEY and PLAYCOMPASS_BASE_URL in .env" >&2; return 1; }
  [[ -d $RT/gamecraft-bench/tasks/$task ]] || { echo "unknown task $task (run scripts/setup_gamecraft.sh)" >&2; return 1; }
  local lib64=(); [[ -e /lib64 ]] && lib64=(--ro-bind /lib64 /lib64)
  local pybinds=(); mapfile -t pybinds < <(python_binds)
  env -i OPENAI_API_KEY="$key" OPENAI_BASE_URL="$base" HOME=/tmp/home TERM=dumb LANG=C.UTF-8 \
    PATH="/opt/codex:/opt/godot:/opt/xbin:$ROOT/tools/harbor-env/bin:/usr/bin:/bin" PYTHONPATH="$RT/gamecraft-bench" \
    GAMECRAFT_BENCH_TOOLS_MOUNTPOINT=/workspace/tools GAMECRAFT_BENCH_SANDBOX_ROOT="$jobs/sandboxes" \
    GAMECRAFT_BENCH_ASSET_LIBRARY="$RT/assets/library" GAMECRAFT_BENCH_OGA_LIBRARY="$RT/assets/library-oga" \
    GAMECRAFT_BENCH_GODOT_BIN=/opt/godot/godot GODOT_SILENCE_ROOT_WARNING=1 GAMECRAFT_BENCH_JUDGE=stub \
    NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1 \
    "$ROOT/tools/sysroot/usr/bin/bwrap" --die-with-parent --new-session --unshare-all --share-net \
      --ro-bind /usr /usr --ro-bind /lib /lib "${lib64[@]}" --ro-bind /bin /bin --ro-bind /sbin /sbin \
      --ro-bind /etc /etc --proc /proc --dev /dev --tmpfs /tmp \
      --ro-bind "$ROOT/tools/harbor-env" "$ROOT/tools/harbor-env" ${pybinds[@]+"${pybinds[@]}"} --bind "$RT" "$RT" \
      --ro-bind "$CODEX_BIN" /opt/codex --ro-bind "$ROOT/tools/godot" /opt/godot \
      --ro-bind "$ROOT/tools/sysroot/usr/bin" /opt/xbin \
      --bind "$jobs" "$jobs" --chdir "$RT/gamecraft-bench" -- \
    harbor run \
      --environment-import-path gamecraft_bench.local_env:LocalSubprocessEnvironment \
      --agent-import-path gamecraft_bench.local_agents:LocalCodex \
      --jobs-dir "$jobs" --path "$RT/gamecraft-bench/tasks/$task" \
      --model "$MODEL" --ak reasoning_effort="$EFFORT" --ae OPENAI_BASE_URL="$base" \
      --disable-verification --no-delete "$@"
}

run_batch() {
  local root; root=$(realpath -m "${1:-$ROOT/results/gamecraft/native-jobs}"); local n=${2:-6}
  shift $(( $# < 2 ? $# : 2 ))
  mkdir -p "$root"
  local tasks="$*"
  [[ -n $tasks ]] || tasks=$(python3 -c "import json,sys; print(' '.join(e['task'] for e in json.load(open(sys.argv[1]))['main']))" \
    "$ROOT/data/gamecraft/splits.json")
  local todo=() t
  for t in $tasks; do
    ls "$root/$t"/*/*/sandbox/workspace/game/project.godot >/dev/null 2>&1 || todo+=("$t")
  done
  echo "$(date -Is) native: ${#todo[@]} of $(wc -w <<<"$tasks") tasks to run, $n at a time"
  export -f run_task env_value python_binds; export ROOT RT CODEX_BIN MODEL EFFORT
  printf "%s\n" "${todo[@]}" | xargs -r -P "$n" -I{} bash -c \
    'run_task {} "$0/{}" > "$0/{}.out" 2>&1; rc=$?; echo "$(date -Is) native: {} exit=$rc"' "$root"
  mkdir -p "$root/_all"
  for t in $tasks; do
    [[ -d $root/$t ]] || continue
    for x in "$root/$t"/*/; do [[ -d $x && $(basename "$x") != sandboxes ]] && ln -sfn "$(realpath "$x")" "$root/_all/$(basename "$x")-$t"; done
  done
  "$ROOT/.venv/bin/python" "$ROOT/scripts/gamecraft/import_native.py" --jobs-root "$root/_all" --model "$MODEL"
}

case "${1:-}" in
  task) shift; [[ $# -ge 2 ]] || { sed -n 2,6p "$0"; exit 2; }; run_task "$@" ;;
  batch) shift; run_batch "$@" ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
