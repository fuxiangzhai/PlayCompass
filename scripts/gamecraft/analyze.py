#!/usr/bin/env python
"""Main-table analysis: join batch runs with official GameCraft-Bench scores and compare methods task by task
(no API calls).

    .venv/bin/python scripts/gamecraft/analyze.py [--experiment main] [--out results/gamecraft/analysis/main]

Defaults read results/gamecraft/runs_index.<exp>.csv, official_scores.<exp>.csv and, when present, the second
recording official_scores.<exp>-replay2.csv, and compare playcompass:fixed-verify, playcompass:native,
fixed-verify:native and native-demos:native.

Rules:
* A score row counts only if it has no judge errors (errors == 0) and comes from a showcase export (or, for Native, from
  the Codex submission). Repeats of the same export are averaged.
* A checkpoint with both recordings scores the mean of the two recordings' means.
* A run's checkpoint is its final choice (the champion without one); starting-game methods use the base. Seeds of the
  same method and task are averaged before pairing. Native reports the tokens of its import manifest.
* Tertiles: --subset native_low|native_mid|native_high = rank tertiles of the Native official score (ties by task id).
* Paired test over tasks present in both methods: exact Wilcoxon signed-rank (zero differences dropped, ties get
  average ranks) and a percentile bootstrap 95% CI of the mean difference (10,000 resamples, seed 2027).
* Category means (mechanics, depth, visuals, art), base->final deltas and per-run tokens are reported alongside.
  Internal rubric scores are never compared across rubric versions here.
"""
import argparse
import csv
import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/gamecraft"
CATS = ["core_mechanics", "content_depth", "functional_visuals", "presentation_art"]
STARTING_ARMS = ("native", "native-demos")
DEFAULT_COMPARE = ["playcompass:fixed-verify", "playcompass:native", "fixed-verify:native", "native-demos:native"]


def wilcoxon_exact(diffs):
    """Two-sided exact signed-rank p-value with average ranks for ties (sign-flip distribution via DP)."""
    d = [x for x in diffs if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0, 0.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    doubled = [int(round(2 * r)) for r in ranks]
    w_plus = sum(r for r, x in zip(doubled, d) if x > 0)
    dist = {0: 1}
    for r in doubled:
        nxt = defaultdict(int)
        for s, c in dist.items():
            nxt[s] += c
            nxt[s + r] += c
        dist = nxt
    total = 2 ** n
    mean = sum(doubled) / 2
    p = sum(c for s, c in dist.items() if abs(s - mean) >= abs(w_plus - mean) - 1e-9) / total
    return min(1.0, p), w_plus / 2


def bootstrap_ci(diffs, reps=10000, seed=2027):
    if not diffs:
        return (None, None)
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choice(diffs) for _ in diffs) for _ in range(reps))
    return (means[int(0.025 * reps)], means[int(0.975 * reps) - 1])


REJECTED = defaultdict(int)     # export protocol -> score rows not used


def export_protocol(export, cache={}):
    if export not in cache:
        path = Path(export or "") / "export.json"
        cache[export] = json.loads(path.read_text()).get("protocol", "") if export and path.exists() else ""
    return cache[export]


def accepted_export(row):
    """Only showcase exports (gamecraft-export-v3*) and Native's own Codex submissions count."""
    protocol = export_protocol(row.get("export"))
    ok = "codex-submission" in protocol or protocol.startswith("gamecraft-export-v3")
    if not ok:
        REJECTED[protocol or "unknown"] += 1
    return ok


def load_scores(paths, judge_model):
    by_export = defaultdict(list)
    for path in paths:
        for r in csv.DictReader(open(path)):
            if judge_model and r.get("model") != judge_model:
                continue
            if str(r.get("errors", "0")) not in ("0", ""):
                continue
            if not accepted_export(r):
                continue
            by_export[(str(Path(r["run"]).resolve()), r["checkpoint"])].append(r)
    out = {}
    for key, rows in by_export.items():
        out[key] = {"reward": st.mean(float(r["reward"]) for r in rows), "n": len(rows)}
        for c in CATS:
            vals = [float(r[c]) for r in rows if r.get(c) not in (None, "")]
            out[key][c] = st.mean(vals) if vals else None
    return out


def combine_recordings(first, second):
    """Mean of per-recording means for checkpoints present in both; checkpoints in one recording keep it."""
    out = dict(first)
    for key, b in second.items():
        a = first.get(key)
        if a is None:
            out[key] = b
            continue
        merged = {"reward": (a["reward"] + b["reward"]) / 2, "n": a["n"] + b["n"], "recordings": 2}
        for c in CATS:
            merged[c] = (a[c] + b[c]) / 2 if a.get(c) is not None and b.get(c) is not None else (a.get(c) or b.get(c))
        out[key] = merged
    return out


def native_tiers(native_scores):
    """Rank tertiles of the Native score: {"native_low": set, "native_mid": set, "native_high": set}."""
    ranked = [t for _, t in sorted((score, t) for t, score in native_scores.items())]
    k = round(len(ranked) / 3)
    return {"native_low": set(ranked[:k]), "native_mid": set(ranked[k:len(ranked) - k]),
            "native_high": set(ranked[len(ranked) - k:])}


def native_tokens(run):
    codex = json.loads((run / "manifest.json").read_text()).get("codex") or {}
    harbor = codex.get("tokens") or {}
    if harbor.get("n_input_tokens") is not None:
        return int(harbor["n_input_tokens"] or 0) + int(harbor.get("n_output_tokens") or 0)
    log = codex.get("log_tokens") or {}
    return int(log.get("input_tokens", 0)) + int(log.get("output_tokens", 0))


def checkpoint_name(run, arm):
    if arm in STARTING_ARMS:
        return "base"
    m = json.loads((run / "manifest.json").read_text())
    # The run's result is its final choice (retrospective selection); runs without one use the champion.
    champ = (m.get("final_choice") or {}).get("checkpoint") or Path(m.get("champion", "")).name
    return champ or "base"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", default="main")
    ap.add_argument("--index", action="append", help="runs index CSV (default results/gamecraft/runs_index.<exp>.csv)")
    ap.add_argument("--scores", action="append", help="scores CSV (default results/gamecraft/official_scores.<exp>.csv)")
    ap.add_argument("--replay-scores", action="append",
                    help="scores CSV of the second recording (default official_scores.<exp>-replay2.csv if present)")
    ap.add_argument("--compare", action="append", help="METHOD_A:METHOD_B (difference A - B), repeatable")
    ap.add_argument("--category", action="append", default=[], choices=CATS,
                    help="also compare the final version's official category score (repeatable)")
    ap.add_argument("--judge-model", default="gpt-5.6", help="scores of different judge models are never averaged")
    ap.add_argument("--subset", action="append", default=[],
                    help="all | native_low | native_mid | native_high (repeatable; default all)")
    ap.add_argument("--out")
    args = ap.parse_args()
    exp = args.experiment
    indexes = args.index or [str(DATA / f"runs_index.{exp}.csv")]
    score_files = args.scores or [str(DATA / f"official_scores.{exp}.csv")]
    replay = args.replay_scores
    if replay is None:
        default_replay = DATA / f"official_scores.{exp}-replay2.csv"
        replay = [str(default_replay)] if default_replay.exists() else []
    compares = args.compare or DEFAULT_COMPARE
    named = {}
    subsets = args.subset or ["all"]
    scores = load_scores(score_files, args.judge_model)
    if replay:
        scores = combine_recordings(scores, load_scores(replay, args.judge_model))
    last = {}
    for index in indexes:
        for r in csv.DictReader(open(index)):
            last[(r["arm"], r["task_id"], r["seed"])] = r
    per = defaultdict(list)          # (method, task) -> list of seed records
    missing = []
    for (arm, task, seed), r in sorted(last.items()):
        if arm == "native" and r["status"] == "failed":
            # A failed native import counts in the Native mean and tiers with its official score (0 when the official
            # build check fails), or 0 without a submission; no other method starts from it.
            run = (ROOT / r["run"]).resolve() if r.get("run") else None
            score = scores.get((str(run), "base")) if run else None
            rec = score or {"reward": 0.0, "n": 0, **{c: 0.0 for c in CATS}}
            per[(arm, task)].append({"seed": seed, "champion": rec, "base": rec, "tokens":
                                     native_tokens(run) if run and (run / "manifest.json").exists() else 0,
                                     "rounds_promoted": 0, "native_failed": True})
            continue
        if r["status"] not in ("completed", "budget_exhausted"):
            missing.append({"arm": arm, "task": task, "seed": seed, "why": r["status"]})
            continue
        run = (ROOT / r["run"]).resolve()
        ck = checkpoint_name(run, arm)
        # export_gamecraft records the resolved checkpoint name ("champion" exports report the champion round).
        champ = scores.get((str(run), ck)) or scores.get((str(run), "champion"))
        base = scores.get((str(run), "base"))
        if base is None:        # shared round 0: the base checkpoint is the native-demos run's (scored once)
            r0 = json.loads((run / "manifest.json").read_text()).get("round0")
            if r0:
                base = scores.get((str((ROOT / r0["run"]).resolve()), "base"))
        if champ is None and ck == "base":
            champ = base        # no promotion: the final version is the (shared) base
        if champ is None:
            missing.append({"arm": arm, "task": task, "seed": seed, "why": "no error-free official score"})
            continue
        tokens = native_tokens(run) if arm == "native" else int(r["tokens"] or 0)
        budget = run / "environment_retry_budget.json"     # environment retries used per run
        retries = json.loads(budget.read_text()).get("extra_attempts", 0) if budget.exists() else 0
        per[(arm, task)].append({"seed": seed, "champion": champ, "base": base, "tokens": tokens,
                                 "rounds_promoted": int(r["rounds_promoted"] or 0),
                                 "promoted": arm not in STARTING_ARMS and ck != "base", "env_retries": retries})
    arms = sorted({a for a, _ in per})
    native_scores = {t: st.mean(x["champion"]["reward"] for x in xs) for (a, t), xs in per.items()
                     if a == "native" and xs}
    if native_scores:
        named.update(native_tiers(native_scores))
    table = []
    for arm in arms:
        recs = [x for (a, _), xs in per.items() if a == arm for x in xs]
        tasks = {t for (a, t) in per if a == arm}
        row = {"arm": arm, "tasks": len(tasks), "runs": len(recs),
               "official": round(st.mean(x["champion"]["reward"] for x in recs), 4),
               **{c: round(st.mean(x["champion"][c] for x in recs if x["champion"].get(c) is not None), 4)
                  for c in CATS},
               "base_to_final": round(st.mean(x["champion"]["reward"] - x["base"]["reward"] for x in recs
                                              if x["base"]), 4)
                   if any(x["base"] for x in recs) and arm not in STARTING_ARMS else None,
               "mean_tokens": int(st.mean(x["tokens"] for x in recs)),
               "failed_imports": sum(bool(x.get("native_failed")) for x in recs),
               "env_retries": sum(x.get("env_retries", 0) for x in recs),
               "promoted_runs": sum(bool(x.get("promoted")) and bool(x["base"]) for x in recs),
               "promoted_not_worse": sum(bool(x.get("promoted")) and bool(x["base"])
                                         and x["champion"]["reward"] >= x["base"]["reward"] for x in recs),
               "mean_rounds_promoted": round(st.mean(x["rounds_promoted"] for x in recs), 2)}
        table.append(row)
    comparisons = []

    # Outcomes per comparison. "final": official score of the final game (primary). "gain": final minus the run's
    # own base.
    def outcome(x, metric):
        if metric == "final":
            return x["champion"]["reward"]
        if metric.startswith("final:"):
            return x["champion"].get(metric.split(":", 1)[1])
        return x["champion"]["reward"] - x["base"]["reward"] if x["base"] else None
    metrics = ("final", "gain", *(f"final:{c}" for c in args.category))
    specs = [(name, spec, metric) for name in subsets for spec in compares for metric in metrics]
    for name, spec, metric in specs:
        if name != "all" and name not in named:
            comparisons.append({"subset": name, "a": spec.split(":")[0], "b": spec.split(":")[1], "metric": metric,
                                "tasks": 0, "note": "subset not defined (no Native scores)"})
            continue
        allowed = named.get(name) if name != "all" else None
        a, b = spec.split(":")

        def mean(arm, t):
            vals = [outcome(x, metric) for x in per[(arm, t)]]
            vals = [v for v in vals if v is not None] if arm not in STARTING_ARMS or metric != "gain" else [0.0]
            return st.mean(vals) if vals else None
        tasks = sorted(t for t in {t for (x, t) in per if x == a} & {t for (x, t) in per if x == b}
                       if mean(a, t) is not None and mean(b, t) is not None and (allowed is None or t in allowed))
        diffs = [mean(a, t) - mean(b, t) for t in tasks]
        p, w = wilcoxon_exact(diffs)
        lo, hi = bootstrap_ci(diffs)
        comparisons.append({"subset": name, "a": a, "b": b, "metric": metric, "tasks": len(tasks),
                            "mean_diff": round(st.mean(diffs), 4) if diffs else None,
                            "ci95": [round(lo, 4), round(hi, 4)] if diffs else None, "wilcoxon_p": round(p, 4),
                            "W_plus": w, "wins": sum(d > 1e-12 for d in diffs),
                            "ties": sum(abs(d) <= 1e-12 for d in diffs), "losses": sum(d < -1e-12 for d in diffs),
                            "per_task": {t: round(d, 4) for t, d in zip(tasks, diffs)}})
    # final - Native = (Native+Demos base - Native) [same game; presenter demos vs Codex demos] + (final - base).
    decomposition = []
    for arm in arms:
        if arm in STARTING_ARMS:
            continue
        parts = []
        for (a, t), xs in sorted(per.items()):
            native = [x["champion"]["reward"] for x in per.get(("native", t), []) if not x.get("native_failed")]
            if a != arm or not native:
                continue
            for x in xs:
                if x["base"]:
                    parts.append((x["champion"]["reward"] - st.mean(native), x["base"]["reward"] - st.mean(native),
                                  x["champion"]["reward"] - x["base"]["reward"]))
        if parts:
            decomposition.append({"arm": arm, "tasks": len(parts),
                                  "final_minus_native": round(st.mean(p[0] for p in parts), 4),
                                  "demo_effect": round(st.mean(p[1] for p in parts), 4),
                                  "development": round(st.mean(p[2] for p in parts), 4)})
    result = {"methods": table, "comparisons": comparisons, "missing": missing, "decomposition": decomposition,
              "rejected_score_rows": dict(REJECTED),
              "quality_vs_tokens": [{"arm": a, "task": t, "seed": x["seed"], "tokens": x["tokens"],
                                     "official": round(x["champion"]["reward"], 4)}
                                    for (a, t), xs in sorted(per.items()) for x in xs]}
    lines = [f"# GameCraft-Bench analysis ({exp})", "",
             "| method | tasks | runs | official | mech | depth | visuals | art | base→final | tokens/run | "
             "promoted rounds | env retries |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        delta = "" if r["base_to_final"] is None else f"{r['base_to_final']:+.3f}"
        lines.append(f"| {r['arm']} | {r['tasks']} | {r['runs']} | {r['official']:.3f} | {r['core_mechanics']:.3f} | "
                     f"{r['content_depth']:.3f} | {r['functional_visuals']:.3f} | {r['presentation_art']:.3f} | "
                     f"{delta} | {r['mean_tokens']:,} | {r['mean_rounds_promoted']} | {r['env_retries']} |")
    lines += ["", "| subset | comparison | outcome | tasks | mean diff | 95% CI | Wilcoxon p | W/T/L |",
              "|---|---|---|---:|---:|---|---:|---|"]
    for c in comparisons:
        if "note" in c:
            lines.append(f"| {c['subset']} | {c['a']} − {c['b']} | {c['metric']} | 0 | — | — | — | {c['note']} |")
            continue
        lines.append(f"| {c['subset']} | {c['a']} − {c['b']} | {c['metric']} | {c['tasks']} | {c['mean_diff']} | "
                     f"{c['ci95']} | {c['wilcoxon_p']} | {c['wins']}/{c['ties']}/{c['losses']} |")
    if decomposition:
        lines += ["", "Decomposition: final − Native = (Native+Demos base − Native, same game with presenter demos) + "
                  "(final − base, development)", "",
                  "| method | tasks | final − Native | demos | development |", "|---|---:|---:|---:|---:|"]
        for d in decomposition:
            lines.append(f"| {d['arm']} | {d['tasks']} | {d['final_minus_native']:+.4f} | "
                         f"{d['demo_effect']:+.4f} | {d['development']:+.4f} |")
    if REJECTED:
        lines += ["", f"Score rows of non-showcase exports not used: {dict(REJECTED)}"]
    failed = sum(r.get("failed_imports", 0) for r in table if r["arm"] == "native")
    if failed:
        lines += ["", f"Native import failures counted in the Native mean and tiers: {failed}; no other method "
                  "starts from them, so they are absent from every paired comparison."]
    if missing:
        lines += ["", f"Missing or excluded jobs: {len(missing)} (see JSON)."]
    print("\n".join(lines))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "analysis.json").write_text(json.dumps(result, indent=1))
        (out / "analysis.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
