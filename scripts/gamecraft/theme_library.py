"""Build and freeze reusable themes from scored game pairs on public tasks.

Commands: pairs, build, validate, leak, freeze. Build and validation use the configured API."""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from playcompass.util import ROOT, config, now, read_json, write_json  # noqa: E402

DATA = ROOT / "results/gamecraft"
OUT = ROOT / "data/themes"
SPLITS = ROOT / "data/gamecraft/splits.json"
PAIRS_PROTOCOL = "public-theme-pairs-v1"
THEMES_PROTOCOL = "public-theme-library-v1"     # = playcompass.target_buffer.THEMES_PROTOCOL
JUDGE_MODEL = "gpt-5.6"
SEED = 2027
MIN_DIFF = 0.05          # |official reward difference| of a version pair
MAX_PAIRS = 40           # per task, largest differences first
TOP_REQUIREMENTS = 3     # per pair, by weighted score difference
LESSON_PAIRS = 15        # pairs per task shown to the lesson call
VALIDATION_PAIRS = 10    # pairs per held-out task in validation
MAX_THEMES = 10          # per category
PRIOR_RANGE = (0.5, 1.5)
GATE_COVERAGE = 0.5
GATE_MARGIN = 0.25
CATEGORY = {"M": "CORE", "D": "CONTENT", "V": "FVIS", "A": "ART"}
THEME_CATEGORIES = ("CONTENT", "ART", "FVIS")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Lesson(Strict):
    category: Literal["CORE", "CONTENT", "FVIS", "ART"]
    lesson: str = Field(min_length=10, max_length=500)
    observable_evidence: str = Field(min_length=5, max_length=400)
    pair_ids: list[str] = Field(min_length=1, max_length=LESSON_PAIRS)


class Lessons(Strict):
    lessons: list[Lesson] = Field(default_factory=list, max_length=12)


class ThemeDraft(Strict):
    theme: str = Field(min_length=10, max_length=400)
    observable_evidence: str = Field(min_length=5, max_length=400)
    genres: list[str] = Field(min_length=1, max_length=12)
    lesson_ids: list[str] = Field(min_length=1)


class ThemeSet(Strict):
    themes: list[ThemeDraft] = Field(default_factory=list, max_length=MAX_THEMES)


class Match(Strict):
    pair_id: str
    theme_ids: list[str] = Field(default_factory=list, max_length=4)
    explanation: str = Field(max_length=600)


class Matches(Strict):
    matches: list[Match]


# ---------------------------------------------------------------- zero API: pairs
def norm(task):
    return task if task.startswith("gamecraft-") else "gamecraft-" + task


def genre_of(task):
    return norm(task).split("-")[1]


def split_ids():
    splits = read_json(SPLITS)
    if "dev" not in splits:
        raise SystemExit(f"{SPLITS.relative_to(ROOT)} has no dev split: rebuilding the theme library needs the "
                         "development tasks excluded from the public pool (the frozen library is data/themes/themes-v1.json)")
    return {e["id"] for e in splits["main"]}, {e["id"] for e in splits["dev"]}


def weights(formula):
    """{requirement id: official weight, summing to 1} of a breakdown formula. Three styles occur: 0.15*((M1+M2)/2),
    0.15*(M1+M2)/2 and integer weights over a total, (3*((M1+M2)/2) + 7*(...) ...) / 20 (strategy-ant-colony); the
    weights are normalized by their sum, which leaves the first two unchanged."""
    out = {}
    for m in re.finditer(r"([\d.]+)\*\(\(?([A-Z]\d+(?:\+[A-Z]\d+)*)\)/(\d+)", formula):
        for v in m.group(2).split("+"):
            out[v] = float(m.group(1)) / int(m.group(3))
    if not out:
        raise ValueError(f"unparsed official formula: {formula}")
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}


def judged(score_files, main, dev):
    """{task: {project_hash: [judged export]}} of public tasks only. Rows of main and dev tasks are dropped on their
    task id before any other field is used; their exports and breakdowns are never opened."""
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    for path in score_files:
        tag = path.name[len("official_scores."):-len(".csv")]
        for row in csv.DictReader(open(path)):
            task = norm(row.get("task") or "")
            if task in main or task in dev:
                continue
            if row.get("model") != JUDGE_MODEL or row.get("build_ok") != "True" or str(row.get("errors") or "0") != "0":
                continue
            export = Path(row["export"])
            rep = int(row.get("repeat") or 0)
            folder = DATA / "official" / tag / export.name / (f"judge-openai-{JUDGE_MODEL}" + (f"-r{rep}" if rep else ""))
            if (export, rep) in seen or not (folder / "breakdown.json").exists() or not (export / "export.json").exists():
                continue
            seen.add((export, rep))
            game = read_json(export / "export.json").get("project_hash")
            out[task][game].append({"export": str(export), "repeat": rep, "folder": str(folder)})
    return out


def version(entries):
    """Mean official scores of one game over its judged exports, with per requirement the judge's rationale of the
    best-scored demo (the highest any export reached) - what the judge saw that earned the score."""
    values, best, info = collections.defaultdict(list), {}, None
    rewards = []
    for e in entries:
        b = read_json(Path(e["folder"]) / "breakdown.json")
        rewards.append(float(b["reward"]))
        info = info or {"formula": b["formula"], "requirements": {q["id"]: q["description"] for q in b["requirements"]}}
        log = Path(e["folder"]) / "judge_log.json"
        reasons = {(x["demo_id"], x["requirement_id"]): x.get("rationale", "") for x in read_json(log)} if log.exists() else {}
        for q in b["requirements"]:
            values[q["id"]].append(float(q["aggregated"]))
            per_demo = q["per_demo"].items() if isinstance(q["per_demo"], dict) else q["per_demo"]
            for demo, score in per_demo:
                if score is not None and (q["id"] not in best or float(score) > best[q["id"]][0]):
                    best[q["id"]] = (float(score), reasons.get((demo, q["id"]), ""))
    return {"reward": statistics.mean(rewards), "n": len(entries), "info": info,
            "values": {k: statistics.mean(v) for k, v in values.items()},
            "rationale": {k: v[1] for k, v in best.items()}}


def task_pairs(task, games):
    versions = {g: version(e) for g, e in sorted(games.items()) if g}
    pairs = []
    for a in sorted(versions):
        for b in sorted(versions):
            if a >= b:
                continue
            hi, lo = (a, b) if versions[a]["reward"] >= versions[b]["reward"] else (b, a)
            diff = versions[hi]["reward"] - versions[lo]["reward"]
            if diff < MIN_DIFF:
                continue
            w = weights(versions[hi]["info"]["formula"])
            items = []
            for q, weight in w.items():
                gap = versions[hi]["values"].get(q, 0.0) - versions[lo]["values"].get(q, 0.0)
                if gap > 0:
                    items.append({"requirement": q, "category": CATEGORY[q[0]],
                                  "description": versions[hi]["info"]["requirements"].get(q, "")[:700],
                                  "better": round(versions[hi]["values"][q], 3),
                                  "worse": round(versions[lo]["values"].get(q, 0.0), 3),
                                  "weighted_diff": round(weight * gap, 4),
                                  "better_rationale": versions[hi]["rationale"].get(q, "")[:500],
                                  "worse_rationale": versions[lo]["rationale"].get(q, "")[:500]})
            items.sort(key=lambda x: (-x["weighted_diff"], x["requirement"]))
            pairs.append({"task": task, "better": hi[:12], "worse": lo[:12], "reward_diff": round(diff, 4),
                          "items": items[:TOP_REQUIREMENTS]})
    pairs.sort(key=lambda p: (-p["reward_diff"], p["better"], p["worse"]))
    for i, p in enumerate(pairs[:MAX_PAIRS]):
        p["id"] = f"{task.removeprefix('gamecraft-')}#P{i + 1:02d}"
    return pairs[:MAX_PAIRS], len(versions)


def split_tasks(tasks, seed=SEED):
    """Genre-stratified: per genre (sorted), shuffle its sorted tasks; the first round(n/3) go to validation."""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for t in sorted(tasks):
        by[genre_of(t)].append(t)
    out = {}
    for genre in sorted(by):
        names = list(by[genre])
        rng.shuffle(names)
        held = round(len(names) / 3)
        for i, t in enumerate(names):
            out[t] = "validation" if i < held else "train"
    return out


def make_pairs(score_files=None):
    main, dev = split_ids()
    files = score_files or [f for f in sorted(DATA.glob("official_scores.*.csv"))
                            if "before-" not in f.name and "with-judge-errors" not in f.name]
    games = judged(files, main, dev)
    tasks, pairs = {}, []
    for task in sorted(games):
        found, n = task_pairs(task, games[task])
        if found:
            tasks[task] = {"genre": genre_of(task), "versions": n, "pairs": len(found)}
            pairs += found
    assert not set(tasks) & (main | dev), "a main or dev task reached the theme pairs"
    for task, split in split_tasks(tasks).items():
        tasks[task]["split"] = split
    data = {"protocol": PAIRS_PROTOCOL, "created_at": now(), "judge_model": JUDGE_MODEL, "min_diff": MIN_DIFF,
            "sources": [f.name for f in files], "excluded": {"main_tasks": len(main), "dev_tasks": len(dev)},
            "tasks": tasks, "pairs": pairs}
    return data


# ---------------------------------------------------------------- API: lessons, themes, validation
LESSON_RULE = """
You study how the official GameCraft judge separated two versions of the SAME game task. The judge scores requirements
of four categories from short demo recordings: CORE core mechanics (weight 0.15), CONTENT content depth (0.35), FVIS
functional visuals (0.15) and ART art and presentation (0.35). Each pair lists the requirements where the better version
gained the most, with both scores and the judge's rationales. Write lessons: what the better versions had or showed that
the worse ones lacked, recurring across the pairs where possible. A lesson must transfer to OTHER games of this genre:
no task names, character, item, place or level names, no numbers specific to this task. Prefer differences in the game
itself (content, art, feedback) over differences in what a demo happened to record. Cite the pair ids each lesson
explains and give its category (the category of those requirements) and what a screenshot would show."""

THEME_RULE = """
Induce a small library of themes for ONE official category from lessons learned on several game tasks. A theme is a
genre-level, observable, actionable addition a developer can build into a game (e.g. "every new wave introduces a
visibly new enemy type", "results screen shows the run's progression"); it is not a restatement of a task requirement.
Merge lessons that say the same thing, keep themes distinct from each other, and cite the lesson ids each theme
summarizes (several tasks are better than one). genres: the genres of those lessons, or ["any"] when the theme holds
for most genres. No task-specific names. At most %d themes; fewer is fine.""" % MAX_THEMES

MATCH_RULE = """
Each pair lists one official requirement on which the "better" version of a game scored higher than the "worse" one,
with the judge's rationales for both. For each pair, list the ids of the themes that describe what the better version
has or shows and the worse version lacks on this requirement (at most 4). A theme matches only when the rationales show
that difference; a theme that would fit both versions equally, or the worse one better, does not match. Return every
pair id exactly once; an empty list when no theme matches."""


def gateway_for(work):
    from playcompass.provider import Gateway
    cfg = config(ROOT / "configs/default.yaml")
    cfg["api"].update(max_calls=200, timeout_s=600, http_retries=6, http_backoff_s=15, outage_wait_s=14400)
    cfg["api"].setdefault("role_extra_body", {})["meta"] = {"reasoning_effort": "high"}
    return Gateway(cfg, Path(work) / "api_usage.jsonl")


def lessons_of(gateway, task, genre, pairs):
    shown = pairs[:LESSON_PAIRS]
    ids = {p["id"] for p in shown}

    def validate(value):
        for lesson in value.lessons:
            if not set(lesson.pair_ids) <= ids:
                raise ValueError("Cite only pair ids from pairs")
    payload = {"genre": genre, "pairs": [{k: p[k] for k in ("id", "reward_diff", "items")} for p in shown]}
    result = gateway.request("meta", LESSON_RULE, payload, Lessons, validator=validate)
    return [{"id": f"{task.removeprefix('gamecraft-')}#L{i + 1}", "task": task, "genre": genre, **x.model_dump()}
            for i, x in enumerate(result.lessons)]


def themes_of(gateway, category, lessons):
    ids = {x["id"] for x in lessons}
    genres = {x["genre"] for x in lessons} | {"any"}

    def validate(value):
        for theme in value.themes:
            if not set(theme.lesson_ids) <= ids:
                raise ValueError("Cite only lesson ids from lessons")
            if not set(theme.genres) <= genres:
                raise ValueError(f"genres must be lesson genres or 'any': {sorted(genres)}")
    payload = {"category": category, "lessons": [{k: x[k] for k in ("id", "genre", "lesson", "observable_evidence")}
                                                 for x in lessons]}
    return gateway.request("meta", THEME_RULE, payload, ThemeSet, validator=validate).themes


def priors(themes, lessons, pairs):
    """prior = clip(mean weighted difference of the theme's category over the pairs its lessons cite / the same mean
    over all train pairs, PRIOR_RANGE): how much official score the difference a theme names usually carries."""
    by_pair = {p["id"]: p for p in pairs}
    by_lesson = {x["id"]: x for x in lessons}

    def carried(pair_id, category):
        return sum(i["weighted_diff"] for i in by_pair[pair_id]["items"] if i["category"] == category)
    out = []
    for t in themes:
        cited = {pid for lid in t["lesson_ids"] for pid in by_lesson[lid]["pair_ids"]}
        every = [carried(p["id"], t["category"]) for p in pairs if any(i["category"] == t["category"] for i in p["items"])]
        mine = [carried(pid, t["category"]) for pid in sorted(cited)]
        ratio = statistics.mean(mine) / statistics.mean(every) if mine and every and statistics.mean(every) > 0 else 1.0
        out.append({**t, "prior": round(min(PRIOR_RANGE[1], max(PRIOR_RANGE[0], ratio)), 3),
                    "support_tasks": len({by_lesson[lid]["task"] for lid in t["lesson_ids"]}),
                    "support_pairs": len(cited)})
    return out


def build(gateway, data, workers=6):
    train = [t for t, v in data["tasks"].items() if v["split"] == "train"]
    pairs = [p for p in data["pairs"] if p["task"] in train]
    by_task = collections.defaultdict(list)
    for p in pairs:
        by_task[p["task"]].append(p)
    with ThreadPoolExecutor(workers) as pool:
        lessons = [x for chunk in pool.map(lambda t: lessons_of(gateway, t, genre_of(t), by_task[t]), sorted(by_task))
                   for x in chunk]
    themes = []
    for category in THEME_CATEGORIES:
        mine = [x for x in lessons if x["category"] == category]
        if not mine:
            continue
        for i, t in enumerate(themes_of(gateway, category, mine)):
            themes.append({"id": f"THEME-{category}-{i + 1:02d}", "category": category, **t.model_dump()})
    themes = priors(themes, lessons, pairs)
    return {"protocol": THEMES_PROTOCOL, "status": "draft", "created_at": now(), "train_tasks": sorted(train),
            "pairs_sha256": data.get("sha256"), "lessons": lessons, "themes": themes}


def match(gateway, themes, items):
    ids = {t["id"] for t in themes}
    wanted = [i["pair_id"] for i in items]

    def validate(value):
        if [m.pair_id for m in value.matches] != wanted:
            raise ValueError("Return every pair id exactly once, in the given order")
        for m in value.matches:
            if not set(m.theme_ids) <= ids:
                raise ValueError("Use only listed theme ids")
    payload = {"themes": [{k: t[k] for k in ("id", "category", "theme", "observable_evidence")} for t in themes],
               "pairs": items}
    return {m.pair_id: m.theme_ids for m in gateway.request("meta", MATCH_RULE, payload, Matches, validator=validate).matches}


def validate_library(gateway, data, draft, workers=6):
    held = sorted(t for t, v in data["tasks"].items() if v["split"] == "validation")
    rows = []
    jobs = []
    for task in held:
        pairs = [p for p in data["pairs"] if p["task"] == task][:VALIDATION_PAIRS]
        items = []
        for p in pairs:
            top = [i for i in p["items"] if i["category"] in THEME_CATEGORIES][:1]
            if top:
                i = top[0]
                items.append({"pair_id": p["id"], "category": i["category"], "requirement": i["description"],
                              "better_rationale": i["better_rationale"], "worse_rationale": i["worse_rationale"]})
        themes = [t for t in draft["themes"] if "any" in t["genres"] or genre_of(task) in t["genres"]]
        if items and themes:
            swapped = [{**x, "better_rationale": x["worse_rationale"], "worse_rationale": x["better_rationale"]}
                       for x in items]
            jobs.append((task, themes, items, swapped))
    with ThreadPoolExecutor(workers) as pool:
        real = list(pool.map(lambda j: match(gateway, j[1], j[2]), jobs))
        control = list(pool.map(lambda j: match(gateway, j[1], j[3]), jobs))
    for (task, themes, items, _), r, c in zip(jobs, real, control):
        for x in items:
            rows.append({"task": task, "pair_id": x["pair_id"], "category": x["category"],
                         "matched": r[x["pair_id"]], "matched_swapped": c[x["pair_id"]]})
    coverage = sum(bool(r["matched"]) for r in rows) / len(rows) if rows else 0.0
    swapped = sum(bool(r["matched_swapped"]) for r in rows) / len(rows) if rows else 0.0
    passed = bool(rows) and coverage >= GATE_COVERAGE and coverage - swapped >= GATE_MARGIN
    used = collections.Counter(t for r in rows for t in r["matched"])
    return {"protocol": THEMES_PROTOCOL, "created_at": now(), "held_out_tasks": held, "pairs": len(rows),
            "coverage": round(coverage, 3), "coverage_swapped": round(swapped, 3),
            "gate": {"coverage": GATE_COVERAGE, "margin": GATE_MARGIN}, "passed": passed,
            "theme_use": dict(sorted(used.items())), "rows": rows}


# ---------------------------------------------------------------- zero API: leak check, freeze
STOP = set("""about above after again against also among another any are around away back been before being below
between both but can cannot clear clearly come could does doing done down during each either enough even every first
from game games gameplay have having into just later least like made make makes many more most much must near next none
only other over own player players same screen screens should show shown shows since some such than that their them then
there these they this those through under until upon very visible visibly were what when where which while with within
without would your level levels new each""".split())


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 4 and w not in STOP}


def leak_report(themes, specs, main):
    """Flag theme words found in at most 2 task specifications, one of them a main evaluation task: task-specific vocabulary
    of the main split must not reach the library. specs: {task_id: specification}."""
    df = collections.Counter(w for text in specs.values() for w in words(text))
    holders = collections.defaultdict(set)
    for task, text in specs.items():
        for w in words(text):
            holders[w].add(task)
    flags = []
    for t in themes:
        for w in sorted(words(" ".join((t["theme"], t["observable_evidence"])))):
            if 0 < df[w] <= 2 and holders[w] & main:
                flags.append({"theme": t["id"], "word": w, "tasks": sorted(holders[w])})
    return flags


def task_specs():
    return {read_json(p)["id"]: read_json(p)["specification"] for p in sorted((ROOT / "data/tasks").glob("gamecraft-*.json"))}


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(draft, validation, leak, allow=()):
    if not validation["passed"]:
        raise SystemExit(f"validation gate failed (coverage {validation['coverage']}, swapped "
                         f"{validation['coverage_swapped']}): the library is not used (targets run without themes)")
    open_flags = [f for f in leak["flags"] if f["word"] not in set(allow)]
    if open_flags:
        raise SystemExit(f"leak check flags {len(open_flags)} words; review them, then pass --allow: {open_flags[:5]}")
    return {"protocol": THEMES_PROTOCOL, "status": "frozen", "frozen_at": now(),
            "validation": {k: validation[k] for k in ("coverage", "coverage_swapped", "gate", "passed", "pairs")},
            "leak_allowed": sorted(set(allow)), "train_tasks": draft["train_tasks"],
            "themes": [{k: t[k] for k in ("id", "category", "theme", "observable_evidence", "genres", "prior",
                                          "support_tasks", "support_pairs")} for t in draft["themes"]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["pairs", "build", "validate", "leak", "freeze"])
    parser.add_argument("--version", default="v1")
    parser.add_argument("--allow", nargs="*", default=[])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs_path, draft_path = OUT / f"pairs-{args.version}.json", OUT / f"themes-draft-{args.version}.json"
    validation_path, leak_path = OUT / f"validation-{args.version}.json", OUT / f"leak-{args.version}.json"
    final_path = OUT / f"themes-{args.version}.json"
    if final_path.exists():
        raise SystemExit(f"{final_path} is frozen; use a new --version")
    if args.step == "pairs":
        data = make_pairs()
        write_json(pairs_path, data)
        print(json.dumps({"pairs": len(data["pairs"]), "tasks": len(data["tasks"]),
                          "train": sum(v["split"] == "train" for v in data["tasks"].values()),
                          "validation": sum(v["split"] == "validation" for v in data["tasks"].values())}, indent=1))
        return
    data = read_json(pairs_path)
    data["sha256"] = file_sha(pairs_path)
    if args.step == "build":
        draft = build(gateway_for(OUT / f"work-{args.version}"), data, args.workers)
        write_json(draft_path, draft)
        print(json.dumps({"lessons": len(draft["lessons"]), "themes": collections.Counter(t["category"] for t in draft["themes"])}))
    elif args.step == "validate":
        report = validate_library(gateway_for(OUT / f"work-{args.version}"), data, read_json(draft_path), args.workers)
        write_json(validation_path, report)
        print(json.dumps({k: report[k] for k in ("pairs", "coverage", "coverage_swapped", "passed")}))
    elif args.step == "leak":
        main_ids, _ = split_ids()
        flags = leak_report(read_json(draft_path)["themes"], task_specs(), main_ids)
        write_json(leak_path, {"created_at": now(), "flags": flags})
        print(json.dumps({"flags": len(flags), "words": sorted({f["word"] for f in flags})}))
    else:
        frozen = freeze(read_json(draft_path), read_json(validation_path), read_json(leak_path), args.allow)
        write_json(final_path, frozen)
        print(json.dumps({"themes": len(frozen["themes"]), "path": str(final_path.relative_to(ROOT)),
                          "sha256": file_sha(final_path)}))


if __name__ == "__main__":
    main()
