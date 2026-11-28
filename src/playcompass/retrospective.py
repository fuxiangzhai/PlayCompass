"""Final retrospective selection (retrospective-v1).

The development loop exports its last champion. With relaxed acceptance a run can promote a version that is
worse than an earlier one (in development runs, 1 of 8 accepted candidates scored 0.037 below the base). After the
last round (selection.retrospective), the final champion is compared once more with the base and the most recent
earlier accepted versions (max_versions in total, most recent first), each pair on paired evidence: the earlier
pair's scripts are the final champion's first `carry` showcase demos and the earlier version's, all replayed on BOTH
versions by the official offline replay; their frames lead each side's priority frames in the same order (motion
strips; a script that plays on one side only is a paired-failure observation of the other, one that plays on neither
is dropped), then the usual blind two-order comparison (comparator role) under the final gate rubric.

Conservative rule: an earlier version replaces the final champion only if BOTH orders prefer it; when several do, the
most recent of them is chosen. The manifest records final_choice (= the champion when nothing is replaced); the
export and analysis use final_choice and also score the champion when it differs (secondary report).

The retrospective only refines a finished run, so it never fails it: before each comparison it checks that the API call
budget still covers both orders (else it stops, "api_budget_exhausted"), and any error keeps the choice made so far
and is recorded in final_choice["error"].
"""
from pathlib import Path

from .evidence_agent import frame_policy, groups_of, replay_stage, with_groups
from .integrity import load_evidence, project_hash, seal
from .showcase_evidence import carried_traces, showcase_policy
from .util import write_json

PROTOCOL = "retrospective-v1"
DEFAULTS = {"enabled": False, "max_versions": 5}


def retrospective_policy(cfg):
    value = {**DEFAULTS, **((cfg.get("selection") or {}).get("retrospective") or {})}
    if set(value) - set(DEFAULTS):
        raise ValueError("Unknown selection.retrospective settings: " + str(sorted(set(value) - set(DEFAULTS))))
    if type(value["enabled"]) is not bool:
        raise ValueError("selection.retrospective.enabled must be true or false")
    if type(value["max_versions"]) is not int or not 1 <= value["max_versions"] <= 8:
        raise ValueError("selection.retrospective.max_versions must be an integer in 1..8")
    return value


def earlier_versions(checkpoints, champion, limit):
    """Accepted checkpoints other than the champion, most recent first: the base and the limit-1 latest rounds."""
    accepted = [c for c in checkpoints if c.get("accepted") and c["project"] != str(champion)]
    if not accepted:
        return []
    base, rounds = [c for c in accepted if c["name"] == "base"], [c for c in accepted if c["name"] != "base"]
    return list(reversed(base + (rounds[-(limit - 1):] if limit > 1 else [])))


def scripts(final_traces, earlier_traces):
    """{name: spec} of the pair's comparison scripts: the final champion's first showcase demos, then the earlier
    version's, under names both versions share."""
    specs = {}
    for owner, traces in (("final", final_traces), ("earlier", earlier_traces)):
        for name, trace in traces.items():
            if any(spec["trace"] == trace for spec in specs.values()):
                continue              # a demo the later version carried unchanged from the earlier one
            label = f"showcase demo '{name}' of the {'later' if owner == 'final' else 'earlier'} version"
            specs[f"x{owner[0]}_{name}"[:50]] = {
                "trace": trace, "criterion_ids": [], "label": label,
                "purpose": f"{label}, replayed unchanged by the official verifier on BOTH compared versions (fresh launch, "
                           "1280x720, real time; paired evidence: the other side shows the same script); "}
    return specs


def packet(cfg, evidence, results, other, specs, folder):
    """The version's evidence with the pair's replays leading the priority frames (same order on both sides)."""
    policy = frame_policy(cfg, {"frames_per_trace": max(1, min(4, (cfg["api"]["max_images"] // 2) // len(specs)))})
    path = folder / "paired_evidence.json"
    merged = with_groups(evidence, groups_of(results, specs, policy, folder / "strips", other), path, first=True)
    if merged is evidence:
        return evidence
    # The pair scripts already fill each side's budget in the same order: no source quotas (agents.budgeted_priority),
    # so the final champion's own evidence-agent clips cannot displace them on one side only.
    merged["frame_quotas"] = False
    return seal(merged, path)


def choose_final(journal, agents, cfg, task, rubric, run, checkpoints, champion, champion_evidence, policy):
    """final_choice record of the run (written to run/retrospective/retrospective.json)."""
    from .paired import compare_pair
    run = Path(run)
    final = next(c for c in reversed(checkpoints) if c["project"] == str(champion))
    final_hash = project_hash(champion)
    out = {"protocol": PROTOCOL, "champion": final["name"], "checkpoint": final["name"], "project": str(champion),
           "project_hash": final_hash, "replaced": False, "compared": []}
    needed = 2 * (cfg["api"]["retries"] + 1)                # both orders of one comparison, with retries
    try:
        show = showcase_policy(cfg)
        final_traces = carried_traces(champion_evidence, show) if show["enabled"] else {}
        for earlier in earlier_versions(checkpoints, champion, policy["max_versions"]):
            project = Path(earlier["project"])
            earlier_hash = project_hash(project)
            if earlier_hash == final_hash:
                continue
            folder = run / "retrospective" / earlier["name"]
            evidence = load_evidence(earlier["evidence"])
            earlier_traces = carried_traces(evidence, show) if show["enabled"] else {}
            specs = scripts(final_traces, earlier_traces)
            left, right = champion_evidence, evidence
            if specs and evidence.get("build_ok"):
                traces = {n: spec["trace"] for n, spec in specs.items()}
                workers = show["replay_workers"]
                final_results = replay_stage(journal, task, f"retrospective.{earlier['name']}.final_replays", champion,
                                             traces, folder / "final/replay", workers)
                earlier_results = replay_stage(journal, task, f"retrospective.{earlier['name']}.earlier_replays", project,
                                               traces, folder / "earlier/replay", workers)
                left = packet(cfg, champion_evidence, final_results, earlier_results, specs, folder / "final")
                right = packet(cfg, evidence, earlier_results, final_results, specs, folder / "earlier")
            affordable = journal.call(f"retrospective.{earlier['name']}.budget",
                                      {"protocol": PROTOCOL, "final": final_hash, "earlier": earlier_hash},
                                      lambda: agents.mock or agents.gateway.calls + needed <= cfg["api"]["max_calls"])
            if not affordable:
                out["stopped"] = "api_budget_exhausted"
                break
            pair_dir = folder / "comparison"
            records = journal.call(f"retrospective.{earlier['name']}.comparison",
                                   {"protocol": PROTOCOL, "final": final_hash, "earlier": earlier_hash, "left": left,
                                    "right": right, "rubric": rubric.model_dump()},
                                   lambda: compare_pair(agents, task, rubric, final_hash, left, earlier_hash, right, pair_dir),
                                   artifacts=[pair_dir])
            wins = len(records) == 2 and all(r.get("evidence_valid") and r.get("preferred_version") == earlier_hash
                                             for r in records)
            out["compared"].append({"name": earlier["name"], "project_hash": earlier_hash, "comparison": str(pair_dir),
                                    "preferred": [r.get("preferred_version") for r in records], "earlier_wins": wins})
            if wins and not out["replaced"]:          # most recent first: the first earlier winner is the most recent one
                out.update(checkpoint=earlier["name"], project=earlier["project"], project_hash=earlier_hash, replaced=True)
    except Exception as exc:      # a final refinement: keep the choice made so far, never fail the finished run
        out["error"] = f"{type(exc).__name__}: {exc}"[:500]
    write_json(run / "retrospective" / "retrospective.json", out)
    return out
