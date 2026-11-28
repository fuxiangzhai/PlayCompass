"""Rubric validation for the evolving-rubric loop. Pure functions only: no model calls here.

Three rubric views of one RubricVersion:
- gate:        active criteria with current weights. The only view that drives selection.
- review:      gate + probation criteria. Used for validation reviews of a proposal.
- prospective: what the gate would become if every pending group were promoted
               (replaced adaptive parents removed, pending reweights applied).

Guards are layered: deterministic checks on each proposed operation (core protection,
lineage, duplicates, dilution, hardness and weight conservation), then judgments on reviews
of common evidence (observability, repeat stability, detection of the cited failures, and
preservation of every confirmed ordering, including rejected regressions).
"""
import re
from copy import deepcopy
from .agents import SCORING, acceptance, criterion_category, score
from .schema import CriterionRecord, Review, Rubric, RubricDelta, RubricVersion

VALIDATION_PROTOCOL = "rubric-validation-v1"
ARITY = {"add": (0, 0, 1, 1), "refine": (1, 1, 1, 1), "split": (1, 1, 2, 3), "merge": (2, 4, 1, 1), "reweight": (1, 1, 0, 0)}
REGRESSION_REASONS = {"previously_passing_criterion_regressed", "new_hard_failure", "build_or_runtime_failed"}
# Observability refinements must be settled (pass/fail) in at least this share of their stage judgments.
MIN_OBSERVED_SHARE = 0.75

def _words(criterion):
    return set(re.findall(r"[a-z0-9]+", (criterion.description + " " + criterion.requirement).lower()))

def similarity(a, b):
    x, y = _words(a), _words(b)
    return len(x & y) / max(1, len(x | y))

def gate_rubric(version):
    return Rubric(criteria=[c for c in version.criteria if version.records[c.id].status == "active"], probes=version.probes)

def review_rubric(version):
    return Rubric(criteria=list(version.criteria), probes=version.probes)

def probation_rubric(version):
    criteria = [c for c in version.criteria if version.records[c.id].status == "probation"]
    return Rubric(criteria=criteria, probes=version.probes) if criteria else None

def prospective_rubric(version, groups=None):
    """Gate after promoting `groups` (default: every pending group)."""
    groups = set(version.pending) if groups is None else set(groups)
    replaced = {r for rec in version.records.values() if rec.status == "probation" and rec.group in groups for r in rec.replaces}
    weights = {k: w for g in groups for k, w in version.pending.get(g, {}).get("reweight", {}).items()}
    criteria = []
    for c in version.criteria:
        rec = version.records[c.id]
        if c.id in replaced or (rec.status == "probation" and rec.group not in groups):
            continue
        criteria.append(c.model_copy(update={"weight": weights.get(c.id, c.weight)}))
    return Rubric(criteria=criteria, probes=version.probes)

def core_share(rubric, records):
    total = sum(c.weight for c in rubric.criteria)
    return sum(c.weight for c in rubric.criteria if records[c.id].origin == "core") / total

def check_operations(version, delta, failure_ids, policy):
    """Deterministic per-operation guards. Returns (accepted operations, decisions)."""
    records, current = version.records, {c.id: c for c in version.criteria}
    active = {cid for cid, r in records.items() if r.status == "active"}
    used, new_ids, new_criteria, accepted, decisions = set(), set(), [], [], []
    core_operations = 0         # quality_focus: accepted operations creating (or reweighting) CORE/FVIS criteria
    for index, op in enumerate(delta.operations):
        reasons = []
        lo_t, hi_t, lo_c, hi_c = ARITY[op.op]
        if not (lo_t <= len(op.target_ids) <= hi_t and lo_c <= len(op.criteria) <= hi_c) \
                or (op.weight is None) == (op.op == "reweight"):
            reasons.append("operation_arity")
        if len(accepted) >= policy["max_operations"]:
            reasons.append("operation_budget")
        for target in op.target_ids:
            if target not in active:
                reasons.append("target_not_active")
            if target in used:
                reasons.append("conflicting_operations")
        if any(s not in failure_ids for s in op.source_failure_ids):
            reasons.append("ungrounded_source_failure")
        targets = [current[t] for t in op.target_ids if t in active]
        if op.op == "reweight" and targets and records[targets[0].id].origin == "core" and op.weight is not None \
                and op.weight <= targets[0].weight:
            reasons.append("core_weakening")
        if op.op in ("refine", "split", "merge") and targets:
            if any(t.hard for t in targets) and not any(c.hard for c in op.criteria):
                reasons.append("hardness_dropped")
            # Only adaptive targets are replaced on promotion; core targets stay active next to the new
            # criteria, so their weight is never transferred and needs no floor.
            replaced = [t for t in targets if records[t.id].origin == "adaptive"]
            if replaced:
                floor = max(t.weight for t in replaced) if op.op == "merge" else sum(t.weight for t in replaced)
                if sum(c.weight for c in op.criteria) < floor - 1e-9:
                    reasons.append("weight_weakening")
        others = [c for c in version.criteria if c.id not in op.target_ids] + new_criteria
        for c in op.criteria:
            if c.id in records or c.id in new_ids or len({x.id for x in op.criteria}) != len(op.criteria):
                reasons.append("criterion_id_reuse")
            if len(c.evidence_required.strip()) < 10:
                reasons.append("unobservable_specification")
            if any(similarity(c, x) >= policy["duplicate_similarity"] for x in others):
                reasons.append("duplicate_criterion")
            if SCORING["category_weights"] and criterion_category(c.id) is None:
                reasons.append("missing_category")   # new criteria must name their official category
        categories = [criterion_category(c.id) for c in op.criteria] or [criterion_category(t) for t in op.target_ids]
        non_quality = any(c not in ("CONTENT", "ART") for c in categories)
        if policy.get("quality_focus") and non_quality and core_operations >= policy["max_core_operations"]:
            reasons.append("quality_focus")
        reasons = sorted(set(reasons))
        decisions.append({"operation": index, "op": op.op, "target_ids": op.target_ids,
                          "criteria": [c.id for c in op.criteria], "accepted": not reasons, "reasons": reasons})
        if not reasons:
            accepted.append((index, op))
            core_operations += non_quality
            used.update(op.target_ids)
            new_ids.update(c.id for c in op.criteria)
            new_criteria.extend(op.criteria)
    # Global caps: drop the latest accepted operations until the prospective rubric respects them.
    while accepted:
        trial = apply_operations(version, [op for _, op in accepted], version.created_round, delta)
        reason = "criterion_budget" if len(trial.criteria) > 20 else None
        if reason is None:
            try:
                prospective = prospective_rubric(trial)
            except ValueError:   # the prospective gate itself would exceed the Rubric schema limits
                reason = "criterion_budget"
            else:
                if core_share(prospective, trial.records) < 1 - policy["max_adaptive_weight_share"] - 1e-9:
                    reason = "adaptive_weight_cap"
        if reason is None:
            break
        index, _ = accepted.pop()
        decisions[index].update(accepted=False, reasons=[reason])
    return [op for _, op in accepted], decisions

def apply_operations(version, operations, created_round, delta):
    """New version with every operation pending in probation; parents stay active until promotion."""
    number = version.version + 1
    criteria = [c.model_copy() for c in version.criteria]
    records = {k: v.model_copy(deep=True) for k, v in version.records.items()}
    pending = deepcopy(version.pending)
    for index, op in enumerate(operations):
        group = f"v{number:03d}.op{index}"
        pending[group] = {"operation": op.op, "reweight": {}, "source_failure_ids": op.source_failure_ids,
                          "rationale": op.rationale}
        if op.op == "reweight":
            pending[group]["reweight"] = {op.target_ids[0]: op.weight}
            continue
        replaces = [t for t in op.target_ids if records[t].origin == "adaptive"]
        for c in op.criteria:
            criteria.append(c.model_copy())
            records[c.id] = CriterionRecord(id=c.id, origin="adaptive", status="probation", introduced_version=number,
                operation=op.op, group=group, parents=list(op.target_ids), replaces=replaces,
                source_failure_ids=list(op.source_failure_ids))
    return RubricVersion(protocol=version.protocol, version=number, parent_version=version.version,
        created_round=created_round, kind="adoption", criteria=criteria, records=records, pending=pending,
        probes=version.probes, delta=RubricDelta(rationale=delta.rationale, operations=list(operations)))

def resolve_groups(version, promote, rejected, created_round, notes):
    """Promotion/rollback version: promoted groups become active (replacing their adaptive parents,
    applying reweights); rejected groups are retired. The previous active rubric is otherwise unchanged."""
    number = version.version + 1
    records = {k: v.model_copy(deep=True) for k, v in version.records.items()}
    weights = {k: w for g in promote for k, w in version.pending[g]["reweight"].items()}
    retire = set()
    for rec in records.values():
        if rec.status != "probation":
            continue
        if rec.group in promote:
            rec.status = "active"
            retire.update(rec.replaces)
        elif rec.group in rejected:
            rec.status, rec.retired_version, rec.note = "retired", number, "probation_rejected: " + notes.get(rec.group, "")
    for cid in retire:
        records[cid].status, records[cid].retired_version, records[cid].note = "retired", number, "replaced_by_promoted_group"
    criteria = [c.model_copy(update={"weight": weights.get(c.id, c.weight)}) for c in version.criteria
                if records[c.id].status != "retired"]
    pending = {g: v for g, v in version.pending.items() if g not in promote and g not in rejected}
    return RubricVersion(protocol=version.protocol, version=number, parent_version=version.version,
        created_round=created_round, kind="promotion" if promote else "rollback", criteria=criteria,
        records=records, pending=pending, probes=version.probes,
        decisions=[{"group": g, "promoted": g in promote, "reason": notes.get(g, "")} for g in sorted(promote | rejected)])

def combined(*reviews):
    """Findings from several reviews of the SAME evidence (gate review + probation shadow review)."""
    findings = {}
    for review in reviews:
        if review is not None:
            for f in review.findings:
                findings.setdefault(f.criterion_id, f)
    return Review(findings=list(findings.values()), repair_plan="combined view for rubric validation")

def confirmed_pair(kind, reason):
    """an order the rubric itself established: a rejection for regression, or an acceptance on a verified rubric"""
    return kind == "regression" or str(reason or "").startswith("verified_gain")

def ordering_violations(rubric, pairs, min_gain, reference=None, tolerance=0.0):
    """Every confirmed ordering must survive: accepted improvements keep better >= worse, and a candidate
    rejected for regression must still be rejected (no passing a regression by deleting or down-weighting).
    with `reference` (the gate rubric, scored on the same reviews) an inversion counts only when the new criteria
    cause it: the prospective margin is below -tolerance and below the gate's own margin minus tolerance (a fresh
    review that already inverts the order under the unchanged gate is review noise, not the proposal)."""
    ids = {c.id for c in rubric.criteria}
    violations = []
    for pair in pairs:
        better, worse = pair["better_review"], pair["worse_review"]
        if not ids <= {f.criterion_id for f in better.findings} or not ids <= {f.criterion_id for f in worse.findings}:
            violations.append({"pair": pair["id"], "reason": "missing_findings"})
            continue
        s_better = score(better, rubric, pair["better_build_ok"])
        s_worse = score(worse, rubric, pair["worse_build_ok"])
        found = {f.criterion_id for f in better.findings} & {f.criterion_id for f in worse.findings}
        if reference is not None and {c.id for c in reference.criteria} <= found:
            gate_margin = score(better, reference, pair["better_build_ok"]) - score(worse, reference, pair["worse_build_ok"])
            if s_better - s_worse + tolerance + 1e-9 < min(0.0, gate_margin):
                violations.append({"pair": pair["id"], "reason": "order_inverted", "better": s_better, "worse": s_worse,
                                   "gate_margin": gate_margin})
        elif s_better + 1e-9 < s_worse:
            violations.append({"pair": pair["id"], "reason": "order_inverted", "better": s_better, "worse": s_worse})
        if pair["kind"] == "regression" and pair["better_build_ok"]:
            accepted, why = acceptance(better, worse, rubric, pair["worse_build_ok"], min_gain)
            if accepted:
                violations.append({"pair": pair["id"], "reason": "regression_would_be_accepted", "detail": why})
    return violations

def judge_probation_children(version, groups, reviews, stability, sources, policy, purposes=None):
    """Per-group checks of new criteria on validation reviews.
    reviews: {case_id: [Review, ...]} (first entry = primary review); stability: [Review, ...] repeats of the
    champion; sources: {group: [case_id, ...]} evidence on which the cited failures were observed.
    purposes: {group: "observability"} for refinements of criteria the evidence could not settle. Those cite no
    demonstrated defect, so instead of failing on the cited evidence they must SETTLE it (pass or fail)."""
    purposes = purposes or {}
    notes = {}
    for group in groups:
        children = [cid for cid, rec in version.records.items() if rec.group == group and rec.status == "probation"]
        if not children:
            continue  # Reweight-only group: judged by ordering alone.
        statuses = {cid: [f.status for rs in reviews.values() for r in rs for f in r.findings if f.criterion_id == cid]
                    for cid in children}
        # An observability refinement exists because the available evidence could not settle the criterion; it is
        # judged by whether the stage's new observations settle it (judge_stage), not by this stale evidence.
        observability = purposes.get(group) == "observability"
        if not observability and any(not any(s in ("pass", "fail") for s in values) for values in statuses.values()):
            notes[group] = "unobservable"
            continue
        if len(stability) >= 2:
            agreement = []
            for cid in children:
                seen = [next(f.status for f in r.findings if f.criterion_id == cid) for r in stability]
                agreement.append(max(seen.count(s) for s in set(seen)) / len(seen))
            if sum(agreement) / len(agreement) < policy["min_stability"] - 1e-9:
                notes[group] = "unstable_repeat_judgment"
                continue
        cases = [c for c in sources.get(group, []) if c in reviews]
        if not cases:
            notes[group] = "source_evidence_unavailable"
            continue
        if observability:
            pass   # settled-during-stage rule in judge_stage decides promotion
        elif not any(f.criterion_id in children and f.status == "fail" for c in cases for f in reviews[c][0].findings):
            notes[group] = "does_not_detect_cited_failure"
    return notes

def judge_stage(version, rounds, min_gain, confirmed_only=False, tolerance=0.0):
    """Promotion decision for pending groups from one stage of development rounds.
    rounds: dicts with incumbent/candidate gate reviews + shadow probation reviews, build flags, accept/reason."""
    notes, promote = {}, set()
    for group, info in version.pending.items():
        children = [cid for cid, rec in version.records.items() if rec.group == group and rec.status == "probation"]
        if not children:
            promote.add(group)
            continue
        seen = {cid: set() for cid in children}
        judged = {cid: [] for cid in children}      # (side, status) per stage judgment
        utility = False
        for r in rounds:
            for side in ("incumbent", "candidate"):
                shadow = r.get(side + "_shadow")
                for f in (shadow.findings if shadow else []):
                    if f.criterion_id in seen:
                        seen[f.criterion_id].add(f.status)
                        judged[f.criterion_id].append((side, f.status))
            if r["accepted"] and r.get("incumbent_shadow") and r.get("candidate_shadow"):
                old = {f.criterion_id: f.status for f in r["incumbent_shadow"].findings}
                new = {f.criterion_id: f.status for f in r["candidate_shadow"].findings}
                utility = utility or any(old.get(c) == "fail" and new.get(c) == "pass" for c in children)
        if info.get("purpose") == "observability":
            # Promote an observability refinement when it is settled consistently, on both sides, during the stage.
            def settled(cid):
                values = judged[cid]
                share = sum(st in ("pass", "fail") for _, st in values) / len(values) if values else 0.0
                sides = {side for side, st in values if st in ("pass", "fail")}
                return share >= MIN_OBSERVED_SHARE - 1e-9 and sides == {"incumbent", "candidate"}
            if all(settled(cid) for cid in children):
                promote.add(group)
                notes[group] = "observable"
            else:
                notes[group] = "unobservable_during_stage"
            continue
        if any(not (s & {"pass", "fail"}) for s in seen.values()):
            notes[group] = "unobservable_during_stage"
        elif not utility and not any({"pass", "fail"} <= s for s in seen.values()):
            notes[group] = "not_discriminative_during_stage"
        else:
            promote.add(group)
            notes[group] = "repair_utility" if utility else "discriminative"
    if promote:
        pairs = stage_pairs(rounds, confirmed_only)
        extra = {"reference": gate_rubric(version), "tolerance": tolerance} if confirmed_only else {}
        violations = ordering_violations(prospective_rubric(version, promote), pairs, min_gain, **extra)
        if violations:
            for group in promote:
                notes[group] = "stage_ordering_violated"
            return set(), set(version.pending), notes, violations
    return promote, set(version.pending) - promote, notes, []

def stage_pairs(rounds, confirmed_only=False):
    pairs = []
    for r in rounds:
        kind = "accepted" if r["accepted"] else "regression" if r["reason"] in REGRESSION_REASONS else None
        if kind is None or (confirmed_only and not confirmed_pair(kind, r["reason"])):
            continue
        inc = combined(r["incumbent_review"], r.get("incumbent_shadow"))
        cand = combined(r["candidate_review"], r.get("candidate_shadow"))
        better, worse = (cand, inc) if kind == "accepted" else (inc, cand)
        pairs.append({"id": f"round_{r['round']:03d}", "kind": kind, "better_review": better, "worse_review": worse,
                      "better_build_ok": r["candidate_build_ok"] if kind == "accepted" else r["incumbent_build_ok"],
                      "worse_build_ok": r["incumbent_build_ok"] if kind == "accepted" else r["candidate_build_ok"]})
    return pairs
