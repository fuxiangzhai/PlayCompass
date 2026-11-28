"""Evolving rubric controller for one development run.

Stages alternate with rubric updates: within a stage the gate rubric is frozen and drives every
selection. At a stage boundary the controller (1) decides pending probation groups from what the
stage observed and promotes or rolls them back, then (2) asks the Evolver for an evidence-grounded
RubricDelta, guards it deterministically, reviews common evidence under the proposal and adopts the
surviving operations into probation. Probation criteria are judged only by separate shadow reviews
and never gate selection. Core criteria (the initial task rubric) can never be removed or weakened.
"""
from pathlib import Path
from .agents import CATEGORIES, CATEGORY_NAMES, category_shares, criterion_category, score
from .integrity import load_evidence
from .rubric_validation import (VALIDATION_PROTOCOL, apply_operations, check_operations, gate_rubric,
    judge_probation_children, judge_stage, ordering_violations, probation_rubric, prospective_rubric,
    resolve_groups, review_rubric, combined, similarity, confirmed_pair)
from .schema import CriterionRecord, Review, Rubric, RubricVersion
from .util import digest, write_json
from .stages import independent, journal_of

EVOLUTION_PROTOCOL = "evolving-rubric-v1"
DEFAULTS = {"enabled": False, "every_rounds": 2, "max_operations": 3, "max_adaptive_weight_share": 0.5,
            "max_calibration_pairs": 3, "max_validation_cases": 6, "max_source_cases": 2,
            "stability_repeats": 2, "min_stability": 0.75, "duplicate_similarity": 0.85, "verifiability": False,

            "probation_probes": 0, "probation_repair": False,
            # at each stage boundary the champion's weakest official category becomes an archive case.
            "category_gaps": False,
            # fusion: criteria of the frozen outer-loop genome's rubric for this task (native-demos outer_prior) that the
            # current rubric lacks are shown to the Evolver as importable candidates (at most outer_prior_max), the
            # champion's weakest official categories first (was 6 in g* order, which showed only CORE).
            "outer_prior": False, "outer_prior_max": 14,
            # ordering "confirmed" = validation and promotion keep only orders the rubric itself
            # established (accepted on a verified gain, or rejected for a regression; not A/B-only, relaxed or expansion
            # promotions) and count an inversion only when the new criteria cause it, beyond ordering_tolerance and
            # beyond the gate's own margin on the same reviews ("strict" = v1: every order, any inversion).
            # quality_focus: CONTENT/ART-first proposals; at most max_core_operations operations create CORE/FVIS criteria.
            "ordering": "strict", "ordering_tolerance": 0.0, "quality_focus": False, "max_core_operations": 1}
# Failure kinds that describe a criterion the evidence could not settle (not a demonstrated game defect).
VERIFY_KINDS = {"unobservable", "verdict_conflict"}

def rubric_policy(cfg):
    value = {**DEFAULTS, **cfg.get("rubric_evolution", {})}
    if set(value) - set(DEFAULTS):
        raise ValueError("Unknown rubric_evolution settings: " + str(sorted(set(value) - set(DEFAULTS))))
    for key in ("enabled", "verifiability", "probation_repair", "category_gaps", "outer_prior", "quality_focus"):
        if type(value[key]) is not bool:
            raise ValueError(f"rubric_evolution.{key} must be boolean")
    for key, low, high in (("every_rounds", 1, 20), ("max_operations", 1, 6), ("max_calibration_pairs", 0, 10),
                           ("max_validation_cases", 1, 12), ("max_source_cases", 1, 6), ("stability_repeats", 1, 4),
                           ("probation_probes", 0, 4), ("outer_prior_max", 1, 20), ("max_core_operations", 0, 6)):
        if type(value[key]) is not int or not low <= value[key] <= high:
            raise ValueError(f"rubric_evolution.{key} must be an integer in {low}..{high}")
    if value["ordering"] not in ("strict", "confirmed"):
        raise ValueError("rubric_evolution.ordering must be 'strict' or 'confirmed'")
    for key, low, high in (("max_adaptive_weight_share", 0.0, 0.9), ("min_stability", 0.0, 1.0), ("duplicate_similarity", 0.3, 1.0),
                           ("ordering_tolerance", 0.0, 0.1)):
        if type(value[key]) not in (int, float) or not low <= value[key] <= high:
            raise ValueError(f"rubric_evolution.{key} must be in {low}..{high}")
    return value

def rebase_review(review, rubric, added=None):
    """Align a review with a new gate rubric: keep existing findings, add findings for promoted criteria."""
    current = {f.criterion_id: f for f in review.findings}
    current.update(added or {})
    missing = [c.id for c in rubric.criteria if c.id not in current]
    if missing:
        raise ValueError("Cannot rebase review; no findings for " + ", ".join(missing))
    return Review(findings=[current[c.id] for c in rubric.criteria], repair_plan=review.repair_plan)

def _key(evidence):
    return evidence.get("integrity", {}).get("digest") or digest(evidence)

class RubricEvolution:
    def __init__(self, run, rubric, policy, min_gain, prior=None):
        self.dir = Path(run) / "rubric_evolution"
        (self.dir / "versions").mkdir(parents=True, exist_ok=True)
        self.policy, self.min_gain = policy, min_gain
        self.initial = rubric
        v0 = RubricVersion(protocol=EVOLUTION_PROTOCOL, version=0, created_round=0, kind="initial",
            criteria=rubric.criteria, probes=rubric.probes,
            records={c.id: CriterionRecord(id=c.id, origin="core", status="active", introduced_version=0) for c in rubric.criteria})
        self.versions, self.failures, self.outcomes, self.pairs, self.stage, self.proposals = [v0], [], [], [], [], []
        self.shadow, self._failure_keys = {}, {}
        # Per gate criterion: how often reviews could settle it (verifiability mode only).
        self.observability = {}
        if policy["outer_prior"] and prior is None:
            raise ValueError("rubric_evolution.outer_prior needs the outer-loop prior rubric (native-demos outer_prior)")
        self.prior = list(prior.criteria) if policy["outer_prior"] else []
        self._prior_cases, self.prior_imports, self._prior_gaps = {}, [], {}
        self._save(v0)

    @property
    def current(self):
        return self.versions[-1]

    def gate(self):
        return gate_rubric(self.current)

    def _save(self, version):
        write_json(self.dir / "versions" / f"v{version.version:03d}.json", version.model_dump())

    def _adopt(self, version):
        self.versions.append(version)
        self._save(version)

    def shadow_review(self, agents, task, evidence):
        """Probation criteria are judged separately on the same evidence; never mixed into gate reviews."""
        probation = probation_rubric(self.current)
        if probation is None or not evidence.get("build_ok"):
            return None
        key = (self.current.version, _key(evidence))
        if key not in self.shadow:
            self.shadow[key] = agents.review(task, probation, evidence)
        return self.shadow[key]

    def _prefetch_shadows(self, agents, task, evidences):
        """Issue the shadow reviews shadow_review() would make for these packets, in the same order and with
        the same cache rule (one review per distinct packet and gate version), concurrently."""
        probation = probation_rubric(self.current)
        if probation is None:
            return
        todo = {}
        for evidence in evidences:
            key = (self.current.version, _key(evidence))
            if evidence.get("build_ok") and key not in self.shadow and key not in todo:
                todo[key] = evidence
        results = independent(journal_of(agents), [("agent.review", lambda evidence=evidence: agents.review(task, probation, evidence))
                                                  for evidence in todo.values()])
        self.shadow.update(zip(todo, results))

    def _archive(self, round_index, side, path, evidence, review, shadow):
        rows = []
        if not evidence.get("build_ok"):
            rows.append(("build_failure", None, str(evidence.get("error") or evidence.get("status"))[:400], []))
        for rv, kind in ((review, "criterion_fail"), (shadow, "probation_fail")):
            for f in (rv.findings if rv else []):
                if f.status == "fail":
                    rows.append((kind, f.criterion_id, f.explanation[:400], f.evidence_ids[:8]))
            for issue in (rv.unmapped_issues if rv else []):
                rows.append(("unmapped_issue", None, issue.summary[:400], issue.evidence_ids[:8]))
        for kind, criterion, summary, ids in rows:
            key = (_key(evidence), kind, criterion or summary[:80])
            if key in self._failure_keys:
                self._failure_keys[key]["rounds"] = sorted(set(self._failure_keys[key]["rounds"]) | {round_index})
                continue
            case = {"id": f"F{len(self.failures) + 1:03d}", "round": round_index, "rounds": [round_index], "side": side,
                    "kind": kind, "criterion_id": criterion, "summary": summary, "evidence_ids": ids,
                    "evidence_path": str(path), "project_hash": evidence.get("project_hash"),
                    "rubric_version": self.current.version}
            self.failures.append(case)
            self._failure_keys[key] = case

    def _archive_verifiability(self, round_index, side, path, evidence, review, conflicted):
        """Verifiability mode: criteria the resolved gate review left unknown, and criteria whose independent
        reviews disagreed, become archive cases the Evolver may refine into observable sub-criteria."""
        if not evidence.get("build_ok"):
            return
        for f in review.findings:
            stats = self.observability.setdefault(f.criterion_id, {"judged": 0, "unknown": 0, "conflict": 0, "case_ids": []})
            stats["judged" if f.status in ("pass", "fail") else "unknown"] += 1
            rows = []
            if f.status == "insufficient_evidence":
                rows.append(("unobservable", f.explanation[:400], f.evidence_ids[:8]))
            if f.criterion_id in conflicted:
                stats["conflict"] += 1
                rows.append(("verdict_conflict", "Independent reviews of the same evidence disagreed; final: "
                             + f.status + ". " + f.explanation[:300], f.evidence_ids[:8]))
            for kind, summary, ids in rows:
                key = (_key(evidence), kind, f.criterion_id)
                if key in self._failure_keys:
                    self._failure_keys[key]["rounds"] = sorted(set(self._failure_keys[key]["rounds"]) | {round_index})
                    continue
                case = {"id": f"F{len(self.failures) + 1:03d}", "round": round_index, "rounds": [round_index], "side": side,
                        "kind": kind, "criterion_id": f.criterion_id, "summary": summary, "evidence_ids": ids,
                        "evidence_path": str(path), "project_hash": evidence.get("project_hash"),
                        "rubric_version": self.current.version}
                self.failures.append(case)
                self._failure_keys[key] = case
                stats["case_ids"] = (stats["case_ids"] + [case["id"]])[-4:]

    def _category_gaps(self, review):
        """Official weight the champion loses per category (weight x unmet share; a category without any criterion
        loses its whole weight); None when the gate rubric has no official categories."""
        gate = self.gate()
        if not all(criterion_category(c.id) for c in gate.criteria):
            return None
        statuses = {f.criterion_id: f.status for f in review.findings}
        shares = category_shares({c.id: statuses.get(c.id) == "pass" for c in gate.criteria}, gate)
        gaps = {k: CATEGORIES[k] * (1 - got / total) for k, (total, got) in shares.items()}
        gaps.update({k: w for k, w in CATEGORIES.items() if k not in shares})
        return gaps

    def _archive_category_gap(self, round_index, review, evidence, path):
        """the official category where the champion loses the most official weight (weight x unmet share), with
        its unmet criteria and the showcase frames (what the official judge sees). The case only informs the Evolver;
        criteria it motivates go through the usual guards, validation, probation and promotion."""
        if not evidence.get("build_ok"):
            return None
        gate = self.gate()
        gaps = self._category_gaps(review)
        if gaps is None:
            return None
        statuses = {f.criterion_id: f for f in review.findings}
        shares = category_shares({c.id: getattr(statuses.get(c.id), "status", None) == "pass" for c in gate.criteria}, gate)
        category = max(sorted(gaps), key=lambda k: gaps[k])
        if gaps[category] <= 0:
            return None
        unmet = [statuses[c.id] for c in gate.criteria if criterion_category(c.id) == category
                 and c.id in statuses and statuses[c.id].status != "pass"]
        frames = [f["id"] for f in evidence.get("frames", []) if f["id"].startswith(("showcase-", "codex-"))]
        ids = list(dict.fromkeys([i for f in unmet for i in f.evidence_ids] + frames[:4]))[:8]
        total, got = shares.get(category, (0.0, 0.0))
        summary = (f"Weakest official category: {category} ({CATEGORY_NAMES[category]}, official weight {CATEGORIES[category]}); "
                   + (f"the champion passes {got / total:.0%} of its criteria weight. " if total else "no criterion covers it. ")
                   + ("Unmet: " + "; ".join(f"{f.criterion_id} ({f.status})" for f in unmet) if unmet else "")) [:400]
        key = (_key(evidence), "category_gap", category)
        if key in self._failure_keys:
            self._failure_keys[key]["rounds"] = sorted(set(self._failure_keys[key]["rounds"]) | {round_index})
            self._write_archive()
            return self._failure_keys[key]["id"]
        case = {"id": f"F{len(self.failures) + 1:03d}", "round": round_index, "rounds": [round_index], "side": "incumbent",
                "kind": "category_gap", "criterion_id": None, "category": category, "summary": summary, "evidence_ids": ids,
                "evidence_path": str(path), "project_hash": evidence.get("project_hash"),
                "rubric_version": self.current.version}
        self.failures.append(case)
        self._failure_keys[key] = case
        self._write_archive()
        return case["id"]

    def record_round(self, agents, task, round_index, incumbent, candidate, design, accepted, reason, recheck=None):
        """incumbent/candidate: (evidence path, evidence dict, resolved gate review); recheck: adjudication record."""
        self._prefetch_shadows(agents, task, [incumbent[1], candidate[1]])
        shadows = {side: self.shadow_review(agents, task, value[1]) for side, value in (("incumbent", incumbent), ("candidate", candidate))}
        for side, (path, evidence, review) in (("incumbent", incumbent), ("candidate", candidate)):
            self._archive(round_index, side, path, evidence, review, shadows[side])
            if self.policy["verifiability"]:
                record = recheck or {}
                conflicted = set((record.get("conflicts") or {}).get(side, [])) \
                    | set(((record.get("tiebreak") or {}).get("votes") or {}).get(side, {}))
                self._archive_verifiability(round_index, side, path, evidence, review, conflicted)
        old = {f.criterion_id: f.status for f in incumbent[2].findings}
        new = {f.criterion_id: f.status for f in candidate[2].findings}
        self.outcomes.append({"round": round_index, "rubric_version": self.current.version,
            "targeted_criteria": list(design.criterion_ids) if design else [], "hypothesis": design.hypothesis if design else None,
            "accepted": accepted, "reason": reason,
            "transitions": {c: [old.get(c), new.get(c)] for c in sorted(set(old) | set(new)) if old.get(c) != new.get(c)},
            "regressions": sorted(c for c in old if old[c] == "pass" and new.get(c) == "fail")})
        self.stage.append({"round": round_index, "accepted": accepted, "reason": reason,
            "incumbent_review": incumbent[2], "candidate_review": candidate[2],
            "incumbent_shadow": shadows["incumbent"], "candidate_shadow": shadows["candidate"],
            "incumbent_build_ok": bool(incumbent[1].get("build_ok")), "candidate_build_ok": bool(candidate[1].get("build_ok")),
            "incumbent_path": str(incumbent[0]), "candidate_path": str(candidate[0])})
        from .rubric_validation import REGRESSION_REASONS
        kind = "accepted" if accepted else "regression" if reason in REGRESSION_REASONS else None
        if kind:
            better, worse = (candidate, incumbent) if accepted else (incumbent, candidate)
            self.pairs.append({"id": f"round_{round_index:03d}", "kind": kind, "round": round_index, "reason": reason,
                "better_path": str(better[0]), "worse_path": str(worse[0])})
        self._write_archive()

    def _write_archive(self):
        write_json(self.dir / "failure_archive.json", {"protocol": EVOLUTION_PROTOCOL, "failures": self.failures,
                                                       "repair_outcomes": self.outcomes, "calibration_pairs": self.pairs})

    def _visible_failures(self):
        """Archive cases shown to the Evolver. Without verifiability: the last 40. With it, unknown/conflict cases
        (numerous by nature) are capped at the 2 latest per criterion and 20 overall, so demonstrated defects
        (last 30) are never crowded out."""
        failures = [f for f in self.failures if f["kind"] != "outer_prior"]     # shown separately (view outer_prior)
        if not self.policy["verifiability"]:
            return failures[-40:]
        defects = [f for f in failures if f["kind"] not in VERIFY_KINDS][-30:]
        per, verify = {}, []
        for f in reversed(failures):
            if f["kind"] in VERIFY_KINDS and per.get(f["criterion_id"], 0) < 2 and len(verify) < 20:
                per[f["criterion_id"]] = per.get(f["criterion_id"], 0) + 1
                verify.append(f)
        keep = {f["id"] for f in defects} | {f["id"] for f in verify}
        return [f for f in failures if f["id"] in keep]

    def view(self):
        v = self.current
        return {"protocol": EVOLUTION_PROTOCOL, "version": v.version,
            "criteria": [{**c.model_dump(), "origin": v.records[c.id].origin, "status": v.records[c.id].status} for c in v.criteria],
            "retired": [r.model_dump() for r in v.records.values() if r.status == "retired"],
            "failure_archive": [{k: f[k] for k in ("id", "round", "rounds", "side", "kind", "criterion_id", "summary", "evidence_ids")}
                                for f in self._visible_failures()],
            "repair_outcomes": self.outcomes[-12:],
            "history": [{"version": x.version, "kind": x.kind, "created_round": x.created_round, "decisions": x.decisions} for x in self.versions],
            "rejected_proposals": [p for p in self.proposals if not p["adopted"]][-5:],
            **({"observability": sorted(
                ({"criterion_id": cid, "origin": v.records[cid].origin, **st,
                  "case_ids": [i for i in st["case_ids"] if i in {f["id"] for f in self._visible_failures()}],
                  "unknown_rate": round(st["unknown"] / max(1, st["judged"] + st["unknown"]), 3)}
                 for cid, st in self.observability.items() if cid in v.records and v.records[cid].status == "active"),
                key=lambda x: (-x["unknown_rate"], -x["conflict"]))} if self.policy["verifiability"] else {}),
            **({"outer_prior": [{"case_id": self._prior_cases[c.id]["id"], **c.model_dump()} for c in self._prior_open()]}
               if self.policy["outer_prior"] else {}),
            "constraints": {"max_operations": self.policy["max_operations"],
                "max_adaptive_weight_share": self.policy["max_adaptive_weight_share"],
                **({"quality_focus": True, "max_core_operations": self.policy["max_core_operations"]}
                   if self.policy["quality_focus"] else {}),
                "core": "origin=core criteria come from the task rubric; never removed, replaced or down-weighted"}}

    def _orders(self, pair):
        """under ordering "confirmed" only orders the rubric itself established are checked."""
        return self.policy["ordering"] == "strict" or confirmed_pair(pair["kind"], pair.get("reason"))

    def _ordering(self, version):
        """ordering_violations options: v1 (strict) or (the gate's own margin on the same reviews + tolerance)."""
        return {} if self.policy["ordering"] == "strict" else \
            {"reference": gate_rubric(version), "tolerance": self.policy["ordering_tolerance"]}

    def step(self, agents, task, round_index, champion_evidence, champion_path, champion_review=None):
        out = self.dir / f"stage_{round_index:03d}"
        out.mkdir(parents=True, exist_ok=True)
        result = {"round": round_index, "promoted_findings": {}, "gate_changed": False}
        if self.current.pending:
            result.update(self._promote(agents, task, round_index, champion_evidence, out))
        self.stage = []
        if self.policy["category_gaps"] and champion_review is not None:
            result["category_gap"] = self._archive_category_gap(round_index, champion_review, champion_evidence, champion_path)
        if self.policy["outer_prior"]:
            result["outer_prior"] = self._refresh_prior(round_index, champion_evidence, champion_path, champion_review)
        result["proposal"] = self._propose(agents, task, round_index, champion_evidence, champion_path, out)
        return result

    def _prior_open(self):
        """Prior criteria still worth showing: no criterion of this run (active, probation or retired) has their id or
        is a near-duplicate of them. Retired ones were already tried here, so their duplicates stay hidden too."""
        known = list(self.current.criteria) + [c for v in self.versions for c in v.criteria]
        out = [c for c in self.prior if c.id not in self.current.records and c.id in self._prior_cases
               and not any(similarity(c, k) >= self.policy["duplicate_similarity"] for k in known)]
        # the champion's weakest official categories first (stable: g* order within a category).
        out.sort(key=lambda c: -self._prior_gaps.get(criterion_category(c.id), 0.0))
        return out[:self.policy["outer_prior_max"]]

    def _refresh_prior(self, round_index, champion_evidence, champion_path, champion_review=None):
        """fusion: one archive case per open prior criterion, pointing at the current champion's evidence. An import
        citing it must FAIL on that evidence (the champion lacks what the outer-loop rubric asks for); validation,
        probation and promotion are unchanged."""
        for c in self.prior:
            case = self._prior_cases.get(c.id)
            if case is None:
                case = {"id": f"F{len(self.failures) + 1:03d}", "round": round_index, "rounds": [], "side": "incumbent",
                        "kind": "outer_prior", "criterion_id": None, "prior_criterion_id": c.id,
                        "summary": ("Outer-loop rubric criterion absent from this run's rubric: " + c.description)[:400],
                        "evidence_ids": []}
                self.failures.append(case)
                self._prior_cases[c.id] = case
            case.update(rounds=sorted(set(case["rounds"]) | {round_index}), evidence_path=str(champion_path),
                        project_hash=champion_evidence.get("project_hash"), rubric_version=self.current.version)
        self._prior_gaps = (self._category_gaps(champion_review) or {}) if champion_review is not None else {}
        self._write_archive()
        return [c.id for c in self._prior_open()]

    def _promote(self, agents, task, round_index, champion_evidence, out):
        before = self.current
        promote, rejected, notes, violations = judge_stage(before, self.stage, self.min_gain,
            **({} if self.policy["ordering"] == "strict" else
               {"confirmed_only": True, "tolerance": self.policy["ordering_tolerance"]}))
        after = resolve_groups(before, promote, rejected, round_index, notes)
        self._adopt(after)
        promoted = [cid for cid, rec in after.records.items() if rec.status == "active" and rec.group in promote
                    and before.records[cid].status == "probation"]
        findings = {}
        if promoted:
            shadow = self.shadow.get((before.version, _key(champion_evidence)))
            if shadow is None or not {f.criterion_id for f in shadow.findings} >= set(promoted):
                subset = Rubric(criteria=[c for c in after.criteria if c.id in promoted], probes=after.probes)
                shadow = agents.review(task, subset, champion_evidence)
            findings = {f.criterion_id: f for f in shadow.findings if f.criterion_id in promoted}
        write_json(out / "promotion.json", {"protocol": VALIDATION_PROTOCOL, "from_version": before.version,
            "to_version": after.version, "promoted_groups": sorted(promote), "rejected_groups": sorted(rejected),
            "notes": notes, "ordering_violations": violations, "promoted_criteria": promoted,
            "stage_rounds": [r["round"] for r in self.stage]})
        return {"promoted_findings": findings, "gate_changed": digest(gate_rubric(before).model_dump()) != digest(gate_rubric(after).model_dump()),
                "promotion": {"to_version": after.version, "promoted": sorted(promote), "rejected": sorted(rejected), "notes": notes}}

    def _propose(self, agents, task, round_index, champion_evidence, champion_path, out):
        base = self.current
        delta = agents.evolve_rubric(task, self.view())
        operations, decisions = check_operations(base, delta, {f["id"] for f in self.failures}, self.policy)
        record = {"protocol": VALIDATION_PROTOCOL, "round": round_index, "base_version": base.version,
                  "delta": delta.model_dump(), "operation_decisions": decisions, "adopted": False}
        if not operations:
            record["reason"] = "no_operation_passed_deterministic_guards" if delta.operations else "no_change_proposed"
        else:
            proposal = apply_operations(base, operations, round_index, delta)
            new_groups = sorted(set(proposal.pending) - set(base.pending))
            purposes = self._purposes(proposal, new_groups)
            cases, sources = self._validation_cases(proposal, new_groups, champion_path)
            rubric = review_rubric(proposal)
            # Validation reviews (one per case) and stability repeats on the champion are independent of each
            # other: issue them together. Stage IDs are reserved in the sequential order (cases, then repeats).
            packets = [champion_evidence if case_id == "champion" else load_evidence(path) for case_id, path in cases.items()]
            packets += [champion_evidence] * (self.policy["stability_repeats"] - 1)
            done = independent(journal_of(agents), [("agent.review", lambda evidence=evidence: agents.review(task, rubric, evidence))
                                                    for evidence in packets])
            reviews = {case_id: [review] for case_id, review in zip(cases, done)}
            builds = {c: bool((champion_evidence if c == "champion" else load_evidence(p)).get("build_ok")) for c, p in cases.items()}
            stability = list(reviews["champion"]) + done[len(cases):]
            notes = judge_probation_children(proposal, new_groups, reviews, stability, sources, self.policy, purposes)
            surviving = [g for g in new_groups if g not in notes]
            by_path = {str(p): c for c, p in cases.items()}
            pairs = [{"id": p["id"], "kind": p["kind"],
                      "better_review": reviews[by_path[p["better_path"]]][0], "worse_review": reviews[by_path[p["worse_path"]]][0],
                      "better_build_ok": builds[by_path[p["better_path"]]], "worse_build_ok": builds[by_path[p["worse_path"]]]}
                     for p in self.pairs[-self.policy["max_calibration_pairs"]:]
                     if p["better_path"] in by_path and p["worse_path"] in by_path and self._orders(p)] \
                if self.policy["max_calibration_pairs"] else []
            violations = ordering_violations(prospective_rubric(proposal, set(base.pending) | set(surviving)), pairs,
                                             self.min_gain, **self._ordering(base)) if surviving else []
            record.update(validation_cases={c: str(p) for c, p in cases.items()}, group_notes=notes, group_purposes=purposes,
                          calibration_pairs=[p["id"] for p in pairs], ordering_violations=violations,
                          stability_reviews=len(stability))
            if surviving and not violations:
                kept = [op for index, op in enumerate(operations) if f"v{proposal.version:03d}.op{index}" in surviving]
                adopted = apply_operations(base, kept, round_index, delta)
                pending = {g: ({**info, "purpose": purposes[g]} if g in purposes else info) for g, info in adopted.pending.items()}
                adopted = adopted.model_copy(update={"pending": pending,
                    "decisions": decisions + [{"group": g, "validation": notes.get(g, "passed"),
                                               **({"purpose": purposes[g]} if g in purposes else {})} for g in new_groups]})
                self._adopt(adopted)
                # every adopted group citing an outer_prior case counts as outer-loop informed, whatever its
                # purpose (pure import, observability refinement or defect fix that borrowed g* criteria).
                informed = self._prior_informed(adopted, new_groups)
                self.prior_imports += [{"round": round_index, "group": g, "purpose": purposes.get(g, "defect"),
                    "prior_cases": informed[g], "criteria": sorted(
                    cid for cid, rec in adopted.records.items() if rec.group == g and rec.status == "probation")}
                    for g in sorted(adopted.pending) if g in informed]
                record.update(adopted=True, version=adopted.version, probation_groups=sorted(adopted.pending))
            else:
                record["reason"] = "ordering_violated" if violations else "no_group_passed_review_validation"
        write_json(out / "proposal.json", record)
        self.proposals.append({"round": round_index, "adopted": record["adopted"], "reason": record.get("reason"),
            "operation_decisions": decisions, "group_notes": record.get("group_notes", {}),
            "ordering_violations": record.get("ordering_violations", [])})
        return {k: record.get(k) for k in ("adopted", "reason", "version")}

    def _purposes(self, proposal, groups):
        """Verifiability mode: a group citing only unknown/conflict cases is an observability refinement. A group citing
        only outer_prior cases is an outer-loop import (recorded, validated like any other group)."""
        kinds = {f["id"]: f["kind"] for f in self.failures}
        out = {}
        for g in groups:
            cited = {kinds.get(s) for s in proposal.pending[g].get("source_failure_ids", [])}
            rest = cited - {"outer_prior"}
            if cited and cited <= {"outer_prior"}:
                out[g] = "outer_prior"      # bookkeeping only: judged like any other group (must fail on the champion)
            elif self.policy["verifiability"] and rest and rest <= VERIFY_KINDS:
                out[g] = "observability"    # an outer_prior case cited next to unknown/conflict cases changes nothing
        return out

    def _prior_informed(self, proposal, groups):
        """{group: [outer_prior case ids]} for new groups citing at least one outer_prior case."""
        prior = {f["id"] for f in self.failures if f["kind"] == "outer_prior"}
        out = {}
        for g in groups:
            cases = [s for s in proposal.pending.get(g, {}).get("source_failure_ids", []) if s in prior]
            if cases:
                out[g] = cases
        return out

    def _validation_cases(self, proposal, groups, champion_path):
        """Common evidence for validation: champion, cited-failure evidence, then calibration pairs."""
        limit = self.policy["max_validation_cases"]
        cases = {"champion": str(champion_path)}
        by_id = {f["id"]: f for f in self.failures}
        sources = {}
        def add(path):
            path = str(path)
            for c, p in cases.items():
                if p == path:
                    return c
            if len(cases) >= limit:
                return None
            case_id = f"case{len(cases):02d}"
            cases[case_id] = path
            return case_id
        for group in groups:
            paths = list(dict.fromkeys(by_id[s]["evidence_path"] for s in proposal.pending[group]["source_failure_ids"] if s in by_id))
            sources[group] = [c for c in (add(p) for p in paths[:self.policy["max_source_cases"]]) if c]
        for pair in self.pairs[-self.policy["max_calibration_pairs"]:] if self.policy["max_calibration_pairs"] else []:
            if len(cases) + 2 > limit and not ({pair["better_path"], pair["worse_path"]} <= set(cases.values())):
                continue
            add(pair["better_path"]); add(pair["worse_path"])
        return cases, sources

    def finalize(self, agents, task, base_evidence_path, champion_review, champion_build_ok, initial_score):
        """Scores across rubric versions are not comparable; re-score both ends under the final gate."""
        gate = self.gate()
        summary = self.summary()
        if digest(gate.model_dump()) == digest(self.initial.model_dump()):
            summary["score_comparability"] = {"same_gate_rubric": True}
            return summary
        base = load_evidence(base_evidence_path)
        base_review = agents.review(task, gate, base)
        summary["score_comparability"] = {"same_gate_rubric": False, "initial_version": 0, "final_version": self.current.version,
            "base_under_initial": initial_score, "base_under_final": score(base_review, gate, base["build_ok"]),
            "champion_under_initial": score(champion_review, self.initial, champion_build_ok),
            "champion_under_final": score(champion_review, gate, champion_build_ok),
            "note": "Compare base and champion under the same rubric version; never initial-vs-final across versions."}
        write_json(self.dir / "final_base_review.json", base_review.model_dump())
        return summary

    def summary(self):
        return {"protocol": EVOLUTION_PROTOCOL, "enabled": True, "active_version": self.current.version,
            "versions": [{"version": v.version, "kind": v.kind, "created_round": v.created_round,
                "active": [c for c, r in v.records.items() if r.status == "active"],
                "probation": [c for c, r in v.records.items() if r.status == "probation"],
                "retired": [c for c, r in v.records.items() if r.status == "retired"]} for v in self.versions],
            "proposals": self.proposals, "failure_cases": len(self.failures),
            "archive": str(self.dir / "failure_archive.json"),
            **({"outer_prior": {"candidates": [c.id for c in self.prior], "imports": [
                {**i, "final_status": {cid: self.current.records[cid].status for cid in i["criteria"]
                                       if cid in self.current.records}} for i in self.prior_imports]}}
               if self.policy["outer_prior"] else {})}
