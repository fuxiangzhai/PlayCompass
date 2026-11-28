"""Development selection: bounded blind rechecks and explicit hard requirements."""
from .agents import acceptance, criterion_category, validate_review, evidence_payload
from .execution import require_evaluable
from .schema import Review
from .util import digest, write_json
from .integrity import file_hash
from .stages import independent, journal_of

SELECTION_PROTOCOL = "bounded-review-hard-gates-v3"
PENDING_REASONS = {"diagnostic_evidence_insufficient", "diagnostic_budget_exhausted","regression_unverified", "review_conflict_unresolved",
                   "pairwise_evidence_insufficient", "review_recheck_budget_exhausted"}

def release_gate(review, rubric, build_ok, unresolved=()):
    statuses = {f.criterion_id: f.status for f in review.findings}
    missing = [c.id for c in rubric.criteria if c.hard and
               (statuses.get(c.id) != "pass" or c.id in unresolved)]
    return {"hard_requirements_satisfied": bool(build_ok is True and not missing),
            "unmet_hard_criteria": missing, "unresolved_incumbent_criteria": sorted(unresolved),
            "scope": "build and hard requirements on this review's evidence only; not a human release certification"}

def decision_status(accepted, reason):
    if accepted:
        return "promoted"
    if reason in PENDING_REASONS:
        return "pending"
    if reason in {"previously_passing_criterion_regressed", "new_hard_failure", "build_or_runtime_failed",
                  "failed_discovery"}:
        return "rejected"
    return "retained"

def _findings(review):
    return {f.criterion_id: f for f in review.findings}

def retain_confirmed_review(previous, current, adjudication):
    """Keep definitive findings for an unchanged source across diagnostic rounds."""
    if adjudication.get("pending_reason"):
        return previous.model_copy(deep=True)
    latest=_findings(current)
    findings=[latest[item.criterion_id] if item.status=="insufficient_evidence" else item
              for item in previous.findings]
    return Review(findings=findings,repair_plan=current.repair_plan)

def _merge(original, checked, criteria):
    """An unknown can be resolved; contradictory definitive findings remain unknown."""
    old, new = _findings(original), _findings(checked)
    findings, conflicts = [], []
    for item in original.findings:
        if item.criterion_id not in criteria:
            findings.append(item)
            continue
        check = new[item.criterion_id]
        if item.status == "insufficient_evidence" or item.status == check.status:
            findings.append(check)
        else:
            conflicts.append(item.criterion_id)
            findings.append(item.model_copy(update={"status": "insufficient_evidence",
                "evidence_ids": list(dict.fromkeys(item.evidence_ids + check.evidence_ids)),
                "explanation": "Independent review did not confirm the original finding; unresolved. "
                    + "Original: " + item.explanation + " Recheck: " + check.explanation}))
    return Review(findings=findings, repair_plan=checked.repair_plan), conflicts

def _tiebreak(agents, task, rubric, record, output, originals, merged, checks, evidences, conflicts, identical):
    """Majority of three independent reviews for each conflicting criterion (original, recheck, one more
    blind review on the same frozen evidence). No majority -> the criterion is unknown on that side, and the
    candidate decision continues on the remaining criteria instead of being held pending. Identical
    observations that still get contradictory verdicts make the criterion unknown on both sides."""
    targets = {label: set(conflicts[label]) | (set(identical) if identical else set()) for label in ("incumbent", "candidate")}
    needed = sum(1 for t in targets.values() if t)
    affordable = agents.mock or agents.gateway.calls + needed * (agents.cfg["api"]["retries"] + 1) <= agents.cfg["api"]["max_calls"]
    if not affordable:
        return None
    resolved, no_majority, votes = {}, {"incumbent": [], "candidate": []}, {}
    subsets = {label: rubric.model_copy(update={"criteria": [c for c in rubric.criteria if c.id in targets[label]]})
               for label in ("incumbent", "candidate") if targets[label]}
    # Both third reviews are independent (frozen evidence, fixed subsets): issue them together; stage IDs keep
    # the sequential order (incumbent first), so results and resume are unchanged.
    def third_review(label):
        third = agents.review(task, subsets[label], evidences[label])
        limited = {**evidences[label], "frames": evidences[label].get("frames", []) if agents.mock else agents.frames(evidences[label])}
        return validate_review(third, subsets[label], limited)
    thirds = dict(zip(subsets, independent(journal_of(agents), [
        ("agent.review", lambda label=label: third_review(label)) for label in subsets])))
    for label in ("incumbent", "candidate"):
        if not targets[label]:
            resolved[label] = merged[label]
            continue
        third = thirds[label]
        record["recheck_calls"] += 1
        write_json(output / (label + "_tiebreak_review.json"), third.model_dump())
        original, checked, extra = _findings(originals[label]), _findings(checks[label]), _findings(third)
        findings = []
        for item in merged[label].findings:
            cid = item.criterion_id
            if cid not in targets[label]:
                findings.append(item)
                continue
            ballot = [original[cid], checked[cid], extra[cid]]
            statuses = [f.status for f in ballot]
            winner = next((s for s in statuses if statuses.count(s) >= 2), None)
            votes.setdefault(label, {})[cid] = {"votes": statuses, "resolved": winner or "insufficient_evidence"}
            if winner:
                findings.append(next(f for f in reversed(ballot) if f.status == winner))
            else:
                no_majority[label].append(cid)
                findings.append(item.model_copy(update={"status": "insufficient_evidence",
                    "evidence_ids": list(dict.fromkeys(i for f in ballot for i in f.evidence_ids)),
                    "explanation": "No majority across three independent reviews (" + ", ".join(statuses) + "); treated as unknown."}))
        resolved[label] = Review(findings=findings, repair_plan=merged[label].repair_plan)
    if identical:
        old, new = _findings(resolved["incumbent"]), _findings(resolved["candidate"])
        split = [cid for cid in identical if old[cid].status != new[cid].status]
        for label in ("incumbent", "candidate"):
            side = _findings(resolved[label])
            resolved[label] = Review(findings=[f.model_copy(update={"status": "insufficient_evidence",
                "explanation": "Identical observations received contradictory verdicts; treated as unknown on both sides."})
                if f.criterion_id in split else f for f in resolved[label].findings], repair_plan=resolved[label].repair_plan)
            no_majority[label] = sorted(set(no_majority[label]) | set(split))
    record["tiebreak"] = {"policy": "majority of three blind reviews; no majority -> unknown for that criterion only",
                          "votes": votes, "no_majority": no_majority}
    return resolved["incumbent"], resolved["candidate"], no_majority

def observed_fingerprint(agents, evidence):
    # Compare the entire observable packet, never only overlapping cited screenshots.
    # Ignore replay paths/timing and hidden fixture telemetry; include every visible log.
    frames = agents.frames(evidence)
    payload = evidence_payload(evidence, frames)
    for frame, source in zip(payload["frames"], frames):
        frame["image"] = file_hash(source["image"])
    return digest(payload)

def adjudicate(agents, task, rubric, previous, candidate, previous_evidence, candidate_evidence, output,
               required_criteria=()):
    """At most one fresh review per side, both on their unchanged frozen evidence.
    Rechecks see neither prior verdicts nor old/new labels. API failures propagate.
    Model schema retries remain bounded by the Gateway configuration.
    """
    require_evaluable(previous_evidence)
    require_evaluable(candidate_evidence)
    output.mkdir(parents=True, exist_ok=True)
    old, new = _findings(previous), _findings(candidate)
    changed = [c.id for c in rubric.criteria
               if old[c.id].status != new[c.id].status or c.id in required_criteria]
    record = {"protocol": SELECTION_PROTOCOL, "criterion_ids": changed,
        "original_incumbent": previous.model_dump(), "original_candidate": candidate.model_dump(),
        "evidence": {"incumbent": previous_evidence.get("integrity"),
                     "candidate": candidate_evidence.get("integrity")},
        "policy": "one blind recheck per side; unresolved conflicts retain incumbent",
        "recheck_calls": 0, "conflicts": {}, "pending_reason": None}
    def enough_budget():
        check=lambda:agents.mock or agents.gateway.calls + 2 * (agents.cfg["api"]["retries"] + 1) <= agents.cfg["api"]["max_calls"]
        journal=getattr(agents,"journal",None)
        if journal is None:return check()
        stage="recheck-budget."+digest(str(output.relative_to(journal.run)))[:20]
        return journal.call(stage,{"criteria":changed,"previous":previous.model_dump(),"candidate":candidate.model_dump(),
                                  "evidence":record["evidence"]},check)
    # Build failures are authoritative host outcomes, not conflicting model judgments.
    if not changed or not previous_evidence["build_ok"] or not candidate_evidence["build_ok"]:
        record["state"] = "not_needed" if not changed else "host_build_outcome"
        resolved_old, resolved_new = previous, candidate
    elif not enough_budget():
        record.update(state="budget_exhausted", pending_reason="review_recheck_budget_exhausted")
        resolved_old, resolved_new = previous, candidate
    else:
        subset = rubric.model_copy(update={"criteria": [c for c in rubric.criteria if c.id in changed]})
        checks = {}
        record["observable_packets"] = {
            "incumbent": observed_fingerprint(agents, previous_evidence),
            "candidate": observed_fingerprint(agents, candidate_evidence)}
        # Persist each response immediately so a failed second call never erases the first.
        write_json(output/"recheck.json", {**record, "state": "running"})
        sides = (("incumbent", previous_evidence), ("candidate", candidate_evidence))
        # The two blind rechecks are independent: issue them together (stage IDs keep incumbent-then-candidate order).
        def recheck(label, evidence):
            checked = agents.review(task, subset, evidence)
            limited = {**evidence, "frames": evidence.get("frames", []) if agents.mock else agents.frames(evidence)}
            validate_review(checked, subset, limited)
            write_json(output/(label+"_review.json"), checked.model_dump())  # kept even if the sibling fails
            return checked, limited
        fresh = independent(journal_of(agents), [("agent.review", lambda label=label, evidence=evidence: recheck(label, evidence))
                                                 for label, evidence in sides])
        for (label, evidence), (checked, limited) in zip(sides, fresh):
            checks[label] = checked
            record["recheck_calls"] += 1
            record[label+"_packet"] = {"criterion_ids": changed,
                "frame_ids": [f["id"] for f in limited["frames"]],
                "evidence_digest": evidence.get("integrity", {}).get("digest")}
            write_json(output/"recheck.json", {**record, "state": "running"})
        resolved_old, conflicts_old = _merge(previous, checks["incumbent"], changed)
        resolved_new, conflicts_new = _merge(candidate, checks["candidate"], changed)
        record["conflicts"] = {"incumbent": conflicts_old, "candidate": conflicts_new}
        identical_conflict = (record["observable_packets"]["incumbent"] == record["observable_packets"]["candidate"]
            and any(_findings(resolved_old)[cid].status != _findings(resolved_new)[cid].status for cid in changed))
        record["identical_observations_conflict"] = identical_conflict
        record["state"] = "unresolved" if conflicts_old or conflicts_new or identical_conflict else "confirmed"
        if record["state"] == "unresolved" and agents.cfg.get("selection", {}).get("conflict_tiebreak"):
            identical = [cid for cid in changed if _findings(resolved_old)[cid].status != _findings(resolved_new)[cid].status] \
                if identical_conflict else []
            outcome = _tiebreak(agents, task, rubric, record, output,
                {"incumbent": previous, "candidate": candidate}, {"incumbent": resolved_old, "candidate": resolved_new},
                checks, {"incumbent": previous_evidence, "candidate": candidate_evidence},
                {"incumbent": conflicts_old, "candidate": conflicts_new}, identical)
            if outcome is not None:
                resolved_old, resolved_new, no_majority = outcome
                # Remaining unknowns flow into the controller's unresolved set; the decision is not held.
                record.update(state="confirmed", resolution="majority_vote", conflicts=no_majority,
                              identical_observations_conflict=False)
        if record["state"] == "unresolved":
            record["pending_reason"] = "review_conflict_unresolved"
    record.update(resolved_incumbent=resolved_old.model_dump(), resolved_candidate=resolved_new.model_dump())
    write_json(output/"recheck.json", record)
    return resolved_old, resolved_new, record

# Non-inferiority selection (opt-in: selection.non_inferiority). Verified harm still rejects outright; what the
# frozen evidence cannot settle goes to the blind two-order A/B instead of being held pending forever.
NON_INFERIOR_REASON = "non_inferior_with_two_order_preference"
NON_INFERIOR_ELIGIBLE = {"no_verified_gain", "diagnostic_evidence_insufficient", "review_conflict_unresolved",
                         "regression_unverified"}

def non_inferior_eligible(reason, previous, candidate, rubric):
    """True when the candidate has no verified harm and only unsettled evidence keeps it from promotion.
    A hard criterion that passed before and is now unobservable stays pending (no A/B override)."""
    if reason not in NON_INFERIOR_ELIGIBLE:
        return False
    if reason == "regression_unverified":
        old = {f.criterion_id: f.status for f in previous.findings}
        new = {f.criterion_id: f.status for f in candidate.findings}
        if any(c.hard and old.get(c.id) == "pass" and new.get(c.id) == "insufficient_evidence" for c in rubric.criteria):
            return False
    return True

def non_inferior_outcome(prior_reason, pair_accept, pair_reason):
    """Final (accept, reason) for a non-inferiority-eligible round after its A/B comparison."""
    if pair_accept:
        return True, NON_INFERIOR_REASON
    if pair_reason == "no_pairwise_preference":
        # The blind comparison saw no advantage: keep the incumbent; this is a decision, not missing evidence.
        return False, "no_pairwise_preference"
    return False, pair_reason if pair_reason in PENDING_REASONS else prior_reason

# Opt-in (selection.rubric_gain_breaks_ties): a verified rubric gain without regression is promoted when the blind
# two-order comparison is a tie in BOTH orders. A conflict between the orders, a preference for the incumbent or
# insufficient pairwise evidence still keeps the incumbent.
TIE_REASON = "verified_gain_pairwise_tie"

def pairwise_tie(records):
    return len(records) == 2 and all(r.get("evidence_valid") and r["review"]["winner"] == "tie"
                                     and r.get("preferred_version") is None for r in records)

# limited relaxation (opt-in: selection.relaxed_acceptance). A counterfactual on development runs (official scores of
# rejected candidates) found A/B "evidence insufficient" rejections were 3 better / 0 worse and conflicts slightly positive, while
# "no pairwise preference" was neutral. After the A/B, a still-rejected candidate is promoted when the blind comparison
# does not lean to the incumbent and nothing hard or CORE regressed: on every round for pairwise_evidence_insufficient
# and review_conflict_unresolved; on expansion rounds also for a tie (not worse).
RELAXED_REASONS = {"pairwise_evidence_insufficient": "relaxed_pairwise_evidence_insufficient",
                   "review_conflict_unresolved": "relaxed_review_conflict"}
EXPANSION_REASON = "expansion_not_worse"

def relaxation_guard(previous, candidate, rubric, build_ok):
    """No hard or CORE regression: every hard or CORE criterion that passed still passes, and no hard criterion fails."""
    if build_ok is not True:
        return False
    old = {f.criterion_id: f.status for f in previous.findings}
    new = {f.criterion_id: f.status for f in candidate.findings}
    for c in rubric.criteria:
        guarded = c.hard or criterion_category(c.id) == "CORE"
        if guarded and old.get(c.id) == "pass" and new.get(c.id) != "pass":
            return False
        if c.hard and new.get(c.id) == "fail":
            return False
    return True

def leans_incumbent(records, candidate_hash, incumbent_hash):
    """More valid orders prefer the incumbent than the candidate (a tie or missing evidence prefers neither)."""
    valid = [r.get("preferred_version") for r in records if r.get("evidence_valid")]
    return valid.count(incumbent_hash) > valid.count(candidate_hash)

def relaxed_max_round(cfg):
    """"""
    value = cfg.get("selection", {}).get("relaxed_max_round")
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("selection.relaxed_max_round must be a positive integer or null")
    return value

def relaxed_outcome(accept, reason, records, candidate_hash, incumbent_hash, previous, candidate, rubric, build_ok,
                    expansion, allowed=True):
    """Final (accept, reason) after the A/B under only ever turns a rejection into a promotion. allowed=False
    relaxes nothing (a round after selection.relaxed_max_round)."""
    if accept or not allowed or not records or candidate_hash == incumbent_hash:
        return accept, reason
    if leans_incumbent(records, candidate_hash, incumbent_hash) or not relaxation_guard(previous, candidate, rubric, build_ok):
        return accept, reason
    if reason in RELAXED_REASONS:
        return True, RELAXED_REASONS[reason]
    if expansion and reason in ("no_pairwise_preference", "no_verified_gain"):
        return True, EXPANSION_REASON
    return accept, reason

# Selection modes (opt-in: selection.mode; default "standard" = the rules above, unchanged). On development runs,
# rejected candidates were on average no worse officially than accepted ones, and Codex edits were rarely harmful.
# "lenient" reverses the burden of proof: a candidate that builds and changed is promoted unless the resolved reviews
# confirm a regression (a passing criterion now fails, or a new hard failure). "accept_all" promotes every changed
# candidate that builds. Both rewrite only the final decision; reviews, rechecks and evidence are unchanged.
SELECTION_MODES = ("standard", "lenient", "accept_all")
LENIENT_REJECT = {"build_or_runtime_failed", "previously_passing_criterion_regressed", "new_hard_failure",
                  "unchanged_content", "failed_discovery"}

def selection_mode(cfg):
    mode = cfg.get("selection", {}).get("mode", "standard")
    if mode not in SELECTION_MODES:
        raise ValueError(f"selection.mode must be one of {SELECTION_MODES}")
    return mode


# Lean review. With accept_all, every round promotes the candidate that builds, so the blind rechecks, tiebreaks and
# the evidence agent's acquisition decide nothing; in development runs they were 6-8 of the ~10 reviewer calls per
# round plus every evidence_codex session. lean skips them: the candidate's raw review is its resolved review (and the
# next champion review). It needs accept_all and paired false.
LEAN_STATE = "skipped_lean"

def lean_gate(cfg):
    value = cfg.get("selection", {}).get("lean", False)
    if type(value) is not bool:
        raise ValueError("selection.lean must be true or false")
    if value and (selection_mode(cfg) != "accept_all" or cfg.get("selection", {}).get("paired", True)):
        raise ValueError("selection.lean needs selection.mode accept_all and selection.paired false (the gate decides "
                         "nothing only there)")
    return value

def skipped_recheck(output, previous, candidate):
    """The recheck record of a lean round: no recheck was run; the raw reviews stand."""
    output.mkdir(parents=True, exist_ok=True)
    record = {"protocol": SELECTION_PROTOCOL, "criterion_ids": [], "state": LEAN_STATE, "conflicts": {},
              "pending_reason": None, "recheck_calls": 0,
              "policy": "Lean review keeps the original verdicts and retains valid changed candidates",
              "original_incumbent": previous.model_dump(), "original_candidate": candidate.model_dump(),
              "resolved_incumbent": previous.model_dump(), "resolved_candidate": candidate.model_dump()}
    write_json(output / "recheck.json", record)
    return record

def mode_outcome(mode, accept, reason, previous, candidate, rubric, build_ok, min_gain, candidate_hash, incumbent_hash):
    """Final (accept, reason) under selection.mode; standard returns the decision unchanged and a promotion stays one."""
    if mode == "standard" or accept:
        return accept, reason
    if build_ok is not True:
        return False, "build_or_runtime_failed"
    if candidate_hash == incumbent_hash:
        return False, "unchanged_content"
    if mode == "accept_all":
        return True, "accept_all_" + reason
    if reason in LENIENT_REJECT:
        return False, reason
    # Pending reasons (conflict, insufficient evidence) were decided before the regression check: run it on the
    # resolved reviews, where conflicting verdicts are already unknown and so never count as a confirmed regression.
    _, why = acceptance(previous, candidate, rubric, build_ok, min_gain)
    if why in LENIENT_REJECT:
        return False, why
    return True, "lenient_" + reason

def select_development(previous, candidate, rubric, build_ok, min_gain, adjudication):
    # Host failure takes priority over any pending model conflict.
    if not build_ok:
        return acceptance(previous, candidate, rubric, build_ok, min_gain)
    if adjudication.get("pending_reason"):
        return False, adjudication["pending_reason"]
    return acceptance(previous, candidate, rubric, build_ok, min_gain)

def pair_outcome(records, candidate_hash, incumbent_hash):
    """Both orders already are the bounded independent conflict check; never reroll."""
    from .paired import promotion_gate
    if candidate_hash == incumbent_hash:
        return False, "unchanged_content"
    if len(records) != 2 or not all(r.get("evidence_valid") for r in records):
        return False, "pairwise_evidence_insufficient"
    reviews = [r["review"]["winner"] for r in records]
    winners = [r["preferred_version"] for r in records]
    if "insufficient_evidence" in reviews:
        return False, "pairwise_evidence_insufficient"
    if len(set(winners)) > 1:
        return False, "review_conflict_unresolved"
    if promotion_gate(candidate_hash, incumbent_hash, records)["promoted"]:
        return True, "verified_gain_without_regression_and_two_order_preference"
    return False, "no_pairwise_preference"
