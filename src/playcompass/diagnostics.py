"""Active diagnosis on frozen, symmetric supplemental probes (development only)."""
from copy import deepcopy
from .agents import validate_review
from .execution import require_evaluable, validate_probes
from .integrity import evidence_digest, project_hash, seal
from .probes import trace_key
from .schema import Probe, Review
from .selection import adjudicate, _merge
from .stages import independent, journal_of
from .util import digest, write_json

DIAGNOSTIC_PROTOCOL="symmetric-active-evidence-v5"
DEFAULT_DIAGNOSTICS={"enabled":True,"max_probes_per_round":2,"max_total_probes":4}
PROBATION_PROBE_PREFIX="pre-prob-"   # probe IDs written by pre_edit_diagnose(..., tag="probation")

def probation_split(supplemental):
    """(gate probes, probation probes) of the supplemental suite, told apart by the probation probe-ID prefix."""
    return ([p for p in supplemental if not p.id.startswith(PROBATION_PROBE_PREFIX)],
            [p for p in supplemental if p.id.startswith(PROBATION_PROBE_PREFIX)])

def probation_policy(diagnostic_policy_value, probes):
    """Own budget for probation diagnosis (rubric_evolution.probation_probes > 0)."""
    return {"enabled":diagnostic_policy_value["enabled"],"max_probes_per_round":min(2,probes),"max_total_probes":probes}

def diagnostic_policy(cfg):
    value={**DEFAULT_DIAGNOSTICS,**cfg.get("diagnostics",{})}
    if type(value["enabled"]) is not bool:raise ValueError("diagnostics.enabled must be boolean")
    for key in ("max_probes_per_round","max_total_probes"):
        if type(value[key]) is not int or not 1<=value[key]<=4:
            raise ValueError("Diagnostic probe budgets must be integers in 1..4")
    return value

def combine(first,second,path):
    require_evaluable(first);require_evaluable(second)
    if first.get("project_hash")!=second.get("project_hash"):
        raise ValueError("Cannot combine observations of different source versions")
    out=deepcopy(first);out.pop("integrity",None)
    out["probes"]+=second["probes"];out["frames"]+=second["frames"]
    if len({p["probe_id"] for p in out["probes"]})!=len(out["probes"]):
        raise ValueError("Supplemental probes must have unique IDs")
    if len({f["id"] for f in out["frames"]})!=len(out["frames"]):
        raise ValueError("Supplemental frame IDs must be unique")
    out["build_ok"]=first["build_ok"] and second["build_ok"]
    out["status"]=first.get("status","ok") if not first["build_ok"] else second.get("status","ok")
    out["evaluation_valid"]=True
    out["supplemental_protocol"]=DIAGNOSTIC_PROTOCOL
    out["source_evidence_digests"]=[evidence_digest(first),evidence_digest(second)]
    seal(out,path)
    return out

def active_diagnose(journal,agents,task,rubric,old_review,new_review,old_evidence,new_evidence,
                    old_project,new_project,anchors,supplemental,round_index,output,policy,evaluate,
                    original_recheck, *, raw_old=None, raw_new=None):
    output.mkdir(parents=True,exist_ok=True)
    targets=sorted({f.criterion_id for r in (old_review,new_review) for f in r.findings
                    if f.status=="insufficient_evidence"} |
                   set(original_recheck.get("criterion_ids",[]) if original_recheck.get("pending_reason") else []))
    record={"protocol":DIAGNOSTIC_PROTOCOL,"criterion_ids":targets,"round":round_index,
            "state":"not_needed","new_probes":[],"source_hashes":{"incumbent":project_hash(old_project),
                                                               "candidate":project_hash(new_project)},
            "original_incumbent":old_review.model_dump(),"original_candidate":new_review.model_dump()}
    def finish(state):
        record["state"]=state
        write_json(output/"diagnostic.json",record)
        return old_review,new_review,old_evidence,new_evidence,[],original_recheck,record
    if not targets or not policy["enabled"]:return finish("disabled" if targets else "not_needed")
    if not old_evidence["build_ok"] or not new_evidence["build_ok"]:return finish("host_build_outcome")
    budget=min(policy["max_probes_per_round"],policy["max_total_probes"]-len(supplemental),
               agents.cfg["runtime"]["max_probes"])
    if budget<=0:return finish("probe_budget_exhausted")
    # Persist this decision so a partial resume does not charge reserved work a second time.
    needed=(5+(2 if agents.cfg.get("selection",{}).get("paired",True) else 0))*(agents.cfg["api"]["retries"]+1)
    enough=journal.call(f"diagnostic.{round_index:03d}.budget",
        {"targets":targets,"budget":budget,"source_hashes":record["source_hashes"]},
        lambda:agents.mock or agents.gateway.calls+needed<=agents.cfg["api"]["max_calls"])
    record["reserved_max_api_attempts"]=needed
    if not enough:return finish("api_budget_exhausted")
    from .runtime import project_scenarios
    shared=None
    if agents.cfg.get("scenarios",{}).get("enabled"):
        # Supplemental probes replay on both versions: only scenarios both declare are usable.
        new_ids={s["id"] for s in project_scenarios(new_project)}
        shared=[s for s in project_scenarios(old_project) if s["id"] in new_ids] or None
    plan=agents.diagnose(task,rubric,old_evidence,new_evidence,targets,anchors+supplemental,budget,
                         **({"scenarios":shared} if shared else {}))
    write_json(output/"proposed_plan.json",plan.model_dump())
    if len(plan.probes)>budget:raise ValueError("Diagnostic planner exceeded budget")
    seen={trace_key(p) for p in anchors+supplemental};selected=[];allocation=[]
    for proposed in plan.probes:
        if not set(proposed.criterion_ids)<=set(targets):
            raise ValueError("Diagnostic plan referenced unrelated criteria")
        probe=Probe.model_validate(proposed.model_dump(exclude={"criterion_ids","expected_observation"}))
        validate_probes([probe],agents.cfg["runtime"])
        key=trace_key(probe);reason="duplicate_trace" if key in seen else "selected"
        if reason=="selected":
            probe=probe.model_copy(update={"id":f"diag-r{round_index:03d}-p{len(selected):02d}"})
            selected.append(probe);seen.add(key)
        allocation.append({"proposed":proposed.model_dump(),"reason":reason,"trace_hash":key,
                           "selected_id":probe.id if reason=="selected" else None})
    record["allocation"]=allocation
    record["new_probes"]=[p.model_dump() for p in selected]
    record["suite_hash"]=digest(record["new_probes"])
    write_json(output/"frozen_plan.json",{"source_hashes":record["source_hashes"],
               "suite_hash":record["suite_hash"],"probes":record["new_probes"]})
    if not selected:return finish("no_novel_probe")
    # Both sides always get the same frozen inputs. No single-side result can select a version.
    record["state"]="collecting";write_json(output/"diagnostic.json",record)
    observed=[]
    for label,project in (("incumbent",old_project),("candidate",new_project)):
        value=evaluate(f"diagnostic.{round_index:03d}.{label}",project,selected,output/label)
        record[label+"_evidence"]=str(output/label/"evidence.json")
        record[label+"_digest"]=evidence_digest(value)
        write_json(output/"diagnostic.json",record)
        observed.append(value)
    for value in observed:
        traces=[p["input_trace"] for p in value["probes"] if "input_trace" in p]
        if value["build_ok"] and len(traces)!=len(selected):raise ValueError("Incomplete diagnostic input trace")
    if ([p.get("input_trace") for p in observed[0]["probes"]] !=
        [p.get("input_trace") for p in observed[1]["probes"]]) and all(e["build_ok"] for e in observed):
        raise ValueError("Diagnostic replay input traces were not symmetric")
    merged_old=combine(old_evidence,observed[0],output/"merged_incumbent.json")
    merged_new=combine(new_evidence,observed[1],output/"merged_candidate.json")
    resolved_old,resolved_new,recheck=reresolve(agents,task,rubric,targets,old_review,new_review,merged_old,merged_new,
                                               output,raw_old=raw_old,raw_new=raw_new)
    record.update(state="collected",recheck=recheck,resolved_incumbent=resolved_old.model_dump(),
                  resolved_candidate=resolved_new.model_dump(),
                  effective_incumbent=str(output/"merged_incumbent.json"),
                  effective_candidate=str(output/"merged_candidate.json"))
    write_json(output/"diagnostic.json",record)
    return resolved_old,resolved_new,merged_old,merged_new,selected,recheck,record


def _keep_definitive(before,after,criteria):
    """after, except that a criterion definitive (pass/fail) in before and insufficient_evidence in after keeps its
    earlier finding: extra observations that settle nothing are not evidence against a settled verdict."""
    earlier={f.criterion_id:f for f in before.findings}
    findings=[earlier[f.criterion_id] if f.criterion_id in criteria and f.status=="insufficient_evidence"
              and earlier.get(f.criterion_id) is not None and earlier[f.criterion_id].status!="insufficient_evidence"
              else f for f in after.findings]
    return after.model_copy(update={"findings":findings})


def _contradictions(original,checked,criteria):
    """selection._merge restricted to opposite definitive verdicts: a check that is still insufficient_evidence leaves
    the criterion undecided without marking a conflict (it contradicts nothing)."""
    undecided={f.criterion_id for f in checked.findings if f.status=="insufficient_evidence"}
    merged,conflicts=_merge(original,checked,set(criteria)-undecided)
    current={f.criterion_id:f for f in checked.findings}
    findings=[current[f.criterion_id] if f.criterion_id in undecided and f.criterion_id in criteria else f
              for f in merged.findings]
    return merged.model_copy(update={"findings":findings}),conflicts


def reresolve(agents,task,rubric,targets,old_review,new_review,merged_old,merged_new,output,*,raw_old=None,raw_new=None):
    """Fresh reviews of both merged packets on the targets only (other criteria keep their verdicts), adjudication of the
    targets and of every changed verdict, and the no-erasure merge with the earlier definitive findings (a settled
    verdict survives an insufficient re-review; ): (resolved_old, resolved_new, recheck). Shared by the probe
    planner (active_diagnose) and the evidence agent."""
    fresh=[]
    sides=(("incumbent",merged_old,old_review),("candidate",merged_new,new_review))
    # The fresh reviews judge only the targets (the criteria still undecided);
    # every other criterion keeps its verdict. Whole-rubric re-reviews on a packet whose image budget the new frames share
    # flipped settled criteria to insufficient_evidence and lost more verdicts than the new evidence decided.
    subset=rubric.model_copy(update={"criteria":[c for c in rubric.criteria if c.id in set(targets)]})
    # Independent fresh reviews of the two merged packets: issued together, stage IDs in sequential order.
    def fresh_review(evidence,before):
        if not subset.criteria:
            return before
        review=agents.review(task,subset,evidence)
        review=validate_review(review,subset,{**evidence,"frames":evidence["frames"] if agents.mock else agents.frames(evidence)})
        judged={f.criterion_id:f for f in review.findings}
        return Review(findings=[judged.get(f.criterion_id,f) for f in before.findings],repair_plan=review.repair_plan,
                      unmapped_issues=review.unmapped_issues)
    reviews=independent(journal_of(agents),[("agent.review",lambda evidence=evidence,before=before:fresh_review(evidence,before))
                                            for _,evidence,before in sides])
    for (label,evidence,_),review in zip(sides,reviews):
        write_json(output/(label+"_review.json"),review.model_dump());fresh.append(review)
    required=set(targets)
    for before,after in zip((old_review,new_review),fresh):
        previous={f.criterion_id:f.status for f in before.findings}
        required.update(f.criterion_id for f in after.findings if previous[f.criterion_id]!=f.status)
    resolved_old,resolved_new,recheck=adjudicate(agents,task,rubric,*fresh,merged_old,merged_new,
                                                output/"recheck",required_criteria=required)
    # Existing definitive evidence cannot disappear just because extra observations were collected : a verdict
    # that was pass/fail before stays when the new evidence leaves it insufficient; only an opposite verdict conflicts.
    known={c.id for c in rubric.criteria}
    resolved_old=_keep_definitive(old_review,resolved_old,known)
    resolved_new=_keep_definitive(new_review,resolved_new,known)
    resolved_old,conflict_old=_contradictions(raw_old or old_review,resolved_old,known)
    resolved_new,conflict_new=_contradictions(raw_new or new_review,resolved_new,known)
    if conflict_old or conflict_new:
        recheck=deepcopy(recheck)
        recheck.update(state="unresolved",pending_reason="review_conflict_unresolved")
        for label,conflicts in (("incumbent",conflict_old),("candidate",conflict_new)):
            recheck.setdefault("conflicts",{}).setdefault(label,[])
            recheck["conflicts"][label]=sorted(set(recheck["conflicts"][label])|set(conflicts))
    recheck.update(resolved_incumbent=resolved_old.model_dump(),resolved_candidate=resolved_new.model_dump())
    return resolved_old,resolved_new,recheck


def pre_edit_diagnose(journal, agents, task, rubric, review, evidence, project, anchors,
                      supplemental, round_index, output, policy, evaluate, required_criteria=(), tag=""):
    """Resolve unknowns on the incumbent before authorizing a code-edit stage.
    tag (e.g. "probation") namespaces stage names and probe IDs for a second diagnosis in the same round."""
    stage = "preedit" + ("." + tag if tag else "")
    prefix = "pre" + ("-" + tag[:4] if tag else "")
    output.mkdir(parents=True, exist_ok=True)
    targets = sorted({f.criterion_id for f in review.findings if f.status == "insufficient_evidence"} | set(required_criteria))
    record = {"protocol":DIAGNOSTIC_PROTOCOL, "phase":"before_edit", "criterion_ids":targets,
              "source_hash":project_hash(project), "new_probes":[], "conflicts":[]}
    def finish(state, resolved=review, observed=evidence, selected=None):
        record.update(state=state, resolved_review=resolved.model_dump())
        write_json(output/"diagnostic.json",record)
        return resolved, observed, selected or [], record
    if not targets or not evidence["build_ok"]:
        return finish("not_needed" if not targets else "host_build_outcome")
    if not policy["enabled"]:
        return finish("disabled")
    budget = min(policy["max_probes_per_round"],policy["max_total_probes"]-len(supplemental),
                 agents.cfg["runtime"]["max_probes"])
    if budget <= 0:
        return finish("probe_budget_exhausted")
    needed = 3 * (agents.cfg["api"]["retries"] + 1)
    enough = journal.call(f"{stage}.{round_index:03d}.budget",
        {"targets":targets,"budget":budget,"source_hash":record["source_hash"]},
        lambda: agents.mock or agents.gateway.calls+needed <= agents.cfg["api"]["max_calls"])
    if not enough:
        return finish("api_budget_exhausted")
    # Both anonymous packets describe the same incumbent. No candidate exists yet.
    from .runtime import project_scenarios
    declared = project_scenarios(project) if agents.cfg.get("scenarios",{}).get("enabled") else []
    plan = agents.diagnose(task,rubric,evidence,evidence,targets,anchors+supplemental,budget,
                           **({"scenarios":declared} if declared else {}))
    write_json(output/"proposed_plan.json",plan.model_dump())
    if len(plan.probes) > budget:
        raise ValueError("Pre-edit diagnostic plan exceeds probe budget")
    seen = {trace_key(p) for p in anchors+supplemental}
    selected, allocation = [], []
    for proposal in plan.probes:
        if not set(proposal.criterion_ids) <= set(targets):
            raise ValueError("Pre-edit diagnosis referenced unrelated criteria")
        probe = Probe.model_validate(proposal.model_dump(exclude={"criterion_ids","expected_observation"}))
        validate_probes([probe],agents.cfg["runtime"])
        key = trace_key(probe)
        novel = key not in seen
        if novel:
            probe = probe.model_copy(update={"id":f"{prefix}-r{round_index:03d}-p{len(selected):02d}"})
            selected.append(probe); seen.add(key)
        allocation.append({"proposal":proposal.model_dump(),"trace_hash":key,
                           "reason":"selected" if novel else "duplicate_trace"})
    record.update(allocation=allocation,new_probes=[p.model_dump() for p in selected])
    write_json(output/"frozen_plan.json",{"source_hash":record["source_hash"],"probes":record["new_probes"],
                                         "suite_hash":digest(record["new_probes"])})
    if not selected:
        return finish("no_novel_probe")
    observed = evaluate(f"{stage}.{round_index:03d}.incumbent",project,selected,output/"incumbent")
    merged = combine(evidence,observed,output/"merged_incumbent.json")
    # Two independent reviews of the same packet (fresh, check): issued together, stage IDs in sequential order.
    fresh, checked = independent(journal_of(agents), [("agent.review", lambda: agents.review(task,rubric,merged)),
                                                      ("agent.review", lambda: agents.review(task,rubric,merged))])
    for name, value in (("fresh_review",fresh),("check_review",checked)):
        validate_review(value,rubric,{**merged,"frames":merged["frames"] if agents.mock else agents.frames(merged)})
        write_json(output/(name+".json"),value.model_dump())
    known = {c.id for c in rubric.criteria}
    resolved, conflicts = _merge(fresh,checked,known)
    resolved, existing_conflicts = _merge(review,resolved,known)
    record["conflicts"] = sorted(set(conflicts)|set(existing_conflicts))
    record["effective_evidence"] = str(output/"merged_incumbent.json")
    return finish("collected",resolved,merged,selected)


def developer_handoff(anchor, discovery, review, output, max_images, visual=True):
    """Keep actual discovery pixels and exact cited frames in the developer packet."""
    from .agents import select_frames
    merged = combine(anchor,discovery,output/"evidence.json")
    ids = {f["id"] for f in discovery["frames"]}
    cited = list(dict.fromkeys(fid for finding in review["findings"] for fid in finding["evidence_ids"] if fid in ids))
    if len(cited) > max_images:
        raise ValueError("Discovery citations exceed developer image budget; cannot silently omit evidence")
    # Include visual coverage even when the reviewer found no definitive claim.
    fallback = [f["id"] for f in select_frames(discovery,min(max_images,max(2,max_images//2)))]
    merged["priority_frame_ids"] = list(dict.fromkeys(cited + fallback))[:max_images]
    seal(merged,output/"evidence.json")
    chosen = select_frames(merged,max_images) if visual else []
    write_json(output/"receipt.json",{"visual_enabled":visual,"source_evidence_digests":merged["source_evidence_digests"],
        "discovery_citations":cited,"image_ids":[f["id"] for f in chosen],
        "discovery_image_ids":[f["id"] for f in chosen if f["id"] in ids],
        "evidence_digest":evidence_digest(merged)})
    return merged
