"""Bounded, journaled Player-only repair. Paired sources always share the repaired suite."""
from copy import deepcopy
from pathlib import Path
from .execution import EvaluationError
from .integrity import load_evidence, project_hash, seal
from .native_player import freeze_policy, native_runtime
from .recovery import evaluate_stage
from .util import read_json, write_json

REPAIR_PROTOCOL = "bounded-symmetric-player-repair-v7"

def failure_payload(evidence):
    if evidence.get("status") != "player_error":
        raise ValueError("Only player_error may trigger policy repair")
    return {"status":"player_error", "error":str(evidence.get("error",""))[:4000],
            "probes":[{"id":p["probe_id"],"status":p.get("status"),
                       "logs":{k:str(v)[-12000:] for k,v in p.get("logs",{}).items()},
                       "player":{k:v for k,v in (p.get("player") or {}).items() if k != "decisions"},
                       "last_decisions":(p.get("player") or {}).get("decisions",[])[-3:]} for p in evidence.get("probes",[])
                      if p.get("status")=="player_error"]}

def repair_group(journal, name, projects, suite, failed, settings, runtime, retry,
                 evaluator, agents, task, rubric, output):
    """Return only after all source versions evaluate under the same policy, or raise.

    The global run reservation is durable before API/engine work. Failed attempts and
    source hashes remain immutable; neither timeout nor game failure is a repair trigger.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    hashes={label:project_hash(Path(p)) for label,p in projects.items()}
    failures={label:failure_payload(ev) for label,ev in failed.items()}
    record={"protocol":REPAIR_PROTOCOL,"source_hashes":hashes,"initial_suite_hash":suite["suite_hash"],
            "attempts":[],"status":"running"}
    budget_path=journal.run/"player_repair_budget.json"
    def save(status):
        record["status"]=status;write_json(output/"repair.json",record)
    for index in range(settings["max_repairs"]):
        stage=f"player.repair.{name}.{index+1:03d}"
        folder=output/f"attempt_{index+1:03d}"
        seconds=len(projects)*len(suite["episodes"])*runtime["timeout_s"]*retry["max_attempts"]
        api_attempts=agents.cfg["api"]["retries"]+1
        def reserve():
            budget=read_json(budget_path) if budget_path.exists() else {"reservations":{}}
            slots=budget["reservations"]
            # Idempotent even if interrupted after budget write but before journal completion.
            if stage in slots:return slots[stage]
            reason=None
            if len(slots)>=settings["max_repairs"]:reason="repair_count_exhausted"
            elif sum(v["reserved_seconds"] for v in slots.values())+seconds>settings["max_repair_seconds"]:
                reason="repair_engine_budget_exhausted"
            elif not agents.mock and agents.gateway.calls+api_attempts>agents.cfg["api"]["max_calls"]:
                reason="repair_api_budget_exhausted"
            if reason:return {"allowed":False,"reason":reason}
            value={"allowed":True,"reserved_seconds":seconds,"max_api_attempts":api_attempts}
            slots[stage]=value;write_json(budget_path,budget);return value
        reservation=journal.call(stage+".budget",{"sources":hashes,"suite":suite["suite_hash"],
            "seconds":seconds,"settings":settings},reserve)
        if not reservation["allowed"]:
            save(reservation["reason"]);raise EvaluationError("player_error",reservation["reason"])
        save("repairing_policy")
        try:
            policy=journal.call(stage+".policy",{"suite":suite,"failures":failures,"sources":hashes},
                lambda:agents.repair_policy(task,rubric,projects,suite["policy"],failures,settings))
        except Exception:
            save("policy_generation_failed")
            raise
        current=journal.call(stage+".freeze",{"policy":policy.model_dump() if hasattr(policy,"model_dump") else policy,
            "settings":settings,"sources":hashes},
            lambda:freeze_policy(policy,settings,Path(next(iter(projects.values()))),folder/"player.json",
                {"path":str(output),"suite_hash":suite["suite_hash"]}),
            artifacts=[folder/"player.json",folder/"player.gd"])
        attempt={"suite_hash":current["suite_hash"],"suite":str(folder/"player.json"),"outcomes":{},
                 "reservation":reservation}
        record["attempts"].append(attempt);save("evaluating")
        observed={};failures={}
        for label,project in projects.items():
            native,probes=native_runtime(current,runtime)
            target=folder/label
            try:
                observed[label]=evaluate_stage(journal,stage+"."+label,Path(project),probes,target,
                                               native,retry,evaluator)
            except EvaluationError as exc:
                if exc.status != "player_error":
                    save("non_player_evaluation_error");raise
                ev=load_evidence(target/"evidence.json");failures[label]=failure_payload(ev)
            attempt["outcomes"][label]={"evidence":str(target/"evidence.json"),
                "status":"player_error" if label in failures else observed[label]["status"]}
            save("evaluating")
        if hashes!={label:project_hash(Path(p)) for label,p in projects.items()}:
            save("source_changed");raise ValueError("Player repair changed game source")
        if not failures:
            record["suite"]=str(folder/"player.json");record["suite_hash"]=current["suite_hash"]
            save("repaired");return current,observed,record
        suite=current
    save("repair_count_exhausted")
    raise EvaluationError("player_error","Native policy repair budget exhausted; game quality remains unevaluated")

def _native_probe_ids(evidence):
    return {p["probe_id"] for p in evidence["probes"] if "native_player" in p.get("input_trace", {}) or "player" in p}

def strip_native(evidence, path):
    """Anchor and supplemental evidence only: native Player episodes and their frames removed, sealed at path.
    Used when the Player becomes unusable mid-run so both compared versions are observed the same way."""
    out=deepcopy(evidence);out.pop("integrity",None)
    ids=_native_probe_ids(out)
    out["probes"]=[p for p in out["probes"] if p["probe_id"] not in ids]
    out["frames"]=[f for f in out["frames"] if f["id"].split(":")[0] not in ids]
    out["native_removed"]=sorted(ids)
    seal(out,path)
    return out

def replace_native(evidence, native, path):
    """Replace old native observations; preserve all anchor and supplemental evidence."""
    from .diagnostics import combine
    out=deepcopy(evidence);out.pop("integrity",None)
    ids={p["probe_id"] for p in out["probes"] if "native_player" in p.get("input_trace",{}) or "player" in p}
    out["probes"]=[p for p in out["probes"] if p["probe_id"] not in ids]
    out["frames"]=[f for f in out["frames"] if f["id"].split(":")[0] not in ids]
    return combine(out,native,path)
