"""Bounded infrastructure retries with durable attempt receipts."""
import time
import shutil
import threading
from pathlib import Path
from .execution import EvaluationError, require_evaluable, validate_probes
from .integrity import file_hash, load_evidence, project_hash, seal
from .util import ROOT, digest, read_json, write_json

RETRY_PROTOCOL="bounded-environment-retries-v6"

RETRYABLE=("infrastructure_error","timeout")
DEFAULT_RETRY={"max_attempts":2,"max_extra_attempts":4,"max_extra_seconds":600,"backoff_s":0.25}
_BUDGET_LOCK=threading.Lock()

def execution_fingerprint(runtime, root=ROOT):
    """Bind cached stages to the harness and the executables that produced observations."""
    paths={key:root/runtime[key] for key in ("godot","bwrap")}
    paths["xvfb"]=root/"tools/sysroot/usr/bin/Xvfb"
    return {"harness":project_hash(root/"harness"),
            "executables":{key:file_hash(path) if path.is_file() else None for key,path in paths.items()}}

def retry_policy(cfg):
    value={**DEFAULT_RETRY,**cfg.get("environment_retry",{})}
    for key,maximum in (("max_attempts",3),("max_extra_attempts",20)):
        if type(value[key]) is not int or not (1 if key=="max_attempts" else 0)<=value[key]<=maximum:
            raise ValueError("Invalid environment retry "+key)

    for key,maximum in (("max_extra_seconds",14400),("backoff_s",5)):
        if type(value[key]) not in (int,float) or not 0<=value[key]<=maximum:
            raise ValueError("Invalid environment retry "+key)
    return value

def evaluate_stage(journal,name,project,probes,out,runtime,policy,evaluator):
    probes=validate_probes(probes,runtime);out=Path(out)
    inputs={"project_hash":project_hash(project),"probes":[p.model_dump() for p in probes],"runtime":runtime,"policy":policy}
    def execute():
        out.mkdir(parents=True,exist_ok=True)
        receipt_path=out/"retry.json"
        receipt=read_json(receipt_path) if receipt_path.exists() else {
            "protocol":RETRY_PROTOCOL,"input_hash":digest(inputs),"attempts":[],"status":"running"}
        if receipt["input_hash"]!=digest(inputs):raise ValueError("Replay retry inputs changed")
        budget_path=journal.run/"environment_retry_budget.json"
        budget=read_json(budget_path) if budget_path.exists() else {"extra_attempts":0,"reserved_seconds":0}
        final=None
        for index in range(policy["max_attempts"]):
            # Preserve the requested leaf name for diagnostics and external runner adapters.
            target=out/"attempts"/f"{index+1:03d}"/out.name
            prior=next((a for a in receipt["attempts"] if a["attempt"]==index+1),None)
            if prior and prior["status"] not in ("running","interrupted"):
                final=load_evidence(Path(prior["evidence"]))
            else:
                if prior:
                    # A dead local sandbox may have incomplete output; never overwrite it.
                    receipt["status"]="interrupted"
                    prior["status"]="interrupted"
                    write_json(receipt_path,receipt)
                    final={"status":"infrastructure_error","evaluation_valid":False,"build_ok":None,
                           "error":"Interrupted local replay; incomplete attempt retained"}
                    continue
                if index:
                    if final.get("status") not in RETRYABLE:break
                    if any(not (ROOT/runtime[key]).is_file() for key in ("godot","bwrap")):
                        receipt["stop_reason"]="permanent_environment_configuration"
                        break
                    reservation=len(probes)*runtime["timeout_s"]+policy["backoff_s"]
                    with _BUDGET_LOCK:
                        # concurrent replays of one run share the file; re-read it under the lock.
                        budget=read_json(budget_path) if budget_path.exists() else budget
                        exhausted=(budget["extra_attempts"]>=policy["max_extra_attempts"] or
                                   budget["reserved_seconds"]+reservation>policy["max_extra_seconds"])
                        if not exhausted:
                            # Reserve durably before spending; interruption never resets the budget.
                            budget["extra_attempts"]+=1;budget["reserved_seconds"]+=reservation
                            write_json(budget_path,budget)
                    if exhausted:
                        receipt["stop_reason"]="environment_retry_budget_exhausted"
                        break
                    time.sleep(policy["backoff_s"])
                attempt={"attempt":index+1,"status":"running","evidence":str(target/"evidence.json")}
                receipt["attempts"].append(attempt);write_json(receipt_path,receipt)
                started=time.monotonic()
                final=evaluator(project,probes,target,runtime)
                attempt.update(status=final["status"],seconds=round(time.monotonic()-started,3))
                write_json(receipt_path,receipt)
            if final.get("status") not in RETRYABLE:break
        if final is None:raise EvaluationError("infrastructure_error","Replay has no completed attempt")
        # Publishing does not overwrite any attempt, including failed/partial evidence.
        if "frames" in final:
            seal(dict(final),out/"evidence.json")
            chosen=next((a for a in reversed(receipt["attempts"]) if a["status"]==final.get("status")),None)
            if chosen:
                for name in ("contact_sheet.jpg","replay.mp4"):
                    media=Path(chosen["evidence"]).parent/name
                    if media.is_file():shutil.copy2(media,out/name)
        receipt.update(status="completed" if final.get("evaluation_valid") else "exhausted",
                       outcome=final.get("status"))
        write_json(receipt_path,receipt)
        require_evaluable(final)
        return final
    result=journal.call(name,inputs,execute,artifacts=[out])
    # Stored pixels and recorded source identity remain authoritative on reuse.
    return load_evidence(out/"evidence.json")
