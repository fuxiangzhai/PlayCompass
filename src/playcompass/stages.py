"""Durable stages and copy-on-resume development runs; no mutation of a parent run."""
import contextlib
import contextvars
import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .integrity import file_hash, project_hash, load_evidence
from .util import digest, now, read_json, write_json, append_json

STAGE_PROTOCOL = "durable-forked-stages-v5"

class StageError(RuntimeError):
    pass

@contextlib.contextmanager
def lock_existing(run):
    import fcntl
    with (run/".execution.lock").open("r") as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise StageError("Run is still active; cannot resume") from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def plain(value):
    if hasattr(value, "model_dump"): return value.model_dump()
    if isinstance(value, Path): return str(value)
    if isinstance(value, dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    return value

def relocate(value, source, target):
    if isinstance(value, str) and value.startswith(str(source)+"/"):
        return str(target)+value[len(str(source)):]
    if isinstance(value, dict): return {k:relocate(v,source,target) for k,v in value.items()}
    if isinstance(value, list): return [relocate(v,source,target) for v in value]
    return value

def clone_run(parent, run):
    # Copy rather than hard-link: child writes can never mutate a parent result.
    if any(p.is_symlink() for p in parent.rglob("*")):
        raise StageError("Cannot resume a run containing symlinks")
    shutil.copytree(parent,run,dirs_exist_ok=True,ignore=shutil.ignore_patterns(".godot","__pycache__"))
    for p in run.rglob("*.json"):
        rel=p.relative_to(run)
        if "projects" in rel.parts or "workspace" in rel.parts: continue
        value=read_json(p)
        moved=relocate(value,parent,run)
        if value!=moved:write_json(p,moved)
    # Parent's in-flight HTTP remains visible; new requests append new attempt IDs.
    for name in ("manifest.json","issues.json","events.jsonl","report.html"):
        p=run/name
        if p.exists():
            destination=run/"resume_history"/parent.name/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,destination)
    # Reconstruct child controller events once; inherited API/stage events remain an audit trail.
    (run/"events.jsonl").write_text("")

class Journal:
    def __init__(self,run,binding,max_attempts=3):
        self.run=Path(run)
        self.directory=self.run/"stages"
        self.directory.mkdir(exist_ok=True)
        self.scope=contextvars.ContextVar("stage_scope",default="")
        # Stage ID pre-assigned to the first next() of a concurrently dispatched independent call (see independent()).
        self.reserved=contextvars.ContextVar("stage_reserved",default=None)
        self.counts={}
        self._count_lock=threading.Lock()
        self.max_attempts=max_attempts
        p=self.directory/"binding.json"
        expected={"protocol":STAGE_PROTOCOL,"binding":binding}
        if p.exists() and read_json(p)!=expected:
            raise StageError("Resume binding changed: config, model, task, genome, or implementation")
        if not p.exists():write_json(p,expected)
        import fcntl
        self.lock=(self.run/".execution.lock").open("a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

    def close(self):
        self.lock.close()

    def normalize(self,value):
        return relocate(plain(value),self.run,"$RUN")

    def next(self,name):
        key=(self.scope.get(),name)
        held=self.reserved.get()
        if held is not None and not held["used"] and held["base"]==name and held["scope"]==key[0]:
            held["used"]=True
            return held["name"]
        with self._count_lock:
            self.counts[key]=self.counts.get(key,0)+1
            number=self.counts[key]
        return ".".join(x for x in (key[0],name,f"{number:03d}") if x)

    def artifact_hash(self,path):
        if path.suffix==".json":
            return digest(self.normalize(read_json(path)))
        return file_hash(path)

    def artifacts(self,paths):
        records={}
        for path in paths:
            path=Path(path)
            files=path.rglob("*") if path.is_dir() else [path]
            for p in files:
                rel=p.relative_to(self.run)
                if any(x in (".godot","__pycache__","workspace") for x in rel.parts):continue
                if p.is_symlink():raise StageError("Stage artifacts must not be symlinks")
                if p.is_file():records[str(rel)]=self.artifact_hash(p)
        return records

    def call(self,name,inputs,fn,model=None,artifacts=(),kind="local"):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for c in name):
            raise ValueError("Invalid stage name")
        path=self.directory/(name+".json")
        signature=digest(self.normalize(inputs))
        old=read_json(path) if path.exists() else {}
        if old and old["input_hash"]!=signature:
            raise StageError("Stage inputs changed: "+name)
        if old.get("status")=="completed":
            if digest(self.normalize(old["result"]))!=old["result_hash"]:
                raise StageError("Stage result integrity mismatch: "+name)
            if self.artifacts(artifacts)!=old.get("artifacts",{}):
                raise StageError("Stage artifact integrity mismatch (changed, missing, or added files): "+name)
            append_json(self.run/"stage_events.jsonl",{"time":now(),"stage":name,"event":"reused"})
            return model.model_validate(old["result"]) if model else old["result"]
        if old.get("status")=="running" and kind=="api":
            raise StageError("Ambiguous interrupted API stage; automatic paid rerun blocked: "+name)
        attempt=old.get("attempts",0)+1
        if attempt>self.max_attempts:raise StageError("Stage retry limit exhausted: "+name)
        record={"protocol":STAGE_PROTOCOL,"input_hash":signature,"kind":kind,
                "status":"running","attempts":attempt,"started_at":now()}
        write_json(path,record)
        append_json(self.run/"stage_events.jsonl",{"time":now(),"stage":name,"event":"started","attempt":attempt})
        token=self.scope.set(name)
        try:
            result=fn()
            value=plain(result)
            record.update(status="completed",result=value,result_hash=digest(self.normalize(value)),
                          artifacts=self.artifacts(artifacts),completed_at=now())
            write_json(path,record)
            append_json(self.run/"stage_events.jsonl",{"time":now(),"stage":name,"event":"completed","attempt":attempt})
            return result
        except Exception as exc:
            record.update(status="failed",error_type=type(exc).__name__,completed_at=now())
            write_json(path,record)
            append_json(self.run/"stage_events.jsonl",{"time":now(),"stage":name,"event":"failed",
                         "attempt":attempt,"error_type":type(exc).__name__})
            raise
        finally:self.scope.reset(token)

class StagedGateway:
    def __init__(self,gateway,journal):
        self.raw,self.journal=gateway,journal
    def __getattr__(self,key):return getattr(self.raw,key)
    def request(self,role,instructions,payload,schema,images=None,validator=None,image_labels=None):
        name=self.journal.next("api."+role)
        shape=schema.model_json_schema() if hasattr(schema,"model_json_schema") else schema
        inputs={"role":role,"instructions":instructions,"payload":payload,"schema":shape,
                "images":[file_hash(p) for p in (images or [])],"labels":image_labels}
        result=self.journal.call(name,inputs,lambda:self.raw.request(role,instructions,payload,schema,
            images,validator,image_labels),schema if hasattr(schema,"model_validate") else None,kind="api")
        if validator is not None:validator(result)
        return result

class StagedAgents:
    METHODS={"rubric":"Rubric","design":"DesignBrief","plan":"PlayPlan","diagnose":"DiagnosticPlan",
             "develop":"Development","review":"Review","author_policy":"NativePolicy","repair_policy":"NativePolicy",
             "evolve_rubric":"RubricDelta","select_assets":"AssetSelection","check":"QAReport",
             "propose_targets":"TargetProposal"}
    def __init__(self,agents,journal):
        self.raw,self.journal=agents,journal
    def __getattr__(self,key):
        fn=getattr(self.raw,key)
        if key not in self.METHODS:return fn
        def staged(*args,**kwargs):
            from . import schema
            # Evidence digest verifies the actual pixels, not just cached JSON paths.
            from .integrity import evidence_digest
            for value in [*args,*kwargs.values()]:
                if isinstance(value,dict) and "frames" in value and "probes" in value:
                    if value.get("integrity",{}).get("digest") not in (None,evidence_digest(value)):
                        raise StageError("Agent input evidence integrity mismatch")
            inputs={"args":plain(args),"kwargs":plain(kwargs)}
            return self.journal.call(self.journal.next("agent."+key),inputs,lambda:fn(*args,**kwargs),
                                     getattr(schema,self.METHODS[key]))
        return staged

# ---------------------------------------------------------------- concurrent independent calls
PARALLEL_ENV="PLAYCOMPASS_PARALLEL_CALLS"

def parallel_limit():
    """Max concurrent independent calls inside one run (env PLAYCOMPASS_PARALLEL_CALLS, set by scripts/gamecraft/batch.py --parallel-calls).
    Engineering only: requests, their number and their content are identical for every value; 1 = sequential."""
    try:return max(1,int(os.environ.get(PARALLEL_ENV,"1")))
    except ValueError:return 1

def journal_of(obj):
    journal=getattr(obj,"journal",None)
    return journal if isinstance(journal,Journal) else None

def independent(journal,calls,limit=None):
    """Run mutually independent calls; return their results in order.

    calls: [(base, thunk)], where thunk makes exactly one top-level journaled call named base
    (e.g. "agent.review" for StagedAgents.review, "api.comparator" for StagedGateway.request).
    Stage IDs are reserved in list order before dispatch, so they equal the IDs sequential execution
    would assign; staged resume and stage reuse therefore do not depend on completion order or on the
    concurrency setting. Every call is awaited before an error propagates (the first in list order),
    so no request is left in flight; completed siblings stay reusable on resume.
    """
    limit=parallel_limit() if limit is None else max(1,int(limit))
    if limit<=1 or len(calls)<=1:
        return [thunk() for _,thunk in calls]
    holders=[]
    for base,_ in calls:
        holders.append({"base":base,"scope":journal.scope.get(),"name":journal.next(base),"used":False}
                       if journal is not None else None)
    def run(holder,thunk):
        if holder is not None:journal.reserved.set(holder)
        result=thunk()
        if holder is not None and not holder["used"]:
            raise StageError("Concurrent call did not use its reserved stage ID: "+holder["name"])
        return result
    with ThreadPoolExecutor(max_workers=min(limit,len(calls)),thread_name_prefix="playcompass-independent") as pool:
        futures=[pool.submit(contextvars.copy_context().run,run,holder,thunk)
                 for holder,(_,thunk) in zip(holders,calls)]
        results,error=[],None
        for future in futures:
            try:results.append(future.result())
            except BaseException as exc:
                results.append(None)
                if error is None:error=exc
    if error is not None:raise error
    return results
