import html
import os
import json
import shutil
import threading
from pathlib import Path
from .agents import Agents, CATEGORIES, REVIEW_PROTOCOL, criterion_category, expansion_target, score
from .probes import allocate_probes, allocate_exploration, PROBE_PROTOCOL
from .selection import (SELECTION_PROTOCOL, adjudicate, select_development, decision_status,
                        release_gate, pair_outcome, retain_confirmed_review,
                        non_inferior_eligible, non_inferior_outcome, pairwise_tie, TIE_REASON,
                        relaxed_outcome, relaxed_max_round, selection_mode, mode_outcome,
                        lean_gate, skipped_recheck, LEAN_STATE)
from .provider import Gateway
from .stages import Journal, StagedAgents, StagedGateway, STAGE_PROTOCOL, clone_run, lock_existing
from .recovery import evaluate_stage, execution_fingerprint, retry_policy, RETRY_PROTOCOL
from .diagnostics import active_diagnose, pre_edit_diagnose, developer_handoff, combine, diagnostic_policy, DIAGNOSTIC_PROTOCOL
from .native_player import player_config, load_inherited, freeze_policy, native_runtime, PLAYER_PROTOCOL
from .player_repair import repair_group, replace_native, strip_native, REPAIR_PROTOCOL
from .ledger import summarize
from .assets import asset_policy, apply_copies, catalog, catalog_fingerprint, catalog_text, listing, ASSET_PROTOCOL
from .codex_developer import developer_policy, develop as codex_develop
from .codex_qa import run_qa
from .showcase_evidence import showcase_policy
from .rubric_evolution import RubricEvolution, rubric_policy, rebase_review, EVOLUTION_PROTOCOL
from .rubric_validation import probation_rubric
from .target_buffer import TargetBuffer, preferred_category, target_policy, TARGETS_PROTOCOL
from .diagnostics import probation_split, probation_policy
from .execution import EvaluationError, PROTOCOL, validate_probes, require_evaluable
from .runtime import apply_edits, copy_project, evaluate_project, check_build, project_scenarios
from .schema import AssetSelection, Genome, Probe, Task, Rubric, PlayPlan, DesignBrief, Development, Review as ReviewModel
from .util import ROOT, append_json, contained, digest, new_run, now, read_json, write_json

def report(run, manifest):
    rows = []
    for entry in manifest.get("checkpoints", []):
        evidence_dir = Path(entry["evidence"]).parent
        relative = Path(os.path.relpath(evidence_dir, run))
        image = relative / "contact_sheet.jpg"
        video = relative / "replay.mp4"
        media = f'<img src="{image}" style="max-width:100%">' if (run/image).is_file() else ""
        if not media:
            frames=read_json(entry["evidence"]).get("frames",[])
            chosen=frames[::max(1,len(frames)//6)][:6]
            media="".join(f'<figure><img src="{html.escape(os.path.relpath(f["image"], run))}" '
                          f'style="max-width:100%"><figcaption>{html.escape(f["id"])}</figcaption></figure>' for f in chosen)
        replay = f'<a href="{video}">Replay video</a> · ' if (run/video).is_file() else ""
        rows.append(f'<section><h2>{html.escape(entry["name"])}</h2><p>Score: {entry["score"]:.3f} | '
                    f'Accepted: {entry.get("accepted", True)} | {html.escape(entry.get("reason", "base"))}</p>'
                    + media + '<p>' + replay +
                    f'<a href="{Path(entry["review"]).relative_to(run)}">Evidence-linked review</a></p></section>')
    body = '<!doctype html><meta charset="utf-8"><title>PlayCompass Run</title><style>body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:20px;background:#0f172a;color:#e2e8f0}a{color:#5eead4}section{border-top:1px solid #475569;padding:20px 0}</style>'
    body += "<h1>PlayCompass / " + html.escape(manifest["task_id"]) + "</h1>"
    body += "<p>Mode: " + html.escape(manifest["mode"]) + ". "
    if manifest["mode"] == "mock":
        body += "Scripted agents with a real Godot runtime. Scores are integration-test fixtures, not research results."
    body += "</p>"
    if manifest.get("supplemental_probe_count"):
        body += "<p>Supplemental probes changed observation coverage. Score changes alone do not demonstrate code-quality gains.</p>"
    if manifest.get("player"):
        body += '<p>Native Player: ' + str(manifest["player"]["episodes_per_version"]) + ' episodes per version; '
        body += '<a href="frozen_player.json">Frozen policy / profiles / seeds</a>. '
        body += 'Policy completion is not game success.</p>'
    if manifest.get("rubric_evolution", {}).get("enabled"):
        evolution = manifest["rubric_evolution"]
        body += "<p>Evolving rubric: active version " + html.escape(str(evolution.get("active_version", 0)))
        body += ". Checkpoint scores use the gate version recorded with each checkpoint; see score_comparability.</p>"
    if manifest.get("pending_pre_edit"):
        body += '<p>Pending evidence before editing: no candidate was created for this round. '
        body += html.escape(manifest["pending_pre_edit"]["diagnostic_state"]) + '</p>'
    body += "".join(rows)
    (run / "report.html").write_text(body)

ROUND0_PROTOCOL = "round0-package-v2"   # v2 : the base evidence includes the showcase recordings


OUTER_PRIOR_PROTOCOL = "outer-prior-v1"

def in_background(fn):
    """Start fn in a thread; returns a function that waits for it and returns its value (or raises its error)."""
    box = {}
    def target():
        try:
            box["value"] = fn()
        except BaseException as error:   # re-raised in the caller's thread
            box["error"] = error
    thread = threading.Thread(target=target, name="outer-prior", daemon=True)
    thread.start()
    def result():
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["value"]
    return result

def concurrently(calls):
    """run {key: thunk} at once, each thread in a copy of the caller's context (journal scope); waits for all and
    returns {key: ("ok", value) or ("error", exception)}, so the caller raises errors in its own order (settled)."""
    import contextvars
    from concurrent.futures import ThreadPoolExecutor
    if not calls:
        return {}
    def guarded(thunk):
        try:
            return "ok", thunk()
        except Exception as error:
            return "error", error
    with ThreadPoolExecutor(max_workers=len(calls), thread_name_prefix="playcompass-observe") as pool:
        futures = {key: pool.submit(contextvars.copy_context().run, guarded, thunk) for key, thunk in calls.items()}
        return {key: future.result() for key, future in futures.items()}

def settled(outcome):
    kind, value = outcome
    if kind == "error":
        raise value
    return value

def outer_prior(agents, task, cfg, run):
    """fusion: the task rubric of the frozen outer-loop genome g* (cfg outer_prior {genome, genome_hash}),
    categorized like the initial rubric. None when the config names no outer prior."""
    spec = cfg.get("outer_prior")
    if not spec:
        return None
    if set(spec) - {"genome", "genome_hash"} or not spec.get("genome"):
        raise ValueError("outer_prior needs {genome, genome_hash?}")
    genome = Genome.model_validate(read_json(contained(ROOT, spec["genome"])))
    if spec.get("genome_hash") and digest(genome.model_dump()) != spec["genome_hash"]:
        raise ValueError(f"outer_prior genome {spec['genome']} is not the recorded genome_hash")
    rubric = agents.rubric(task, genome)
    renamed = {}
    if cfg.get("evaluation", {}).get("category_weights"):
        rubric, renamed = agents.categorize(task, rubric)
    record = {"protocol": OUTER_PRIOR_PROTOCOL, "genome": spec["genome"], "genome_hash": digest(genome.model_dump()),
              "rubric": Rubric(criteria=rubric.criteria).model_dump(), "renamed": renamed}
    write_json(run / "outer_prior.json", record)
    return record

def review_settings(cfg, gateway):
    """Everything that changes a base review besides the rubric and evidence (a shared base review needs equal values)."""
    return {"evaluation": cfg.get("evaluation", {}), "reviewer_model": gateway.identity(["reviewer"])["requested_models"],
            "reviewer_extra": cfg.get("api", {}).get("role_extra_body", {}).get("reviewer"),
            "max_images": cfg.get("api", {}).get("max_images"), "review_protocol": REVIEW_PROTOCOL}


def develop(task_path, genome_path, cfg, resume_from=None):
    # Prevent copying a still-running parent, without changing its files.
    if resume_from and (Path(resume_from)/"stages/binding.json").exists():
        with lock_existing(Path(resume_from)):
            return _develop(task_path, genome_path, cfg, resume_from)
    return _develop(task_path, genome_path, cfg, resume_from)

def _develop(task_path, genome_path, cfg, resume_from=None):
    from copy import deepcopy
    from .integrity import project_hash, load_evidence, seal
    from .paired import compare_pair
    from .showcase_evidence import observe_showcase
    from .evidence_agent import evidence_policy, acquire, replay_carried
    from .retrospective import retrospective_policy, choose_final
    from .vendor.rsi_stop import value_stop
    parent = None
    parent_manifest = {}
    staged_resume = False
    retry_cfg = retry_policy(cfg)
    diagnostic_cfg = diagnostic_policy(cfg)
    player_settings = player_config(cfg)
    evolution_cfg = rubric_policy(cfg)
    asset_cfg = asset_policy(cfg)
    developer_cfg = developer_policy(cfg)
    evidence_cfg = evidence_policy(cfg)          # evidence agent instead of the post-edit probe planner
    retro_cfg = retrospective_policy(cfg)        # final retrospective selection
    relaxed_limit = relaxed_max_round(cfg)       # relaxation only in rounds 1..limit (None: all)
    sel_mode = selection_mode(cfg)               # standard (default) / lenient / accept_all
    lean = lean_gate(cfg)                        # accept_all without rechecks / evidence agent
    # (opt-in): a candidate's anchor replay, native episodes and supplemental batches run concurrently (each in its
    # own sandbox on a read-only project); results are merged in the sequential order, so the evidence is the same.
    # In `loop`, not `evaluation`: review_settings() covers `evaluation`, and a shared round-0 base review needs it equal.
    parallel_observation = cfg["loop"].get("parallel_observation", False)
    if type(parallel_observation) is not bool:
        raise ValueError("loop.parallel_observation must be true or false")
    build_repairs = cfg["loop"].get("build_repairs", 0)
    if type(build_repairs) is not int or not 0 <= build_repairs <= 5:
        raise ValueError("loop.build_repairs must be an integer in 0..5")
    inherited_policy = load_inherited(player_settings["inherit_from"]) if player_settings["enabled"] else None
    if resume_from:
        parent = Path(resume_from).resolve()
        if not parent.is_relative_to((ROOT/"runs").resolve()):
            raise ValueError("Resume source must be a project run")
        parent_manifest = read_json(parent/"manifest.json")
        if parent_manifest["mode"] != cfg["mode"]:
            raise ValueError("Resume mode must match the source run")
        staged_resume = (parent/"stages/binding.json").exists()
        if not staged_resume and evolution_cfg["enabled"]:
            raise ValueError("Legacy resume cannot replay an evolving rubric; start a fresh run")
        if not staged_resume and cfg.get("selection",{}).get("exploration",False):
            raise ValueError("Legacy resume requires exploration disabled")
        task_path, genome_path = parent/"task.json", parent/"genome.json"
    task = Task.model_validate(read_json(task_path))
    if parent and not staged_resume:
        task = task.model_copy(update={"initial_project":str((parent/"projects/base").relative_to(ROOT)),
            "probes":[Probe.model_validate(value) for value in read_json(parent/"frozen_probes.json")]})
    shared_base = cfg.get("shared_base")
    if shared_base:
        # Shared base (batch launch.shared_base): start from the finished reference-run base project (the native game) of the same
        # task and seed instead of generating one, so arms differ only after initial generation.
        if project_hash(contained(ROOT, shared_base["project"])) != shared_base["project_hash"]:
            raise ValueError("Shared base project changed since the job was frozen")
        task = task.model_copy(update={"initial_project": shared_base["project"]})
    round0 = cfg.get("round0")
    round0_package = None
    if round0:
        # Shared round 0 (launch.round0): reuse the initial rubric, frozen probes, Player suite, base
        # evidence and (same review settings) base review of the reference run, so arms differ only after round 0.
        round0_package = read_json(contained(ROOT, round0["package"]))
        if digest(round0_package) != round0["package_hash"] or round0_package.get("protocol") != ROUND0_PROTOCOL:
            raise ValueError("Shared round-0 package changed since the job was frozen")
    if task.probes:
        validate_probes(task.probes, cfg["runtime"])
    genome = Genome.model_validate(read_json(genome_path))
    gateway = Gateway(cfg, ROOT/"data/unused-preflight-ledger.jsonl")
    spent_before = 0
    frozen_cfg=deepcopy(cfg);frozen_cfg["loop"].pop("rounds",None)
    binding={"config":frozen_cfg,"task":task.model_dump(),"genome":genome.model_dump(),
        "models":gateway.identity(),"implementation_hash":project_hash(ROOT/"src"),
        "execution_fingerprint":execution_fingerprint(cfg["runtime"]),
        "initial_source":project_hash(contained(ROOT,task.initial_project)) if task.initial_project else None,
        "inherited_player":inherited_policy,
        **({"asset_catalog":catalog_fingerprint()} if asset_cfg["enabled"] else {})}
    if staged_resume:
        if read_json(parent/"stages/binding.json")!={"protocol":STAGE_PROTOCOL,"binding":binding}:
            raise ValueError("Resume binding changed: start a fresh run for changed config/model/code/source")
        accounting=summarize([parent/"api_usage.jsonl"] if (parent/"api_usage.jsonl").exists() else [])
        if accounting["legacy_rows"] or not accounting["exact_calls"]:
            raise ValueError("Cannot recover API budget from incomplete or corrupt ledger IDs")
        spent_before=gateway.calls=accounting["calls"]
    run = new_run("develop", task.id)
    if staged_resume:
        clone_run(parent,run)
    gateway.ledger=run/"api_usage.jsonl"
    journal=Journal(run,binding)
    agents = StagedAgents(Agents(cfg,StagedGateway(gateway,journal)),journal)
    def evaluate(name,project,probes,out):
        return evaluate_stage(journal,name,project,probes,out,cfg["runtime"],retry_cfg,evaluate_project)
    native_suite = None
    def native_episodes(name, project):
        runtime, native_probes = native_runtime(native_suite, cfg["runtime"])
        return evaluate_stage(journal,"native."+name,project,native_probes,run/("native_"+name)/"episodes",
                              runtime,retry_cfg,evaluate_project)
    def observe_native(name, project, anchors, anchor_path, partner=None, prefetched=None):
        # prefetched (parallel_observation): ("ok", evidence) or ("error", exc) of native_episodes, started
        # together with the anchor replay; ignored, like the serial run that never starts it, when the build failed.
        nonlocal native_suite
        if native_suite is None or not anchors["build_ok"]:
            return anchors, anchor_path, None
        folder = run / ("native_" + name)
        repaired_partner = None
        try:
            if prefetched is not None:
                kind, value = prefetched
                if kind == "error":
                    raise value
                native = value
            else:
                native = native_episodes(name, project)
        except EvaluationError as exc:
            if exc.status != "player_error":raise
            projects={"current":project}
            if partner:projects["incumbent"]=partner[0]
            try:
                native_suite,observed,repair = repair_group(journal,name,projects,native_suite,
                    {"current":load_evidence(folder/"episodes/evidence.json")},player_settings,
                    cfg["runtime"],retry_cfg,evaluate_project,agents,task,rubric,run/"player_repairs"/name)
            except EvaluationError as failure:
                if failure.status != "player_error":
                    raise
                # No usable Player remains: continue the run on anchor and supplemental probes (same rule in every
                # arm) instead of discarding it. At the base nothing was compared yet. In a later round the
                # incumbent's native episodes are removed as well and it is re-reviewed, and the Player stays off
                # for the rest of the run, so this and every later comparison is symmetric.
                native_suite = None
                manifest["player"]["disabled"] = {"stage": name, "reason": str(failure),
                    "repair": str(run/"player_repairs"/name/"repair.json"),
                    "scope": "native Player unavailable from this stage on; all versions observed by anchor and "
                             "supplemental probes only"}
                write_json(run/"manifest.json",manifest)
                if partner is None:
                    return anchors, anchor_path, None
                path=run/"player_repairs"/name/"incumbent_anchor_evidence.json"
                return anchors, anchor_path, (strip_native(partner[1],path),path)
            native=observed["current"]
            manifest["player"].update(suite=repair["suite"],suite_hash=native_suite["suite_hash"])
            manifest["player"].setdefault("repairs",[]).append(str(run/"player_repairs"/name/"repair.json"))
            write_json(run/"manifest.json",manifest)
            if partner:
                path=run/"player_repairs"/name/"incumbent_evidence.json"
                repaired_partner=(replace_native(partner[1],observed["incumbent"],path),path)
        path = folder/"evidence.json"
        return combine(anchors,native,path), path, repaired_partner
    def abandon(path):
        if path.exists():
            destination=run/"interrupted_sources"/(path.name+"-"+str(len(list((run/"interrupted_sources").glob("*"))) if (run/"interrupted_sources").exists() else 0))
            destination.parent.mkdir(exist_ok=True)
            shutil.move(str(path),str(destination))
    required = ["designer", "developer", "playtester", "reviewer", "rubric"]
    if cfg.get("selection", {}).get("paired", True):
        required.append("comparator")
    if evolution_cfg["enabled"]:
        required.append("meta")
    if not agents.mock and gateway.missing(required):
        journal.close()
        raise RuntimeError("Missing API settings: " + ", ".join(gateway.missing(required)))
    manifest = {"schema_version": 2, "execution_protocol": PROTOCOL, "task_id": task.id, "mode": cfg["mode"], "started_at": now(),
                "status": "running", "checkpoints": [], "config_hash": digest(cfg), "genome_hash": digest(genome.model_dump()),
                "selection": cfg.get("selection", {}), "champion_trace": [],
                "selection_protocol": SELECTION_PROTOCOL, "review_protocol": REVIEW_PROTOCOL,
                "probe_protocol": PROBE_PROTOCOL, "stage_protocol":STAGE_PROTOCOL,
                "diagnostic_protocol":DIAGNOSTIC_PROTOCOL,"environment_retry_protocol":RETRY_PROTOCOL,
                "player_repair_protocol":REPAIR_PROTOCOL,
                "score_scope":"Frozen rubric on each recorded observation suite; additional evidence is not itself a code-quality gain",
                "model_identity":gateway.identity(), "implementation_hash":project_hash(ROOT/"src")}
    if parent:
        manifest.update(resumed_from=str(parent),parent_api_calls=parent_manifest.get("api_calls",0),
            resume_kind="validated_stages" if staged_resume else "legacy_replay",
            resume_note="Forks preserved parent artifacts; validates and reuses completed stages." if staged_resume
                else "Legacy run has no durable stages; replaying frozen anchors/proposals in a new run.")
    if shared_base:
        manifest["shared_base"] = shared_base
    if round0:
        manifest["round0"] = round0
    if evolution_cfg["enabled"]:
        manifest["rubric_evolution"] = {"protocol": EVOLUTION_PROTOCOL, "enabled": True, "policy": evolution_cfg,
            "score_scope": "Each checkpoint score uses the gate rubric version recorded with it; see score_comparability."}
    for name, data in (("task", task.model_dump()), ("config", cfg), ("genome", genome.model_dump()), ("manifest", manifest)):
        write_json(run / (name + ".json"), data)
    history = []
    supplemental_probes = []
    evidence_traces = {}     # evidence-agent scripts every later candidate replays (like supplemental probes)
    try:
        if round0_package:
            rubric = Rubric.model_validate(round0_package["rubric"])
        else:
            rubric = Rubric.model_validate(read_json(parent/"rubric.json")) if parent and not staged_resume else agents.rubric(task, genome)
        if cfg.get("evaluation", {}).get("category_weights"):
            # criterion ids carry their official category. The shared round 0 (native-demos) categorizes the
            # rubric once, so every arm inherits the same categories; an arm never categorizes a shared rubric itself.
            if round0_package:
                if not all(criterion_category(c.id) for c in rubric.criteria):
                    raise ValueError("Shared round-0 rubric has no official categories: rerun its native-demos run with "
                                     "evaluation.category_weights")
            else:
                generated = rubric
                rubric, mapping = agents.categorize(task, rubric)
                write_json(run / "rubric_categories.json", {"protocol": "official-categories-v1",
                    "weights": CATEGORIES, "renamed": mapping, "generated_rubric": generated.model_dump()})
        write_json(run / "rubric.json", rubric.model_dump())
        repairs = getattr(getattr(agents, "raw", agents), "last_rubric_repairs", None)
        if repairs:
            write_json(run / "rubric_repairs.json", {"dropped_suggested_probes": repairs,
                "note": "invalid suggested probes were dropped; criteria were validated strictly"})
        # fusion: the shared round 0 also writes the frozen outer-loop genome's rubric for this task (outer prior);
        # only arms with rubric_evolution.outer_prior use it, as importable Evolver candidates.
        uses_prior = evolution_cfg["enabled"] and evolution_cfg["outer_prior"]
        def record_prior(prior):
            if prior:
                manifest["outer_prior"] = {k: prior[k] for k in ("genome", "genome_hash")} | {
                    "criteria": len(prior["rubric"]["criteria"]), "used": uses_prior}
            return prior
        pending_prior = None
        if round0_package:
            prior = record_prior(round0_package.get("outer_prior"))
        elif cfg.get("outer_prior") and not uses_prior:
            # native-demos needs the prior only for its round-0 package, so it is generated concurrently with the Player,
            # evidence and base review (distinct journal stage names; resumes reuse it like any other stage).
            prior, pending_prior = None, in_background(lambda: outer_prior(agents, task, cfg, run))
        else:
            prior = record_prior(outer_prior(agents, task, cfg, run))
        # rubric.json stays the initial (core) rubric; the evolving gate lives in rubric_evolution/.
        evolution = RubricEvolution(run, rubric, evolution_cfg, cfg["loop"]["min_gain"],
            prior=Rubric.model_validate(prior["rubric"]) if prior else None) if evolution_cfg["enabled"] else None
        # the evolving target list (inner timescale); acceptance keeps the fixed gate rubric.
        targets = TargetBuffer(run, target_policy(cfg), task.id) if target_policy(cfg)["enabled"] else None
        if targets:
            manifest["targets"] = {"protocol": TARGETS_PROTOCOL, "policy": target_policy(cfg),
                                   "themes": len(targets.themes), "themes_sha256": targets.themes_sha}
        base = run / "projects/base"
        base.parent.mkdir(exist_ok=True)
        asset_context = None
        if asset_cfg["enabled"]:
            if shared_base and shared_base.get("asset_packs") is not None:
                # The shared base already uses these packs; later edits see the same library, no new selection call.
                selection = AssetSelection(pack_ids=shared_base["asset_packs"],
                                           rationale="Shared base: packs selected by " + shared_base["run"])
            else:
                selection = agents.select_assets(task, catalog_text(catalog()), asset_cfg["max_packs"])
            asset_context = {"packs": selection.pack_ids, "files": listing(selection.pack_ids, asset_cfg["max_listing_files"])}
            write_json(run / "asset_selection.json", {"protocol": ASSET_PROTOCOL, **selection.model_dump(),
                       "listed_files": len(asset_context["files"])})
            manifest["assets"] = {"protocol": ASSET_PROTOCOL, "packs": selection.pack_ids}
        def compile_repair(project, development, label):
            """Compiler feedback before evaluation: headless build check, then up to build_repairs
            Developer fixes of the reported errors. Same procedure in every arm; never a quality signal."""
            if not build_repairs:
                return
            record = {"label": label, "attempts": []}
            folder = run / "build_checks" / label
            for attempt in range(build_repairs + 1):
                target = folder / f"attempt_{attempt}"
                if target.exists():
                    shutil.rmtree(target)
                check = check_build(project, target, cfg["runtime"])
                record["attempts"].append({"attempt": attempt, "status": check["status"], "errors": check["errors"][:10]})
                if check["ok"] or check["status"] not in ("game_build_failed", "game_runtime_failed") or attempt == build_repairs:
                    break
                fix = agents.develop(task, project, {"objective": "fix build errors", "build_errors": check["errors"],
                    "previous_edit_rationale": development.rationale,
                    "evidence_instruction": "The project fails Godot 4.6.2 parsing or headless startup. Fix exactly these errors "
                        "with minimal edits; keep the intended gameplay and the Player state interface unchanged."},
                    **({"assets": asset_context} if asset_context else {}))
                apply_edits(project, fix.edits)
                if fix.assets:
                    apply_copies(project, fix.assets, asset_context["packs"] if asset_context else [])
            record["final_ok"] = record["attempts"][-1]["status"] == "ok"
            write_json(folder / "record.json", record)
        def build_base():
            abandon(base)
            if task.initial_project:
                copy_project(contained(ROOT, task.initial_project), base)
            else:
                base.mkdir()
                development = agents.develop(task, base, {"objective": "initial generation"}, initialize=True,
                                             **({"assets": asset_context} if asset_context else {}))
                write_json(run / "initial_development.json", development.model_dump())
                apply_edits(base, development.edits)
                if development.assets:
                    apply_copies(base, development.assets, asset_context["packs"])
                compile_repair(base, development, "base")
            return {"project_hash":project_hash(base)}
        journal.call("source.base",{"task":task.model_dump()},build_base,artifacts=[base]+([run/"build_checks"/"base"] if build_repairs else []))
        if round0_package:
            if project_hash(base) != round0_package["project_hash"]:
                raise ValueError("Shared round-0 package was built on another base project")
            probes = [Probe.model_validate(value) for value in round0_package["probes"]]
            validate_probes(probes, cfg["runtime"])
            write_json(run / "playtester_plan.json", {"shared_round0": round0["run"]})
            write_json(run / "probe_selection.json", {"mode": "round0_shared", "source": round0["run"],
                       "note": "Frozen probes of the shared round-0 run; no planner call."})
            manifest["probe_selection"] = str(run / "probe_selection.json")
            write_json(run / "frozen_probes.json", [p.model_dump() for p in probes])
            anchor_evidence_path = Path(round0_package["anchor_evidence"])
            evidence_path = Path(round0_package["evidence"])
            evidence = load_evidence(evidence_path)
            if player_settings["enabled"] and round0_package.get("player_manifest"):
                native_suite = round0_package.get("native_suite")
                manifest["player"] = {**round0_package["player_manifest"], "shared_round0": round0["run"]}
                if native_suite:
                    write_json(run / "frozen_player.json", native_suite)
            if round0_package["review_settings"] == review_settings(cfg, gateway):
                review = ReviewModel.model_validate(round0_package["review"])
            else:
                review = agents.review(task, rubric, evidence)
        else:
            initial_probes = task.probes or rubric.probes or [Probe(id="startup", purpose="Check initial screen", actions=[{"key":"wait","frames":30}])]
            initial_evidence = evaluate("replay.initial",base, initial_probes, run / "initial_observation")
            base_scenarios = project_scenarios(base) if cfg.get("scenarios", {}).get("enabled") else []
            plan = PlayPlan(probes=task.probes) if parent and not staged_resume else agents.plan(task, rubric, initial_evidence,
                **({"scenarios": base_scenarios} if base_scenarios else {}))
            write_json(run / "playtester_plan.json", plan.model_dump())
            plan_repairs = getattr(getattr(agents, "raw", agents), "last_plan_repairs", None)
            if plan_repairs and not (parent and not staged_resume):
                write_json(run / "playtester_plan_repairs.json", {"dropped_probes": plan_repairs,
                    "note": "invalid proposed probes were dropped; the remaining plan was validated as usual"})
            probes, allocation = allocate_probes(initial_probes, plan.probes, cfg["runtime"], frozen=bool(parent and not staged_resume))
            if staged_resume:
                allocation.update(mode="resume_frozen",note="Restored identical validated stage plan; no new planner call.")
            write_json(run / "probe_selection.json", allocation)
            manifest["probe_selection"] = str(run / "probe_selection.json")
            write_json(run / "frozen_probes.json", [p.model_dump() for p in probes])
            if digest([p.model_dump() for p in probes]) == digest([p.model_dump() for p in initial_probes]):
                evidence = initial_evidence
                evidence_path = run / "initial_observation/evidence.json"
            else:
                evidence = evaluate("replay.base",base, probes, run / "base_evidence")
                evidence_path = run / "base_evidence/evidence.json"
            anchor_evidence_path = evidence_path
            if player_settings["enabled"]:
                policy = agents.author_policy(task,rubric,base,evidence,player_settings,inherited_policy)
                native_suite = journal.call("player.freeze", {"policy":policy.model_dump(),
                    "settings":player_settings,"source_hash":project_hash(base),"inherited":inherited_policy},
                    lambda:freeze_policy(policy,player_settings,base,run/"frozen_player.json",inherited_policy),
                    artifacts=[run/"frozen_player.json",run/"frozen_player.gd"])
                manifest["player"] = {"protocol":PLAYER_PROTOCOL,"suite":str(run/"frozen_player.json"),
                    "suite_hash":native_suite["suite_hash"],"episodes_per_version":len(native_suite["episodes"]),
                    "comparison_contract":"same policy, profiles, seeds, settings and frame budget; state-adaptive actions"}
                evidence, evidence_path, _ = observe_native("base",base,evidence,evidence_path)
            # frames of the demos the official judge sees (showcase + still-playing Codex demos).
            evidence, evidence_path = observe_showcase(journal, gateway, cfg, task, "base", base, evidence,
                                                       evidence_path, run)
            review = agents.review(task, rubric, evidence)
        review_path = run / "base_review.json"
        write_json(review_path, review.model_dump())
        if pending_prior:
            prior = record_prior(pending_prior())
        write_json(run / "round0_package.json", {"protocol": ROUND0_PROTOCOL, "project_hash": project_hash(base),
            "rubric": rubric.model_dump(), "probes": [p.model_dump() for p in probes],
            "evidence": str(evidence_path), "anchor_evidence": str(anchor_evidence_path),
            "native_suite": native_suite, "player_manifest": manifest.get("player"),
            "review": review.model_dump(), "review_settings": review_settings(cfg, gateway),
            **({"outer_prior": prior} if prior else {})})
        champion, champion_review, champion_evidence = base, review, evidence
        champion_evidence_path = evidence_path
        champion_guard_review = review
        champion_round = 0
        champion_unresolved = set()
        manifest["champion_trace"].append({"round": 0, "champion": 0})
        manifest["checkpoints"].append({"name":"base", "project":str(base), "project_hash":project_hash(base),
            "evidence":str(evidence_path), "anchor_evidence":str(anchor_evidence_path), "review":str(review_path), "score":score(review,rubric,evidence["build_ok"]),
            "accepted":True, "selection_status":"baseline", "hard_gate":release_gate(review,rubric,evidence["build_ok"])})
        if evolution:
            manifest["checkpoints"][-1]["rubric_version"] = 0
        manifest["champion"] = str(champion)
        write_json(run/"manifest.json", manifest)
        for round_index in range(1, cfg["loop"]["rounds"] + 1):
            if evolution and evolution_cfg["verifiability"] and probation_rubric(evolution.current) is not None:
                # Probation criteria the champion evidence cannot settle get their own diagnostic probes so the stage
                # can observe them. The probes join the supplemental suite (candidates replay them too) and the
                # champion gate review is refreshed on the extended evidence, keeping gate comparisons symmetric.
                probation = probation_rubric(evolution.current)
                shadow = evolution.shadow_review(agents, task, champion_evidence)
                if shadow is not None and any(f.status == "insufficient_evidence" for f in shadow.findings):
                    # rubric_evolution.probation_probes > 0: probation probes have their own budget (the gate diagnosis
                    # usually spends the shared one in rounds 1-2); all supplemental probes still dedupe the plan.
                    own = evolution_cfg["probation_probes"]
                    gate_supplemental, probation_supplemental = probation_split(supplemental_probes)
                    _, extended, added_probation, record_probation = pre_edit_diagnose(
                        journal, agents, task, probation, shadow, champion_evidence, champion,
                        probes + gate_supplemental if own else probes,
                        probation_supplemental if own else supplemental_probes, round_index,
                        run/f"preedit_probation_{round_index:03d}",
                        probation_policy(diagnostic_cfg, own) if own else diagnostic_cfg, evaluate, tag="probation")
                    if added_probation:
                        from .selection import _merge
                        supplemental_probes.extend(added_probation)
                        champion_evidence = extended
                        champion_evidence_path = Path(record_probation["effective_evidence"])
                        fresh = agents.review(task, rubric, champion_evidence)
                        champion_review, conflicts = _merge(champion_guard_review, fresh, {c.id for c in rubric.criteria})
                        champion_guard_review = retain_confirmed_review(champion_guard_review, champion_review,
                            {"pending_reason": "probation_probe_conflict" if conflicts else None})
                        champion_unresolved.update(conflicts)
            # Missing observations trigger Player work before Designer/Developer can edit source.
            # With an own probation budget, probation probes do not count against the gate diagnosis budget.
            own_probation = evolution is not None and evolution_cfg["probation_probes"] > 0
            gate_supplemental, probation_supplemental = probation_split(supplemental_probes)
            champion_review, champion_evidence, added, preedit = pre_edit_diagnose(
                journal,agents,task,rubric,champion_review,champion_evidence,champion,
                probes + probation_supplemental if own_probation else probes,
                gate_supplemental if own_probation else supplemental_probes,
                round_index,run/f"preedit_{round_index:03d}",diagnostic_cfg,evaluate,
                required_criteria=champion_unresolved)
            if added:
                supplemental_probes.extend(added)
                champion_evidence_path = Path(preedit["effective_evidence"])
                champion_unresolved.difference_update(f.criterion_id for f in champion_review.findings
                    if f.status != "insufficient_evidence" and f.criterion_id not in preedit["conflicts"])
                champion_unresolved.update(preedit["conflicts"])
                champion_guard_review = retain_confirmed_review(champion_guard_review,champion_review,
                    {"pending_reason":"pre_edit_conflict" if preedit["conflicts"] else None})
            write_json(run/"supplemental_probes.json",[p.model_dump() for p in supplemental_probes])
            manifest.update(champion_effective_evidence=str(champion_evidence_path),
                            supplemental_probe_count=len(supplemental_probes))
            unknown = sorted({f.criterion_id for f in champion_review.findings if f.status == "insufficient_evidence"} | champion_unresolved)
            failures = [f.criterion_id for f in champion_review.findings if f.status == "fail"]
            unobserved = []
            # quality rounds - unless a CORE/hard criterion fails, every round extends CONTENT or ART; criteria
            # still unobserved stay with the evidence agent instead of becoming "make it visible" targets.
            quality = bool(cfg["loop"].get("quality_rounds"))
            if not quality and champion_evidence["build_ok"] and unknown and not failures and cfg["loop"].get("unknown_targets"):
                # Diagnosis has run this round; what is still unobserved becomes an implementation target.
                unobserved = unknown
                manifest.setdefault("unobserved_target_rounds", []).append({"round": round_index, "criteria": unknown,
                    "diagnostic_state": preedit["state"]})
            elif not quality and champion_evidence["build_ok"] and unknown and not failures:
                manifest.update(stop_reason="pre_edit_evidence_insufficient",pending_pre_edit={
                    "round":round_index,"criteria":unknown,"diagnostic_state":preedit["state"],
                    "diagnostic":str(run/f"preedit_{round_index:03d}/diagnostic.json")})
                write_json(run/"issues.json",{"champion_findings":champion_review.model_dump(),
                    "champion_confirmed_findings":champion_guard_review.model_dump(),"attempt_history":history,
                    "pending_pre_edit":manifest["pending_pre_edit"]})
                break
            reuse = parent is not None and not staged_resume and all((parent/name).exists() for name in
                (f"projects/round_{round_index:03d}",f"design_{round_index:03d}.json",f"edit_{round_index:03d}.json"))
            if targets and not reuse:
                # refresh the target list on the champion's evidence (one proposal + one review call).
                targets.update(agents, task, rubric, round_index, champion_evidence,
                               previous=manifest["checkpoints"][-1] if manifest["checkpoints"] else None)
            # expansion round: one larger CONTENT/ART extension instead of a single repair (same rule in every arm).
            expansion = expansion_target(1 if quality else int(cfg["loop"].get("expansion_every", 0)), round_index,
                                         champion_review, champion_evidence, rubric, full_deepen=quality,
                                         **({"targets": targets.open_items()} if targets else {}),
                                         # targets.art_first: ART first, then alternating with CONTENT
                                         **({"prefer": preferred_category([e["category"] for e in
                                                                            manifest.get("expansion_rounds", [])])}
                                            if targets and targets.policy["art_first"] else {}))
            if expansion:
                if unobserved and manifest.get("unobserved_target_rounds", [{}])[-1].get("round") == round_index:
                    manifest["unobserved_target_rounds"].pop()   # the expansion round replaces the unobserved targets
                unobserved = []
            probation_targets = None
            # quality rounds keep probation repair (failing probation criteria of the round's category are eligible).
            if (evolution and evolution_cfg["probation_repair"] and not unobserved and (not expansion or quality) and not reuse
                    and probation_rubric(evolution.current) is not None):
                # Failing probation criteria are eligible Designer targets; acceptance still uses the gate rubric.
                probation_shadow = evolution.shadow_review(agents, task, champion_evidence)
                failing = [f for f in (probation_shadow.findings if probation_shadow else []) if f.status == "fail"]
                if failing:
                    failing_ids = {f.criterion_id for f in failing}
                    probation_targets = {"criteria": [c.model_dump() for c in probation_rubric(evolution.current).criteria
                                                      if c.id in failing_ids],
                                         "findings": [f.model_dump() for f in failing]}
            design = DesignBrief.model_validate(read_json(parent/f"design_{round_index:03d}.json")) if reuse else agents.design(task, rubric, champion_review, champion_evidence, history,
                **({"unobserved": unobserved} if unobserved else {}),
                **({"probation": probation_targets} if probation_targets else {}),
                **({"expansion": expansion} if expansion else {}), **({"quality": True} if quality else {}),
                **({"targets": targets.offer()} if targets and expansion and expansion.get("targets") else {}))
            chosen_targets = sorted(set(design.criterion_ids) & targets.ids()) if targets else []
            if targets:
                targets.choose(round_index, design.criterion_ids)
            if expansion:
                manifest.setdefault("expansion_rounds", []).append({"round": round_index, **expansion,
                    "chosen": sorted(design.criterion_ids)})
            if probation_targets:
                offered = sorted(c["id"] for c in probation_targets["criteria"])
                manifest.setdefault("probation_repair_rounds", []).append({"round": round_index, "offered": offered,
                    "chosen": sorted(set(design.criterion_ids) & set(offered))})
            write_json(run/f"design_{round_index:03d}.json", design.model_dump())
            exploration_probes = []
            discovery_feedback = None
            developer_evidence = champion_evidence
            if cfg.get("selection", {}).get("exploration", False):
                champion_scenarios = project_scenarios(champion) if cfg.get("scenarios", {}).get("enabled") else []
                exploration = agents.plan(task, rubric, champion_evidence,
                    {"design": design.model_dump(), "previous_attempts": history[-5:]},
                    **({"scenarios": champion_scenarios} if champion_scenarios else {}))
                exploration_probes, exploration_allocation = allocate_exploration(probes, exploration.probes, cfg["runtime"])
                exploration_probes = [p.model_copy(update={"id":f"r{round_index:03d}-"+p.id[:50]}) for p in exploration_probes]
                exploration_allocation["selected"] = [p.model_dump() for p in exploration_probes]
                write_json(run/f"exploration_selection_{round_index:03d}.json", exploration_allocation)
                write_json(run/f"exploration_plan_{round_index:03d}.json", [p.model_dump() for p in exploration_probes])
                if exploration_probes:
                    incumbent_discovery = evaluate(f"explore.{round_index:03d}.incumbent",champion, exploration_probes,
                        run/f"explore_{round_index:03d}/incumbent")
                    discovery_feedback = agents.review(task, rubric, incumbent_discovery).model_dump()
                    write_json(run/f"explore_{round_index:03d}/incumbent_review.json", discovery_feedback)
                    developer_evidence = developer_handoff(champion_evidence,incumbent_discovery,
                        discovery_feedback,run/f"handoff_{round_index:03d}",cfg["api"]["max_images"],
                        visual=cfg.get("evaluation",{}).get("visual",True))
            candidate = run / f"projects/round_{round_index:03d}"
            feedback = {"round": round_index, "design": design.model_dump(), "review": champion_review.model_dump(),
                        "rubric": rubric.model_dump(), "discovery": discovery_feedback, "recent_attempts": history[-5:],
                        "observed_failure_ids":failures,"unknown_ids":unknown,
                        "player_contract":{k:native_suite["policy"][k] for k in ("state_mode","bindings")} if native_suite else None,
                        "evidence_instruction":"Repair observed failures. Unknown criteria need observations, not speculative edits."
                            if not unobserved else "No observed failures remain. Implement or complete the design's unobserved "
                            "requirement and make it clearly visible (HUD/feedback/transitions), reachable in normal play and via a "
                            "declared scenario if it occurs late. Keep all verified behavior intact.",
                        **({"unobserved_targets": unobserved} if unobserved else {})}
            if expansion:
                feedback["expansion"] = expansion
                feedback["evidence_instruction"] = ("Expansion round: implement the design's extension of "
                    f"{expansion['category']} as fully as the session allows, reachable in normal play and visible on screen "
                    "(declare a scenario for late content). Keep all verified behavior intact.")
            if quality:
                feedback["quality"] = True
                feedback["evidence_instruction"] += (" Quality round: improve what the player sees and plays; never add "
                    "test hooks, debug or state text, labels or on-screen evidence displays as the improvement.")
            if probation_targets and set(design.criterion_ids) & {c["id"] for c in probation_targets["criteria"]}:
                feedback["probation_targets"] = probation_targets
                feedback["probation_note"] = ("The design targets a probation criterion: an adaptive refinement of a task "
                    "requirement that the current game fails. Implement it so its required evidence becomes visible, and "
                    "keep every gate criterion intact; acceptance is still decided by the gate rubric.")
            if chosen_targets:
                feedback["target_buffer"] = {"criteria": targets.criteria_for(chosen_targets)}
                feedback["evidence_instruction"] += (" The design targets entries of this run's target list: "
                    "concrete additions the current game lacks. Build them into normal play, visible on screen, and "
                    "keep every rubric criterion intact; acceptance is still decided by the gate rubric.")
            codex_folder = run / f"codex_dev_{round_index:03d}"
            def build_candidate():
                abandon(candidate)
                copy_project(parent/f"projects/round_{round_index:03d}" if reuse else champion,candidate)
                if developer_cfg["engine"] == "codex" and not reuse:
                    # a Codex CLI session edits the copy in place; build check and repairs follow as usual.
                    def round_qa(game, notes, session, out):
                        # inner loop: QA of one Codex session (build, QA-trace replays, checker); never used by selection.
                        return run_qa(agents, task, design, game, notes, out, cfg,
                                      visual=cfg.get("evaluation", {}).get("visual", True),
                                      workers=showcase_policy(cfg)["replay_workers"])
                    record = codex_develop(task, candidate, feedback, agents.frames(developer_evidence), cfg, codex_folder,
                                           ledger=gateway.ledger,
                                           qa=round_qa if developer_cfg["max_sessions"] > 1 else None)
                    edit = Development(rationale=("Codex developer session (" + str(codex_folder.relative_to(run))
                                                  + "/record.json): " + record["final_message"])[:20000])
                else:
                    edit = Development.model_validate(read_json(parent/f"edit_{round_index:03d}.json")) if reuse else agents.develop(task, candidate, feedback, developer_evidence,
                        **({"assets": asset_context} if asset_context else {}))
                write_json(run / f"edit_{round_index:03d}.json", edit.model_dump())
                apply_edits(candidate, edit.edits)
                if edit.assets:
                    apply_copies(candidate, edit.assets, asset_context["packs"] if asset_context else [])
                if not reuse:
                    compile_repair(candidate, edit, f"round_{round_index:03d}")
                return {"project_hash":project_hash(candidate)}
            journal.call(f"source.round.{round_index:03d}",
                {"incumbent_hash":project_hash(champion),"feedback":feedback,"developer_evidence_digest":developer_evidence["integrity"]["digest"]},build_candidate,
                artifacts=[candidate,run/f"edit_{round_index:03d}.json"]+([run/"build_checks"/f"round_{round_index:03d}"] if build_repairs else [])
                    +([codex_folder] if developer_cfg["engine"] == "codex" else []))
            if developer_cfg["engine"] == "codex":
                # Codex tokens bypass the pipeline ledger; the manifest sums them per round (also after a staged resume).
                record = read_json(codex_folder / "record.json")
                manifest.setdefault("codex_developer", []).append({"round": round_index, "usage": record["usage"],
                    "changed_files": {k: len(v) for k, v in record["changed_files"].items()},
                    "sessions": len(record["sessions"]), "timeout": record["sessions"][-1]["timeout"],
                    **({"inner_loop": {k: record["inner_loop"][k] for k in ("codex_seconds", "stop_reason")}
                        | {"sessions": len(record["inner_loop"]["steps"]),
                           "qa": [s.get("qa") for s in record["inner_loop"]["steps"] if s.get("qa")]},
                        "source_size": record["source_size"]} if record.get("inner_loop", {}).get("contract") else {})})
            evidence_dir = run / f"evidence_{round_index:03d}"
            max_probes = cfg["runtime"]["max_probes"]
            batches = [(offset, supplemental_probes[offset:offset+max_probes])
                       for offset in range(0, len(supplemental_probes), max_probes)]
            def batch_folder(offset):
                return run/f"supplemental_{round_index:03d}"/f"batch_{offset:03d}"
            def batch_evaluation(offset, batch):
                return evaluate(f"supplemental.{round_index:03d}.{offset:03d}", candidate, batch, batch_folder(offset))
            observed = {}
            if parallel_observation:
                # every observation of this candidate at once; errors surface below in the sequential order.
                observed = concurrently({"anchor": lambda: evaluate(f"replay.round.{round_index:03d}", candidate,
                                                                    probes, evidence_dir),
                                         **({"native": lambda: native_episodes(f"round_{round_index:03d}", candidate)}
                                            if native_suite is not None else {}),
                                         **{("batch", offset): (lambda offset=offset, batch=batch:
                                                                batch_evaluation(offset, batch))
                                            for offset, batch in batches}})
                candidate_evidence = settled(observed["anchor"])
            else:
                candidate_evidence = evaluate(f"replay.round.{round_index:03d}",candidate, probes, evidence_dir)
            candidate_evidence_path=evidence_dir/"evidence.json"
            candidate_evidence, candidate_evidence_path, repaired_partner = observe_native(
                f"round_{round_index:03d}",candidate,candidate_evidence,candidate_evidence_path,
                partner=(champion,champion_evidence), prefetched=observed.get("native"))
            if repaired_partner:
                from .selection import _merge
                champion_evidence,champion_evidence_path=repaired_partner
                fresh=agents.review(task,rubric,champion_evidence)
                # Old definitive findings remain guards; strategy changes cannot erase regressions.
                champion_review,conflicts=_merge(champion_guard_review,fresh,{c.id for c in rubric.criteria})
                champion_guard_review=retain_confirmed_review(champion_guard_review,champion_review,
                    {"pending_reason":"policy_repair_conflict" if conflicts else None})
                champion_unresolved.update(conflicts)
                write_json(run/"player_repairs"/f"round_{round_index:03d}"/"incumbent_review.json",
                           champion_review.model_dump())
            # Carry forward the incumbent's supplemental suite so observation coverage stays symmetric.
            for offset, batch in batches:
                folder=batch_folder(offset)
                extra=settled(observed[("batch", offset)]) if parallel_observation else batch_evaluation(offset, batch)
                # Outside the batch folder: that folder is the stage's sealed artifact set, and a file added
                # after the stage completed made every staged resume fail the artifact integrity check.
                candidate_evidence_path=folder.parent/f"merged_{offset:03d}.json"
                candidate_evidence=combine(candidate_evidence,extra,candidate_evidence_path)
            # the candidate also replays the incumbent's first showcase demos (paired evidence).
            candidate_evidence, candidate_evidence_path = observe_showcase(journal, gateway, cfg, task,
                f"round_{round_index:03d}", candidate, candidate_evidence, candidate_evidence_path, run,
                incumbent=champion_evidence, **({"highlights": targets.highlights(chosen_targets),
                                                 **({"core_demo": True} if targets.policy["core_demo"] else {}),
                                                 **({"end_state_demo": True} if targets.policy["end_state_demo"] else {})}
                                               if targets and targets.highlights(chosen_targets) else {}))
            paired = (candidate_evidence.get("showcase") or {}).get("carried")
            if paired:   # how many of the incumbent's showcase scripts still play on the candidate
                manifest.setdefault("paired_showcase", []).append({"round": round_index, "carried": len(paired),
                    "played": sum(1 for c in paired.values() if c.get("ok")),
                    "failed": sorted(n for n, c in paired.items() if not c.get("ok"))})
            if evidence_traces:   # the candidate replays the carried evidence-agent scripts (the incumbent has them)
                candidate_evidence, candidate_evidence_path = replay_carried(journal, cfg, task,
                    f"round_{round_index:03d}", candidate, candidate_evidence, candidate_evidence_path, run,
                    evidence_traces, evidence_cfg)
            candidate_review = agents.review(task, rubric, candidate_evidence)
            review_path = run / f"review_{round_index:03d}.json"
            write_json(review_path, candidate_review.model_dump())
            # Raw reviews remain immutable. Selection uses separately recorded rechecks.
            load_evidence(champion_evidence_path)
            load_evidence(candidate_evidence_path)
            if lean:
                # accept_all decides without rechecks; the raw reviews stand.
                resolved_previous, resolved_candidate = champion_guard_review, candidate_review
                recheck = skipped_recheck(run/f"recheck_{round_index:03d}", champion_guard_review, candidate_review)
            else:
                resolved_previous, resolved_candidate, recheck = adjudicate(
                    agents, task, rubric, champion_guard_review, candidate_review, champion_evidence, candidate_evidence,
                    run/f"recheck_{round_index:03d}", required_criteria=champion_unresolved)
            preliminary, preliminary_reason=select_development(resolved_previous,resolved_candidate,rubric,
                candidate_evidence["build_ok"],cfg["loop"]["min_gain"],recheck)
            diagnostic_path=run/f"diagnostic_{round_index:03d}"/"diagnostic.json"
            diagnostic={"protocol":DIAGNOSTIC_PROTOCOL,"state":LEAN_STATE if lean else "confirmed_failure_not_retested",
                        "new_probes":[]}
            if not lean and preliminary_reason not in {"previously_passing_criterion_regressed","new_hard_failure","build_or_runtime_failed"}:
                if evidence_cfg["active"]:
                    # an evidence agent writes official replay scripts for the undecided criteria; both
                    # versions replay them, then the same fresh reviews and adjudication as for planner probes.
                    (resolved_previous,resolved_candidate,effective_old,effective_new,added_traces,recheck,diagnostic)=acquire(
                        journal,agents,task,rubric,resolved_previous,resolved_candidate,champion_evidence,candidate_evidence,
                        champion,candidate,evidence_traces,round_index,diagnostic_path.parent,cfg,evidence_cfg,recheck,
                        raw_old=champion_guard_review,raw_new=candidate_review,ledger=gateway.ledger)
                    added_probes=[]
                    if added_traces:
                        evidence_traces.update(added_traces)
                        write_json(run/"evidence_traces.json",evidence_traces)
                else:
                    (resolved_previous,resolved_candidate,effective_old,effective_new,added_probes,recheck,diagnostic)=active_diagnose(
                        journal,agents,task,rubric,resolved_previous,resolved_candidate,champion_evidence,candidate_evidence,
                        champion,candidate,probes,supplemental_probes,round_index,diagnostic_path.parent,
                        diagnostic_cfg,evaluate,recheck,raw_old=champion_guard_review,raw_new=candidate_review)
                    added_traces={}
                if added_probes:
                    supplemental_probes.extend(added_probes)
                if added_probes or added_traces:
                    champion_evidence,evidence_for_candidate=effective_old,effective_new
                    champion_evidence_path=diagnostic_path.parent/"merged_incumbent.json"
                    champion_review=resolved_previous
                    candidate_evidence=evidence_for_candidate
                    candidate_evidence_path=diagnostic_path.parent/"merged_candidate.json"
            else:
                write_json(diagnostic_path,diagnostic)
            write_json(run/"supplemental_probes.json",[p.model_dump() for p in supplemental_probes])
            for cid in recheck["criterion_ids"]:
                if recheck.get("state") in ("confirmed", "unresolved"):
                    if cid in recheck["conflicts"].get("incumbent", []):
                        champion_unresolved.add(cid)
                    elif not recheck.get("identical_observations_conflict"):
                        champion_unresolved.discard(cid)
            champion_guard_review=retain_confirmed_review(champion_guard_review,resolved_previous,recheck)
            accept, reason = select_development(resolved_previous, resolved_candidate, rubric,
                candidate_evidence["build_ok"], cfg["loop"]["min_gain"], recheck)
            if not accept and reason=="no_verified_gain" and any(f.status=="insufficient_evidence"
                    for r in (resolved_previous,resolved_candidate) for f in r.findings):
                reason="diagnostic_evidence_insufficient"
            raw_review_path = review_path
            review_path = run/f"resolved_review_{round_index:03d}.json"
            write_json(review_path, resolved_candidate.model_dump())
            candidate_review = resolved_candidate
            incumbent_hash, candidate_hash = project_hash(champion), project_hash(candidate)
            comparison_path = None
            discovery_check_path = None
            non_inferior = (not accept and bool(cfg.get("selection", {}).get("non_inferiority"))
                            and candidate_evidence["build_ok"]
                            and non_inferior_eligible(reason, resolved_previous, resolved_candidate, rubric))
            if incumbent_hash == candidate_hash and (accept or reason == "no_verified_gain" or non_inferior):
                accept, reason, non_inferior = False, "unchanged_content", False
            # A paired, independently evidenced improvement can break a tied coarse rubric score.
            eligible = accept or reason == "no_verified_gain" or non_inferior
            if cfg.get("selection", {}).get("paired", True) and eligible:
                load_evidence(champion_evidence_path)
                left, right = champion_evidence, candidate_evidence
                if exploration_probes:
                    candidate_discovery = evaluate(f"explore.{round_index:03d}.candidate",candidate, exploration_probes,
                        run/f"explore_{round_index:03d}/candidate")
                    candidate_discovery_review = agents.review(task, rubric, candidate_discovery)
                    write_json(run/f"explore_{round_index:03d}/candidate_review.json", candidate_discovery_review.model_dump())
                    # Extra observations must pass the same regression/hard gates before A/B can promote.
                    from .schema import Review
                    discovery_old, discovery_new, discovery_recheck = adjudicate(
                        agents, task, rubric, Review.model_validate(discovery_feedback), candidate_discovery_review,
                        incumbent_discovery, candidate_discovery, run/f"explore_{round_index:03d}/recheck")
                    discovery_accept, discovery_reason = select_development(
                        discovery_old, discovery_new, rubric, candidate_discovery["build_ok"],
                        cfg["loop"]["min_gain"], discovery_recheck)
                    discovery_allowed = discovery_accept or discovery_reason == "no_verified_gain"
                    discovery_check_path = str(run/f"explore_{round_index:03d}/selection.json")
                    write_json(discovery_check_path, {"protocol":SELECTION_PROTOCOL,
                        "allowed":discovery_allowed,"reason":discovery_reason,
                        "hard_gate":release_gate(discovery_new,rubric,candidate_discovery["build_ok"]),
                        "recheck":str(run/f"explore_{round_index:03d}/recheck/recheck.json")})
                    if not discovery_allowed:
                        accept, reason = False, discovery_reason
                    def merged(anchor, discovery):
                        require_evaluable(anchor)
                        require_evaluable(discovery)
                        out = deepcopy(anchor)
                        out.pop("integrity", None)
                        out["probes"] += discovery["probes"]
                        out["frames"] += discovery["frames"]
                        out["build_ok"] = anchor["build_ok"] and discovery["build_ok"]
                        out["evaluation_valid"] = True
                        if not discovery["build_ok"]:
                            out["status"] = discovery.get("status", "game_runtime_failed")
                        return out
                    left, right = merged(left, incumbent_discovery), merged(right, candidate_discovery)
                    seal(left, run/f"explore_{round_index:03d}/paired_incumbent.json")
                    seal(right, run/f"explore_{round_index:03d}/paired_candidate.json")
                if exploration_probes and not discovery_allowed:
                    pass  # Preserve the hard/regression/pending decision; A/B cannot override it.
                elif right["build_ok"] and candidate_hash != incumbent_hash:
                    pair_dir = run/f"comparison_{round_index:03d}"
                    records = journal.call(f"comparison.{round_index:03d}",
                        {"incumbent":incumbent_hash,"candidate":candidate_hash,
                         "left":left,"right":right,"rubric":rubric.model_dump()},
                        lambda:compare_pair(agents, task, rubric, incumbent_hash, left, candidate_hash, right, pair_dir),
                        artifacts=[pair_dir])
                    pair_accept, pair_reason = pair_outcome(records, candidate_hash, incumbent_hash)
                    rubric_gain = accept
                    if non_inferior:
                        accept, reason = non_inferior_outcome(reason, pair_accept, pair_reason)
                    else:
                        # Keep the familiar no-gain label for an uncontroversial pairwise tie.
                        if not (reason == "no_verified_gain" and pair_reason == "no_pairwise_preference"):
                            reason = pair_reason
                        accept = pair_accept
                        if (not accept and rubric_gain and pairwise_tie(records)
                                and cfg.get("selection", {}).get("rubric_gain_breaks_ties")):
                            accept, reason = True, TIE_REASON   # verified rubric gain, both orders tie
                    if cfg.get("selection", {}).get("relaxed_acceptance"):
                        # limited relaxation: A/B not leaning to the incumbent + no hard/CORE regression.
                        accept, reason = relaxed_outcome(accept, reason, records, candidate_hash, incumbent_hash,
                            resolved_previous, resolved_candidate, rubric, right["build_ok"], bool(expansion),
                            allowed=relaxed_limit is None or round_index <= relaxed_limit)
                    comparison_path = str(pair_dir/"comparison.json")
                else:
                    accept, reason = False, "unchanged_content" if right["build_ok"] else "failed_discovery"
            # lenient / accept_all rewrite the final decision; standard leaves it unchanged.
            accept, reason = mode_outcome(sel_mode, accept, reason, resolved_previous, resolved_candidate, rubric,
                candidate_evidence["build_ok"], cfg["loop"]["min_gain"], candidate_hash, incumbent_hash)
            entry = {"name":f"round_{round_index:03d}", "project":str(candidate), "project_hash":candidate_hash,
                "evidence":str(candidate_evidence_path), "review":str(review_path),
                "anchor_evidence":str(evidence_dir/"evidence.json"),"diagnostic":str(diagnostic_path),
                "observation_scope":{"frozen_probe_hash":digest([p.model_dump() for p in probes]),
                                     "supplemental_probe_count":len(supplemental_probes),
                                     "native_suite_hash":native_suite["suite_hash"] if native_suite else None},
                "score":score(candidate_review,rubric,candidate_evidence["build_ok"]), "accepted":accept,
                "reason":reason, "selection_status":decision_status(accept, reason),
                "raw_review":str(raw_review_path), "recheck":str(run/f"recheck_{round_index:03d}/recheck.json"),
                "hard_gate":release_gate(candidate_review,rubric,candidate_evidence["build_ok"]),
                "comparison":comparison_path, "discovery_check":discovery_check_path, "objective":design.objective}
            if targets:
                entry["targets"] = {"chosen": chosen_targets, "open": len(targets.ids())}
                targets.result(round_index, accept, reason)
            if evolution:
                entry["rubric_version"] = evolution.current.version
                evolution.record_round(agents, task, round_index,
                    (champion_evidence_path, champion_evidence, resolved_previous),
                    (candidate_evidence_path, candidate_evidence, candidate_review), design, accept, reason,
                    recheck=recheck)
            manifest["checkpoints"].append(entry)
            append_json(run/"events.jsonl", {"time":now(), **entry})
            history.append({"round":round_index,"design":design.model_dump(),"accepted":accept,
                            "reason":reason,"selection_status":entry["selection_status"],
                            "recheck_state":recheck["state"],"review":candidate_review.model_dump(),"discovery":discovery_feedback})
            if accept:
                champion, champion_review, champion_evidence = candidate, candidate_review, candidate_evidence
                champion_evidence_path = candidate_evidence_path
                champion_guard_review = candidate_review
                champion_round = round_index
                champion_unresolved.clear()
            manifest["champion"] = str(champion)
            manifest["champion_effective_evidence"]=str(champion_evidence_path)
            manifest["supplemental_probe_count"]=len(supplemental_probes)
            manifest["hard_gate"] = release_gate(champion_review,rubric,champion_evidence["build_ok"],champion_unresolved)
            # Pending evidence is not an unsuccessful repair or proof of saturation.
            manifest["champion_trace"].append({"round":round_index,
                "champion":None if entry["selection_status"] == "pending" else champion_round,
                "retained_champion":champion_round, "selection_status":entry["selection_status"]})
            stop = value_stop(manifest["champion_trace"], cfg["loop"]["patience"], task.id)
            manifest["saturation"] = {"saturated":stop.saturated,"first_round":stop.round if stop.saturated else None,
                                      "mode":cfg.get("selection",{}).get("saturation","live")}
            write_json(run/"issues.json", {"frozen_rubric_hash":digest(rubric.model_dump()),
                "champion_findings":champion_review.model_dump(),
                "champion_confirmed_findings":champion_guard_review.model_dump(),"attempt_history":history,
                "pending_reviews":[{"round":h["round"],"reason":h["reason"]} for h in history if h["selection_status"] == "pending"]})
            write_json(run/"manifest.json", manifest)
            if reason == "review_recheck_budget_exhausted" or diagnostic.get("state")=="api_budget_exhausted":
                manifest["stop_reason"] = "diagnostic_budget_exhausted" if diagnostic.get("state")=="api_budget_exhausted" else reason
                break
            if stop.saturated and cfg.get("selection",{}).get("saturation","live") == "live":
                break
            if evolution and round_index % evolution_cfg["every_rounds"] == 0 and round_index < cfg["loop"]["rounds"]:
                # Stage boundary: decide probation groups, then propose; the gate changes only on promotion.
                change = evolution.step(agents, task, round_index, champion_evidence, champion_evidence_path,
                                        champion_review=champion_review)
                if change["gate_changed"]:
                    rubric = evolution.gate()
                    champion_review = rebase_review(champion_review, rubric, change["promoted_findings"])
                    champion_guard_review = rebase_review(champion_guard_review, rubric, change["promoted_findings"])
                    champion_unresolved &= {c.id for c in rubric.criteria}
                    manifest["hard_gate"] = release_gate(champion_review,rubric,champion_evidence["build_ok"],champion_unresolved)
                manifest["rubric_evolution"].update(evolution.summary())
                write_json(run/"rubric_active.json", rubric.model_dump())
                write_json(run/"manifest.json", manifest)
        if retro_cfg["enabled"]:
            # the final champion against the base and the latest earlier accepted versions on paired
            # evidence; an earlier version replaces it only if both blind orders prefer it. Export uses final_choice.
            manifest["final_choice"] = choose_final(journal, agents, cfg, task, rubric, run, manifest["checkpoints"],
                                                    champion, champion_evidence, retro_cfg)
            write_json(run/"manifest.json", manifest)
        if targets:
            targets.finalize(agents, task, champion_evidence)
            manifest["targets"].update(targets.summary())
        if evolution:
            manifest["rubric_evolution"].update(evolution.finalize(agents, task, manifest["checkpoints"][0]["evidence"],
                champion_review, champion_evidence["build_ok"], manifest["checkpoints"][0]["score"]))
        manifest.update(status="completed",completed_at=now(),api_calls=gateway.calls+(manifest.get("parent_api_calls",0) if not staged_resume else 0),
            api_calls_this_resume=gateway.calls-spent_before if parent else None,
            final_score=score(champion_review,rubric,champion_evidence["build_ok"]),
            initial_score=manifest["checkpoints"][0]["score"],
            hard_gate=release_gate(champion_review,rubric,champion_evidence["build_ok"],champion_unresolved),
            pending_review_count=sum(h["selection_status"] == "pending" for h in history)+int(bool(manifest.get("pending_pre_edit"))))
        write_json(run/"manifest.json", manifest)
        report(run, manifest)
        return run, manifest
    except Exception as exc:
        if isinstance(exc, EvaluationError):
            manifest.update(failure_type="evaluation_error", evaluation_status=exc.status)
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", completed_at=now(),
            api_calls=gateway.calls+(manifest.get("parent_api_calls",0) if not staged_resume else 0),api_calls_this_resume=gateway.calls-spent_before if parent else None)
        write_json(run/"manifest.json", manifest)
        report(run, manifest)
        raise
    finally:
        journal.close()


def benchmark_tasks():
    bench = ROOT / "upstream/gamecraft-bench/tasks"
    return sorted(path.parent.name for path in bench.glob("*/instruction.md") if path.parent.name != "example")

def import_benchmark(name):
    if name not in benchmark_tasks():
        raise ValueError("Unknown GameCraft task (example is a template, not a benchmark task)")
    bench = ROOT / "upstream/gamecraft-bench/tasks"
    source = contained(bench, name)
    instruction = source / "instruction.md"
    if not instruction.is_file():
        raise ValueError("Unknown GameCraft task")
    # Only public instructions are imported. tests/rubric.json is deliberately not read.
    task = Task(id="gamecraft-" + name, specification=instruction.read_text())
    destination = ROOT / "data/tasks" / (task.id + ".json")
    if destination.exists():
        raise FileExistsError("Task already imported")
    write_json(destination, task.model_dump())
    return destination
