from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")

InputKey = Literal["wait", "left", "right", "up", "down", "enter", "space", "r", "escape", "mouse_left", "mouse_move", "w", "a", "s", "d", "q", "e", "f", "shift", "ctrl", "tab", "1", "2", "3", "4", "5"]

class Action(Strict):
    key: InputKey = "wait"
    keys: list[InputKey] = Field(default_factory=list, max_length=8)
    frames: int = Field(ge=1, le=240)
    x: int = Field(default=320, ge=0, le=1279, description="Logical viewport x; new execution requires 0..639. Legacy artifacts remain readable.")
    y: int = Field(default=180, ge=0, le=719, description="Logical viewport y; new execution requires 0..359. Legacy artifacts remain readable.")

class Probe(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,60}$")
    purpose: str
    actions: list[Action] = Field(min_length=1, max_length=30,
        description="Executable action sequence. The SUM of frames across ALL actions must be at most 450 (15 seconds at 30 FPS).")
    seed: int = Field(default=42, ge=0)
    scenario: str | None = Field(default=None, pattern=r"^[a-z0-9_-]{1,40}$",
        description="Optional named game scenario (declared in scenarios.json) to start from instead of the title screen")

    @model_validator(mode="after")
    def bound(self):
        if sum(a.frames for a in self.actions) > 450:
            raise ValueError("Probe exceeds 450 frames")
        return self

    @model_serializer(mode="wrap")
    def _omit_default_scenario(self, handler):
        # Probes without a scenario keep their original serialization (hashes, frozen suites).
        data = handler(self)
        if isinstance(data, dict) and data.get("scenario") is None:
            data.pop("scenario", None)
        return data

class Task(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    specification: str = Field(min_length=10)
    initial_project: str | None = None
    probes: list[Probe] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def unique_probes(self):
        if len({p.id for p in self.probes}) != len(self.probes):
            raise ValueError("Duplicate probe IDs")
        return self

class Criterion(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,60}$")
    description: str
    requirement: str
    evidence_required: str
    weight: float = Field(gt=0, le=100)
    hard: bool = False

class Rubric(Strict):
    criteria: list[Criterion] = Field(min_length=1, max_length=20)
    probes: list[Probe] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def unique(self):
        if len({c.id for c in self.criteria}) != len(self.criteria):
            raise ValueError("Duplicate rubric IDs")
        if len({p.id for p in self.probes}) != len(self.probes):
            raise ValueError("Duplicate probe IDs")
        return self

class Stage(Strict):
    operation: Literal["extract_constraints", "analyze_transitions", "prioritize_risks", "draft_criteria", "audit_coverage", "audit_observability", "emit_rubric"]
    instruction: str = Field(min_length=10, max_length=6000)

class Genome(Strict):
    version: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,60}$")
    stages: list[Stage] = Field(min_length=1, max_length=6)

    @model_validator(mode="after")
    def terminal(self):
        if self.stages[-1].operation != "emit_rubric":
            raise ValueError("Last stage must emit_rubric")
        if any(s.operation == "emit_rubric" for s in self.stages[:-1]):
            raise ValueError("Only the last stage can emit a rubric")
        return self

class FileEdit(Strict):
    path: str
    content: str | None = Field(max_length=150000)

class AssetCopy(Strict):
    source: str = Field(min_length=3, max_length=400, description="Exact entry from asset_library.files")
    destination: str = Field(min_length=3, max_length=200, description="Project path under assets/, same extension")

class AssetSelection(Strict):
    pack_ids: list[str] = Field(default_factory=list, max_length=12)
    rationale: str = Field(min_length=5, max_length=2000)

class Development(Strict):
    rationale: str
    edits: list[FileEdit] = Field(default_factory=list, max_length=30,
        description="Only allowed game-source file edits. Return an empty list when no justified code change is available; never create documentation to claim a gameplay improvement.")
    assets: list[AssetCopy] = Field(default_factory=list, max_length=60,
        description="Copies from the read-only asset library into assets/; only when an asset_library is supplied")

    @model_serializer(mode="wrap")
    def _omit_empty_assets(self, handler):
        # Runs without the asset library keep their artifacts byte-identical.
        data = handler(self)
        if isinstance(data, dict) and not data.get("assets"):
            data.pop("assets", None)
        return data

class Finding(Strict):
    criterion_id: str
    status: Literal["pass", "fail", "insufficient_evidence"]
    evidence_ids: list[str] = Field(default_factory=list)
    explanation: str

class UnmappedIssue(Strict):
    """A concretely observed problem that no current criterion covers. Never scored; feeds the failure archive."""
    summary: str = Field(min_length=5, max_length=600)
    evidence_ids: list[str] = Field(min_length=1, max_length=12)
    severity: Literal["minor", "major", "critical"] = "major"

class Review(Strict):
    findings: list[Finding]
    repair_plan: str
    unmapped_issues: list[UnmappedIssue] = Field(default_factory=list, max_length=8)
    @model_validator(mode="after")
    def unique(self):
        if len({f.criterion_id for f in self.findings}) != len(self.findings):
            raise ValueError("Duplicate findings")
        return self

    @model_serializer(mode="wrap")
    def _omit_empty_issues(self, handler):
        # Fixed-rubric runs never request unmapped issues; keep their artifacts byte-identical.
        data = handler(self)
        if isinstance(data, dict) and not data.get("unmapped_issues"):
            data.pop("unmapped_issues", None)
        return data

class PlayPlan(Strict):
    probes: list[Probe] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def unique_probes(self):
        if len({p.id for p in self.probes}) != len(self.probes):
            raise ValueError("Duplicate probe IDs")
        return self

class DiagnosticProbe(Probe):
    criterion_ids: list[str] = Field(min_length=1, max_length=20)
    expected_observation: str = Field(min_length=5, max_length=2000)

class DiagnosticPlan(Strict):
    rationale: str = Field(min_length=1, max_length=4000)
    probes: list[DiagnosticProbe] = Field(default_factory=list, max_length=4)

    @model_validator(mode="after")
    def unique_probes(self):
        if len({p.id for p in self.probes}) != len(self.probes):
            raise ValueError("Duplicate diagnostic probe IDs")
        return self


class Pair(Strict):
    better: str
    worse: str

class Candidate(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    evidence: str
    evidence_digest: str | None = None
    project_hash: str | None = None

class CorpusTask(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    group: str
    split: Literal["search", "validation", "test"]
    specification: str
    label_source: Literal["human", "reference_judge", "synthetic_fixture", "official_verifier"]
    candidates: list[Candidate]
    preferences: list[Pair]
    provenance: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def references(self):
        ids = {c.id for c in self.candidates}
        if len(ids) != len(self.candidates):
            raise ValueError("Duplicate candidates")
        seen = set()
        for p in self.preferences:
            if p.better not in ids or p.worse not in ids or p.better == p.worse:
                raise ValueError("Invalid preference")
            if (p.better, p.worse) in seen or (p.worse, p.better) in seen:
                raise ValueError("Duplicated or conflicting preference")
            seen.add((p.better, p.worse))
        if not seen:
            raise ValueError("At least one strict preference is required")
        outgoing = {candidate: [] for candidate in ids}
        indegree = {candidate: 0 for candidate in ids}
        for better, worse in seen:
            outgoing[better].append(worse)
            indegree[worse] += 1
        ready = [candidate for candidate, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            candidate = ready.pop()
            visited += 1
            for worse in outgoing[candidate]:
                indegree[worse] -= 1
                if indegree[worse] == 0:
                    ready.append(worse)
        if visited != len(ids):
            raise ValueError("Strict preferences contain a cycle")
        return self

class CategoryAssignment(Strict):
    criterion_id: str
    category: Literal["CORE", "CONTENT", "FVIS", "ART"]

class Categorization(Strict):
    """every criterion of a rubric assigned to exactly one official public quality category."""
    assignments: list[CategoryAssignment] = Field(min_length=1, max_length=20)

class AcceptanceCheck(Strict):
    """acceptance contract: one verifiable result of the round, written by the Designer before any code changes."""
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")
    criterion_id: str
    observe: str = Field(min_length=10, max_length=400)    # what must be visible on screen / in the game state
    reach: str = Field(min_length=5, max_length=400)       # how to get there: normal-play inputs or a scenario id
    kind: Literal["behavior", "presentation"]

class DesignBrief(Strict):
    objective: str = Field(min_length=5)
    criterion_ids: list[str] = Field(min_length=1)
    hypothesis: str
    expected_evidence: str
    risks: list[str] = Field(default_factory=list)
    checks: list[AcceptanceCheck] = Field(default_factory=list, max_length=8)   # required with developer.contract

class QACheck(Strict):
    id: str
    status: Literal["done", "not_done", "not_visible"]
    evidence_ids: list[str] = Field(default_factory=list)
    feedback: str = Field(max_length=1200)

class QAReport(Strict):
    """checker verdict on one Codex session: every acceptance check, judged from the QA replays."""
    checks: list[QACheck] = Field(min_length=1, max_length=8)
    summary: str = Field(max_length=2000)

class PairReview(Strict):
    winner: Literal["A", "B", "tie", "insufficient_evidence"]
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)

class PoolTask(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    group: str
    split: Literal["search", "validation", "test"]
    specification: str
    candidates: list[Candidate] = Field(min_length=2)
    expert_rubric: str | None = None
    provenance: dict = Field(default_factory=dict)


class StateBinding(Strict):
    node: str = Field(default=".", min_length=1, max_length=200)
    property: str = Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")

class NativePolicy(Strict):
    code: str = Field(min_length=50, max_length=24000)
    state_mode: Literal["agent_observe", "playcompass_observe", "bindings"]
    bindings: dict[str, StateBinding] = Field(default_factory=dict, max_length=64)
    rationale: str = Field(min_length=1, max_length=4000)

class EventRecord(Strict):
    """A salient moment in one episode with the captured frames around it. A pointer, never a verdict."""
    event_id: str
    protocol: str
    kind: str
    priority: int = Field(ge=0)
    trigger_source: Literal["game_state", "rendered_pixels"]
    trust: Literal["self_reported", "observed_pixels"]
    probe_id: str
    profile: str | None = None
    seed: int | None = None
    frame: int = Field(ge=0)
    time_s: float = Field(ge=0)
    pre_frame_ids: list[str]
    post_frame_ids: list[str]
    window_complete: bool
    window_frames: int = Field(ge=0, description="Frame distance from the last pre frame to the first post frame")
    input_span: list[dict] = Field(default_factory=list, max_length=20)
    detail: dict = Field(default_factory=dict)


class RubricOperation(Strict):
    op: Literal["add", "refine", "split", "merge", "reweight"]
    target_ids: list[str] = Field(default_factory=list, max_length=4,
        description="Existing active criteria: refine/split/reweight exactly 1, merge 2..4, add none")
    criteria: list[Criterion] = Field(default_factory=list, max_length=3,
        description="New criteria with NEW ids: add/refine/merge exactly 1, split 2..3, reweight none")
    weight: float | None = Field(default=None, gt=0, le=100, description="Reweight only")
    source_failure_ids: list[str] = Field(min_length=1, max_length=12)
    rationale: str = Field(min_length=10, max_length=2000)

class TargetCriterionDraft(Strict):
    """one proposed target-list entry (an add-only CONTENT/ART target for the current champion)."""
    name: str = Field(min_length=3, max_length=80)
    category: Literal["CORE", "CONTENT", "FVIS", "ART"]
    description: str = Field(min_length=5, max_length=400)
    requirement: str = Field(min_length=5, max_length=600)
    evidence_required: str = Field(min_length=5, max_length=400)
    theme_id: str | None = None
    source: Literal["theme", "pairwise", "frames", "specification"]
    rationale: str = Field(min_length=5, max_length=1200)

class TargetProposal(Strict):
    targets: list[TargetCriterionDraft] = Field(default_factory=list, max_length=6)

class RubricDelta(Strict):
    rationale: str = Field(min_length=10, max_length=4000)
    operations: list[RubricOperation] = Field(default_factory=list, max_length=6)

class CriterionRecord(Strict):
    id: str
    origin: Literal["core", "adaptive"]
    status: Literal["active", "probation", "retired"]
    introduced_version: int = Field(ge=0)
    operation: Literal["initial", "add", "refine", "split", "merge"] = "initial"
    group: str | None = None
    parents: list[str] = Field(default_factory=list)
    replaces: list[str] = Field(default_factory=list)
    source_failure_ids: list[str] = Field(default_factory=list)
    retired_version: int | None = None
    note: str | None = None

class RubricVersion(Strict):
    """One immutable rubric version. criteria = every non-retired criterion (active + probation)."""
    protocol: str
    version: int = Field(ge=0)
    parent_version: int | None = None
    created_round: int = Field(ge=0)
    kind: Literal["initial", "adoption", "promotion", "rollback"]
    criteria: list[Criterion] = Field(min_length=1)
    records: dict[str, CriterionRecord]
    pending: dict[str, dict] = Field(default_factory=dict,
        description="Probation groups: {group: {operation, reweight: {criterion: weight}}}")
    probes: list[Probe] = Field(default_factory=list, max_length=4)
    delta: RubricDelta | None = None
    decisions: list[dict] = Field(default_factory=list)


def normalize_probe_actions(value):
    """Lossless clean-up of model-written probes before validation: merge adjacent identical actions
    (frames summed) and split actions longer than the 240-frame field limit. The executed input timeline
    is unchanged; probes that still exceed the action/frame limits are left for validation to reject."""
    if not isinstance(value, dict) or not isinstance(value.get("probes"), list):
        return value
    for probe in value["probes"]:
        actions = probe.get("actions") if isinstance(probe, dict) else None
        if not isinstance(actions, list) or not all(isinstance(a, dict) and type(a.get("frames")) is int and a["frames"] > 0 for a in actions):
            continue
        merged = []
        for action in actions:
            same = merged and {k: v for k, v in merged[-1].items() if k != "frames"} == {k: v for k, v in action.items() if k != "frames"}
            if same:
                merged[-1] = {**merged[-1], "frames": merged[-1]["frames"] + action["frames"]}
            else:
                merged.append(dict(action))
        split = []
        for action in merged:
            remaining = action["frames"]
            while remaining > 0:
                split.append({**action, "frames": min(240, remaining)})
                remaining -= 240
        probe["actions"] = split
    return value
