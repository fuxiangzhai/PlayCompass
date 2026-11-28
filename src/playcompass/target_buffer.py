"""Maintain open and fulfilled targets of the evolving rubric.

Deduplicate proposals, rank targets with the frozen theme priors, and pass fulfilled targets to the presenter."""
import re
from pathlib import Path
from types import SimpleNamespace
from .agents import CATEGORIES, criterion_category
from .integrity import file_hash
from .rubric_validation import similarity
from .schema import Criterion, Rubric
from .util import ROOT, read_json, write_json

TARGETS_PROTOCOL = "evolving-targets-v1"
THEMES_PROTOCOL = "public-theme-library-v1"
DEFAULTS = {"enabled": False, "size": 8, "max_new": 4, "categories": ["CONTENT", "ART"], "duplicate_similarity": 0.5,
            "unknown_gap": 0.7, "themes": None, "themes_sha256": None, "max_themes": 12, "core_demo": False,
            "end_state_demo": False, "art_first": False, "verifiable": False,
            "static": False}   # ablation: targets are proposed only in the first update, then only checked


NEGATIVE = (
    "Text, labels, counters, state readouts or overlays added only so that a reviewer can see something (debug or test displays).",
    "Test hooks, cheat keys or content reachable only through a scenario, never in normal play.",
    "Removing, simplifying or hiding existing content, effects or difficulty so that a requirement is easier to show.")


def target_policy(cfg):
    raw = dict(cfg.get("targets") or {})
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown targets keys: {sorted(unknown)}")
    policy = {**DEFAULTS, **raw}
    for key in ("enabled", "core_demo", "end_state_demo", "art_first", "verifiable", "static"):
        if not isinstance(policy[key], bool):
            raise ValueError(f"targets.{key} must be true or false")
    for key, low, high in (("size", 1, 12), ("max_new", 1, 6), ("max_themes", 0, 40)):
        if not isinstance(policy[key], int) or isinstance(policy[key], bool) or not low <= policy[key] <= high:
            raise ValueError(f"targets.{key} must be an integer in [{low}, {high}]")
    for key in ("duplicate_similarity", "unknown_gap"):
        if not isinstance(policy[key], (int, float)) or not 0 < policy[key] <= 1:
            raise ValueError(f"targets.{key} must be in (0, 1]")
    cats = policy["categories"]
    if not cats or not isinstance(cats, list) or not set(cats) <= set(CATEGORIES) or "CORE" in cats:
        raise ValueError("targets.categories must be a non-empty subset of CONTENT, ART, FVIS")
    if bool(policy["themes"]) != bool(policy["themes_sha256"]):
        raise ValueError("targets.themes and targets.themes_sha256 go together (pin the frozen theme library)")
    return policy


def preferred_category(history):
    """Alternate art and content expansion, with art first and on ties."""
    return "ART" if history.count("ART") <= history.count("CONTENT") else "CONTENT"


def genre_of(task_id):
    parts = str(task_id).split("-")
    return parts[1] if len(parts) > 2 and parts[0] == "gamecraft" else None


def load_themes(policy, task_id):
    """(themes for this task's genre, best prior first, at most max_themes; library sha256) or ([], None)."""
    if not policy["themes"]:
        return [], None
    path = Path(policy["themes"])
    path = path if path.is_absolute() else ROOT / path
    sha = file_hash(path)
    if sha != policy["themes_sha256"]:
        raise ValueError(f"Theme library {path} has sha256 {sha}, the arm froze {policy['themes_sha256']}")
    library = read_json(path)
    if library.get("protocol") != THEMES_PROTOCOL:
        raise ValueError(f"{path} is not a {THEMES_PROTOCOL} theme library")
    genre = genre_of(task_id)
    themes = [t for t in library["themes"] if t["category"] in policy["categories"]
              and ("any" in t["genres"] or genre in t["genres"])]
    themes.sort(key=lambda t: (-float(t["prior"]), t["id"]))
    return themes[:policy["max_themes"]], sha


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:28] or "target"


def _as_criterion(item):
    return SimpleNamespace(description=item["description"], requirement=item["requirement"])


class TargetBuffer:
    def __init__(self, run, policy, task_id):
        self.policy = policy
        self.folder = Path(run) / "targets"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.themes, self.themes_sha = load_themes(policy, task_id)
        self.current = {"active": [], "achieved": []}
        # Rebuilt from the round calls, never read back from disk: a staged resume re-runs update() and the journal
        # replays the same proposal and review stages, so every stage id and input stays identical.
        self.records = {}

    # ---- per-round update --------------------------------------------------------------------------------------------
    def _previous(self, round_index):
        earlier = [r for k, r in self.records.items() if k < round_index]
        last = max(earlier, key=lambda r: r["round"]) if earlier else None
        return (last["active"], last["achieved"], last["next_id"]) if last else ([], [], 1)

    def update(self, agents, task, rubric, round_index, evidence, previous=None):
        """Refresh the list before round `round_index` on the champion's evidence. `previous`: the last checkpoint
        entry (its pairwise comparison and decision feed the proposal). Idempotent per round."""
        if round_index in self.records:
            record = self.records[round_index]
            self.current = {"active": record["active"], "achieved": record["achieved"]}
            return record
        active, achieved, next_id = self._previous(round_index)
        record = {"protocol": TARGETS_PROTOCOL, "round": round_index, "proposed": [], "dropped": [], "checked": {},
                  "pruned": [], "chosen": [], "result": None}
        if not evidence.get("build_ok"):
            record.update(skipped="champion_build_failed", active=active, achieved=achieved, next_id=next_id)
            return self._store(record)
        # static ablation: after the first update that proposed, the list is only checked (no new targets). The
        # record says which; without the switch the records are unchanged.
        frozen = self.policy["static"] and any(r.get("static") == "proposed" for k, r in self.records.items()
                                               if k < round_index)
        if self.policy["static"]:
            record["static"] = "frozen" if frozen else "proposed"
        new = []
        if not frozen:
            view = {"constraints": {"max_new": self.policy["max_new"], "categories": self.policy["categories"],
                                    **({"verifiable": True} if self.policy["verifiable"] else {})},
                    "rubric": [{"id": c.id, "description": c.description} for c in rubric.criteria],
                    "active_targets": [{k: t[k] for k in ("id", "description", "requirement")} for t in active],
                    "achieved_targets": [{k: t[k] for k in ("id", "description")} for t in achieved],
                    "negative": list(NEGATIVE),
                    "themes": [{k: t[k] for k in ("id", "category", "theme", "observable_evidence", "prior")}
                               for t in self.themes]}
            pairwise = pairwise_view(previous)
            if pairwise:
                view["pairwise"] = pairwise
            proposal = agents.propose_targets(task, view, evidence)
            new, next_id = self._clean(proposal, rubric, active + achieved, next_id, round_index, record)
        candidates = active + new
        statuses = {}
        if candidates:
            review = agents.review(task, Rubric(criteria=[criterion(t) for t in candidates], probes=[]), evidence)
            statuses = {f.criterion_id: f.status for f in review.findings}
        record["checked"] = {t["id"]: statuses.get(t["id"], "insufficient_evidence") for t in candidates}
        met = [dict(t, achieved_round=round_index) for t in candidates if record["checked"][t["id"]] == "pass"]
        open_ = []
        for t in candidates:
            status = record["checked"][t["id"]]
            if status == "pass":
                continue
            gap = 1.0 if status == "fail" else float(self.policy["unknown_gap"])
            open_.append(dict(t, gap=gap, priority=round(float(t["prior"]) * CATEGORIES[t["category"]] * gap, 4)))
        open_.sort(key=lambda t: (-t["priority"], t["introduced_round"], t["id"]))
        keep, pruned = open_[:self.policy["size"]], open_[self.policy["size"]:]
        record.update(proposed=[t["id"] for t in new], pruned=[t["id"] for t in pruned], active=keep,
                      achieved=achieved + met, next_id=next_id, newly_achieved=[t["id"] for t in met])
        return self._store(record)

    def _clean(self, proposal, rubric, existing, next_id, round_index, record):
        themes = {t["id"]: t for t in self.themes}
        known = [_as_criterion({"description": c.description, "requirement": c.requirement}) for c in rubric.criteria]
        known += [_as_criterion(t) for t in existing]
        new = []
        for draft in proposal.targets[:self.policy["max_new"]]:
            item = {"description": draft.description.strip(), "requirement": draft.requirement.strip()}
            reason = None
            if draft.category not in self.policy["categories"]:
                reason = "category"
            elif any(similarity(_as_criterion(item), k) >= self.policy["duplicate_similarity"] for k in known):
                reason = "duplicate"
            if reason:
                record["dropped"].append({"name": draft.name, "reason": reason})
                continue
            theme = themes.get(draft.theme_id) if draft.theme_id else None
            target = {"id": f"{draft.category}-T{next_id:02d}_{_slug(draft.name)}"[:60], **item,
                      "evidence_required": draft.evidence_required.strip(), "category": draft.category,
                      "theme_id": theme["id"] if theme else None, "prior": float(theme["prior"]) if theme else 1.0,
                      "source": draft.source, "rationale": draft.rationale.strip()[:600], "introduced_round": round_index}
            next_id += 1
            new.append(target)
            known.append(_as_criterion(target))
        return new, next_id

    def _store(self, record):
        write_json(self.folder / f"round_{record['round']:03d}.json", record)
        self.records[record["round"]] = record
        self.current = {"active": record["active"], "achieved": record["achieved"]}
        return record

    # ---- what the round uses -----------------------------------------------------------------------------------------
    def open_items(self):
        """[{id, category}] of the open targets (expansion_target counts them as unmet criteria)."""
        return [{"id": t["id"], "category": t["category"]} for t in self.current["active"]]

    def ids(self):
        return {t["id"] for t in self.current["active"]}

    def offer(self):
        """Designer payload: open targets as criteria plus their gap findings, or None when the list is empty."""
        if not self.current["active"]:
            return None
        return {"criteria": [criterion(t).model_dump() for t in self.current["active"]],
                "findings": [{"criterion_id": t["id"], "status": "fail" if t["gap"] >= 1 else "insufficient_evidence",
                              "explanation": "Not met on the champion's evidence when the target list was refreshed."}
                             for t in self.current["active"]],
                "meta": [{k: t.get(k) for k in ("id", "priority", "theme_id", "source", "rationale")}
                         for t in self.current["active"]]}

    def criteria_for(self, ids):
        return [criterion(t).model_dump() for t in self.current["active"] if t["id"] in set(ids)]

    def highlights(self, chosen=()):
        """Presenter highlights: targets this version was built for, then targets already achieved (newest first)."""
        chosen_items = [t for t in self.current["active"] if t["id"] in set(chosen)]
        items = chosen_items + sorted(self.current["achieved"], key=lambda t: -t.get("achieved_round", 0))
        return [{"id": t["id"], "description": t["description"], "evidence_required": t["evidence_required"]}
                for t in items[:6]]

    def choose(self, round_index, criterion_ids):
        record = self.records.get(round_index)
        if record is not None:
            record["chosen"] = sorted(set(criterion_ids) & {t["id"] for t in record["active"]})
            write_json(self.folder / f"round_{round_index:03d}.json", record)

    def result(self, round_index, accepted, reason):
        record = self.records.get(round_index)
        if record is not None:
            record["result"] = {"accepted": bool(accepted), "reason": reason}
            write_json(self.folder / f"round_{round_index:03d}.json", record)

    def finalize(self, agents, task, evidence):
        """After the last round: one review of the open targets on the final champion's evidence, so targets chosen in
        the last round are scored too (analysis only; never used by selection)."""
        record = {"protocol": TARGETS_PROTOCOL, "checked": {}, "achieved": []}
        if self.current["active"] and evidence.get("build_ok"):
            review = agents.review(task, Rubric(criteria=[criterion(t) for t in self.current["active"]], probes=[]),
                                   evidence)
            statuses = {f.criterion_id: f.status for f in review.findings}
            record["checked"] = {t["id"]: statuses.get(t["id"], "insufficient_evidence") for t in self.current["active"]}
            record["achieved"] = sorted(i for i, s in record["checked"].items() if s == "pass")
        write_json(self.folder / "final.json", record)
        self.final = record
        return record

    def summary(self):
        rounds = [self.records[k] for k in sorted(self.records)]
        chosen = [r for r in rounds if r.get("chosen")]
        later = {t["id"]: t["achieved_round"] for r in rounds for t in r["achieved"]}
        final = getattr(self, "final", None) or {"achieved": []}
        later.update({i: max(self.records, default=0) + 1 for i in final["achieved"]})
        hit = sum(1 for r in chosen for i in r["chosen"] if later.get(i, 0) > r["round"])
        return {"rounds": len(rounds), "proposed": sum(len(r["proposed"]) for r in rounds),
                "dropped": sum(len(r["dropped"]) for r in rounds), "rounds_targeting_list": len(chosen),
                "chosen": sum(len(r["chosen"]) for r in chosen), "chosen_then_achieved": hit,
                "achieved": len(rounds[-1]["achieved"]) if rounds else 0,
                "open": len(rounds[-1]["active"]) if rounds else 0, "achieved_at_end": len(final["achieved"]),
                "themes": len(self.themes),
                "themes_sha256": self.themes_sha}


def criterion(target):
    return Criterion(id=target["id"], description=target["description"], requirement=target["requirement"],
                     evidence_required=target["evidence_required"], weight=1.0)


def pairwise_view(previous):
    """The last round's blind two-order comparison as the proposal sees it: per order, which label (A/B) is the current
    game, the winner and the reason; None when the last checkpoint has no comparison."""
    if not previous or not previous.get("comparison") or not Path(previous["comparison"]).exists():
        return None
    candidate = previous.get("project_hash")
    orders = []
    for record in read_json(previous["comparison"]).get("records", []):
        mapping = record.get("mapping") or {}
        if not record.get("evidence_valid") or candidate not in mapping.values():
            continue
        current = candidate if previous.get("accepted") else next((v for v in mapping.values() if v != candidate), None)
        review = record.get("review") or {}
        orders.append({"current_game_is": next((k for k, v in mapping.items() if v == current), None),
                       "winner": review.get("winner"), "reason": str(review.get("reason", ""))[:700]})
    if not orders:
        return None
    return {"candidate_objective": previous.get("objective"), "candidate_accepted": bool(previous.get("accepted")),
            "orders": orders[:2]}
