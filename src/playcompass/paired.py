"""Anonymous two-order preference judgments, adapted to our evidence contract."""
from .agents import BASE, evidence_payload, select_frames, score
from .schema import PairReview
from .util import write_json
from .stages import independent, journal_of
from .vendor.rgc_selection import promotion

PAIR_PROTOCOL = "anonymous-two-order-labeled-images-v2"

def anonymous_side(evidence, label, limit, visual=True):
    frames = select_frames(evidence, limit) if visual else []
    view = evidence_payload(evidence, frames)
    ids = {}
    for i, frame in enumerate(view["frames"]):
        ids[frame["id"]] = f"{label}/frame-{i:03d}"
        frame["id"] = ids[frame["id"]]
        frame["image"] = f"{label}-frame-{i:03d}.png"
    view["build_evidence_id"] = f"{label}/build"
    allowed = set(ids.values()) | {view["build_evidence_id"]}
    for i, probe in enumerate(view["probes"]):
        probe["id"] = f"probe-{i:03d}"
        trace = probe.get("input_trace", {})
        trace.pop("id", None)
        logs = probe.get("logs", {})
        log_ids = {name: f"{label}/probe-{i:03d}/log-{name}" for name in logs}
        probe["log_evidence_ids"] = log_ids
        allowed.update(log_ids.values())
    return view, [f["image"] for f in frames], allowed

def validate_pair(review, allowed_a, allowed_b):
    cited = set(review.evidence_ids)
    if not cited <= (allowed_a | allowed_b):
        raise ValueError("Pair reviewer cited evidence outside its anonymous bundle")
    if review.winner in ("A", "B") and not (cited & allowed_a and cited & allowed_b):
        raise ValueError("Strict preference must cite observed evidence from both sides")
    return review

def compare_pair(agents, task, rubric, first_id, first, second_id, second, output, role="comparator"):
    """Only the controller sees true IDs and side mapping; each call has fresh context."""
    output.mkdir(parents=True, exist_ok=True)
    visual = agents.cfg.get("evaluation", {}).get("visual", True)
    limit = agents.cfg["api"]["max_images"] // 2
    if visual and limit < 1:
        raise ValueError("Pairwise vision requires max_images >= 2")
    records = []
    prepared = []
    for order, sides in enumerate((((first_id, first), (second_id, second)),
                                  ((second_id, second), (first_id, first)))):
        mapping = {label: item[0] for label, item in zip(("A", "B"), sides)}
        a, a_images, a_ids = anonymous_side(sides[0][1], "A", max(limit, 1), visual)
        b, b_images, b_ids = anonymous_side(sides[1][1], "B", max(limit, 1), visual)
        payload = {"specification": task.specification, "rubric": rubric.model_dump() if hasattr(rubric,"model_dump") else rubric,
                   "observation_mode": "visual" if visual else "text_logs",
                   "A": a, "B": b,
                   "image_evidence_order": [f["id"] for f in a["frames"] + b["frames"]]}
        prepared.append((order, sides, mapping, a_images, a_ids, b_images, b_ids, payload))
    live = {}
    if not agents.mock:
        # The two orders are independent requests: issue them together. Stage IDs are reserved in order
        # (order 0 first), so the journal is identical to sequential execution.
        live = dict(enumerate(independent(journal_of(agents.gateway), [("api." + role,
            lambda item=item: _pair_request(agents, role, item)) for item in prepared])))
    for order, sides, mapping, a_images, a_ids, b_images, b_ids, payload in prepared:
        a, b = payload["A"], payload["B"]
        if agents.mock:
            if not hasattr(rubric,"criteria"):
                raise ValueError("Original GameCraft reference rubrics require a live reference judge; mock supports fixture rubrics only")
            scores = [score(agents.review(task, rubric, e), rubric, e.get("build_ok", False)) for _, e in sides]
            winner = "A" if scores[0] > scores[1] else "B" if scores[1] > scores[0] else "tie"
            result = PairReview(winner=winner, reason="MOCK fixture comparison; not a learned preference",
                                evidence_ids=sorted(a_ids)[:1] + sorted(b_ids)[:1])
        else:
            result = live[order]
        validate_pair(result, a_ids, b_ids)
        record = {"order": order, "mapping": mapping, "review": result.model_dump(),
                  "preferred_version": mapping.get(result.winner), "evidence_valid": True}
        write_json(output / f"order_{order}.json", record)
        records.append(record)
    winner = records[0]["preferred_version"]
    if winner is None or records[1]["preferred_version"] != winner:
        winner = None
    write_json(output / "comparison.json", {"protocol": PAIR_PROTOCOL, "records": records, "consistent_winner": winner})
    return records

def _pair_request(agents, role, item):
    order, sides, mapping, a_images, a_ids, b_images, b_ids, payload = item
    return agents.gateway.request(role, BASE + """
Compare anonymous A and B using the supplied rubric and actual observations.
Neither label implies old/new, preferred, or expert-ranked. Every image has an explicit evidence ID label.
The images are ordered A then B; matching input traces do NOT mean matching observed behavior.
A shared native suite fixes policy, profiles, seeds and budgets, not identical actions: state-adaptive
input differences are expected. Judge observed requirements and outcomes, not policy termination labels.
Before choosing tie, inspect all frames for changed object positions, HUD values and control outcomes.
State concrete observations for both A and B in your reason; never infer equivalence from filenames or controls.
Use only the input traces, logs and provided images; do not infer visual details if images are absent.
The /build evidence ID establishes only host build/runtime status, never mechanics, art, or enjoyment.
Return A or B only for an evidenced strict preference and cite IDs from BOTH sides.
Use tie for indistinguishable quality; insufficient_evidence for missing coverage.
Do not infer success from implementation claims or game self-reports.""",
                payload, PairReview, a_images + b_images,
                image_labels=payload["image_evidence_order"],
                validator=lambda value:validate_pair(value,a_ids,b_ids))

def promotion_gate(candidate_hash, incumbent_hash, records):
    return promotion({"passed": True}, candidate_hash, incumbent_hash, records, evidence_valid=True)
