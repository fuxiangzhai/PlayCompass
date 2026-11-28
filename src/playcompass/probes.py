"""Deterministic, auditable probe budgeting before candidate development."""
from .execution import validate_probes
from .util import digest
from .schema import Probe

PROBE_PROTOCOL = "balanced-frozen-probes-v3"

def trace_key(probe):
    return digest({"actions": [a.model_dump() for a in probe.actions], "seed": probe.seed})

def allocate_probes(initial, planned, runtime, *, frozen=False):
    validate_probes(initial, runtime)
    validate_probes(planned, runtime)
    budget = runtime["max_probes"]
    if frozen:
        selected = list(initial)
        return selected, {"protocol": PROBE_PROTOCOL, "mode": "resume_frozen",
            "budget": budget, "selected": [p.model_dump() for p in selected],
            "suite_hash": digest([p.model_dump() for p in selected]),
            "note": "Exact parent suite retained; no new allocation."}
    records, unique = [], {}
    groups = {"initial": [], "playtester": []}
    for source, probes in (("initial", initial), ("playtester", planned)):
        for probe in probes:
            key = trace_key(probe)
            row = {"source": source, "probe": probe.model_dump(), "trace_hash": key,
                   "selected": False, "reason": "budget_deferred"}
            records.append(row)
            if key in unique:
                row["reason"] = "duplicate_trace"
                row["duplicate_of"] = unique[key]
            else:
                unique[key] = len(records) - 1
                groups[source].append(len(records) - 1)
    # Alternate both pools. A one-slot suite prioritizes a novel Playtester probe.
    order = []
    while groups["initial"] or groups["playtester"]:
        pools = ("playtester", "initial") if budget == 1 else ("initial", "playtester")
        for source in pools:
            if groups[source]:
                order.append(groups[source].pop(0))
    selected, used = [], set()
    for index in order[:budget]:
        row = records[index]
        probe = Probe.model_validate(row["probe"])
        name = probe.id
        if name in used:
            name = probe.id[:40] + "-" + row["trace_hash"][:12]
            suffix = 0
            while name in used:
                suffix += 1
                name = probe.id[:35] + "-" + row["trace_hash"][:12] + "-" + str(suffix)
        used.add(name)
        selected.append(probe.model_copy(update={"id": name}))
        row.update(selected=True, selected_id=name, reason="selected")
    for row in records:
        if row["reason"] == "duplicate_trace":
            canonical = records[row["duplicate_of"]]
            row["covered_by_selected"] = canonical["selected"]
            row["selected_id"] = canonical.get("selected_id")
    validate_probes(selected, runtime)
    return selected, {"protocol": PROBE_PROTOCOL, "mode": "balanced_initial_and_playtester",
        "budget": budget, "policy": "alternate initial/playtester; one-slot budget prioritizes novel playtester",
        "records": records, "selected": [p.model_dump() for p in selected],
        "suite_hash": digest([p.model_dump() for p in selected])}

def allocate_exploration(anchors, planned, runtime):
    validate_probes(planned, runtime)
    seen = {trace_key(p) for p in anchors}
    selected, records = [], []
    for p in planned:
        key = trace_key(p)
        reason = "anchor_duplicate" if key in seen else "budget_deferred" if selected else "selected"
        records.append({"probe": p.model_dump(), "trace_hash": key, "reason": reason})
        if reason == "selected":
            selected.append(p)
        seen.add(key)
    return selected, {"protocol": PROBE_PROTOCOL, "mode": "round_exploration", "budget": 1,
        "records": records, "selected": [p.model_dump() for p in selected]}
