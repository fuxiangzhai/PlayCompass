# Copyright (c) 2026 Recursive Game Creator contributors
# SPDX-License-Identifier: MIT
# Extracted unchanged from RecursiveGameCreator 8284caeac655e8c6c08354a759b97b1599d426fd.

def promotion(check, candidate, incumbent, reviews, *, evidence_valid):
    if not check.get("passed") or not evidence_valid:
        return {"promoted": False, "reason": "failed checks or missing/mismatched evidence"}
    if incumbent is None:
        return {"promoted": True, "reason": "initial validated baseline; no improvement claim"}
    if candidate == incumbent:
        return {"promoted": False, "reason": "candidate content is unchanged"}
    if len(reviews) == 2 and all(r.get("preferred_version") == candidate and r.get("evidence_valid") for r in reviews):
        return {"promoted": True, "reason": "both anonymous presentation orders prefer candidate"}
    return {"promoted": False, "reason": "tie, unavailable evidence, disagreement, or incumbent preference"}
