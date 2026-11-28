"""Content identity for source, replay inputs, rendered images and corpus snapshots."""
import hashlib
from pathlib import Path
from .util import ROOT, digest, read_json, write_json

SKIP = {".git", ".godot", "__pycache__", "node_modules"}

def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def project_hash(path):
    path = Path(path)
    rows = []
    for item in sorted(path.rglob("*")):
        rel = item.relative_to(path)
        if any(part in SKIP for part in rel.parts):
            continue
        if item.is_symlink():
            raise ValueError("Project symlinks cannot be fingerprinted")
        if item.is_file():
            rows.append((rel.as_posix(), file_hash(item)))
    return digest(rows)

def image_path(raw):
    path = Path(raw).resolve()
    if not any(path.is_relative_to((ROOT / folder).resolve()) for folder in ("runs", "data")):
        raise ValueError("Evidence image outside project runs/data")
    return path

# Run-local file links that are metadata, not observations (showcase record, last frame of a carried demo that failed):
# only their file name enters the digest, so a staged resume in a new run directory keeps every evidence digest
# (absolute paths made every resume of a visual run fail with "Stage inputs changed").
RUN_LINK_KEYS = ("record", "last_frame")

def evidence_digest(evidence, legacy=False):
    """Hash image bytes too. Absolute image locations do not change content identity. legacy: the digest before
    RUN_LINK_KEYS (accepted by load_evidence for evidence sealed earlier)."""
    images = {}
    def normalize(value):
        if isinstance(value, dict):
            out = {}
            for key, item in value.items():
                if key == "integrity":
                    continue
                if key == "player" and isinstance(item, dict) and item.get("protocol") == "native-state-policy-v6":
                    # Native state is JSON data, not a namespace of evidence-file links.
                    # A game may legitimately expose a string field named "image".
                    out[key] = item
                elif not legacy and key in RUN_LINK_KEYS and isinstance(item, str) and item.startswith("/"):
                    out[key] = Path(item).name
                elif key == "image" and isinstance(item, str):
                    if item not in images:
                        images[item] = file_hash(image_path(item))
                    out[key] = {"sha256": images[item]}
                else:
                    out[key] = normalize(item)
            return out
        if isinstance(value, list):
            return [normalize(x) for x in value]
        return value
    return digest(normalize(evidence))

def seal(evidence, path):
    evidence["integrity"] = {"algorithm": "sha256-json-and-image-content-v1", "digest": evidence_digest(evidence)}
    write_json(path, evidence)
    return evidence

def load_evidence(path, expected=None):
    evidence = read_json(path)
    stored = evidence.get("integrity", {}).get("digest")
    def matches(actual):
        return (not expected or actual == expected) and (not stored or stored == actual)
    if not matches(evidence_digest(evidence)) and not matches(evidence_digest(evidence, legacy=True)):
        raise ValueError("Evidence integrity mismatch: metadata or image content changed")
    return evidence
