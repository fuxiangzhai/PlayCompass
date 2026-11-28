"""Read-only game asset library for the Developer (GameCraft-Bench parity).

Libraries live under data/assets/: `library` (Kenney CC0 packs, catalog scripts/catalog.json) and
`library-oga` (OpenGameArt entries, catalog scripts/catalog_oga.json, per-entry LICENSE.txt).
A run first selects a few packs from a compact catalog (frozen for the run, same procedure for every
arm). The Developer then copies files from those packs into the project's `assets/` folder through
`Development.assets`; the host validates every copy (containment, file type, size, no symlinks) and
copies OpenGameArt licenses alongside. Game code never reads the library at runtime.
"""
import json
import shutil
from pathlib import Path
from PIL import Image
from .util import ROOT, digest

ASSET_PROTOCOL = "asset-library-v1"
LIBRARIES = {"kenney": ROOT / "data/assets/library", "oga": ROOT / "data/assets/library-oga"}
CATALOGS = {"kenney": ROOT / "upstream/gamecraft-bench/scripts/catalog.json",
            "oga": ROOT / "upstream/gamecraft-bench/scripts/catalog_oga.json"}
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".ogg", ".wav", ".mp3", ".ttf", ".otf"}
MAX_FILE = 8 * 1024**2
MAX_COPY_TOTAL = 64 * 1024**2
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
# Godot imports larger sheets too slowly for the sandbox import stage on CPU (a 1800x10800 jpg took 35 s on
# 2 cores and timed out a development run); unreadable files fail the import. 103 of ~150k library images exceed it.
MAX_IMAGE_SIDE = 4096
DEFAULTS = {"enabled": False, "max_packs": 6, "max_listing_files": 400, "cohesive_style": False}
# Opt-in (assets.cohesive_style): appended to the pack-selection and Developer prompts; off = prompts unchanged.
COHESIVE_STYLE_RULE = ("Cohesive style: take the main visual assets (characters, tiles, backgrounds, UI) from one "
                       "consistent style family / pack series; use other packs only for audio, fonts or items that "
                       "clearly match that style.")

def asset_policy(cfg):
    value = {**DEFAULTS, **cfg.get("assets", {})}
    if set(value) - set(DEFAULTS):
        raise ValueError("Unknown assets settings: " + str(sorted(set(value) - set(DEFAULTS))))
    for key in ("enabled", "cohesive_style"):
        if type(value[key]) is not bool:
            raise ValueError(f"assets.{key} must be boolean")
    for key, high in (("max_packs", 12), ("max_listing_files", 2000)):
        if type(value[key]) is not int or not 1 <= value[key] <= high:
            raise ValueError(f"assets.{key} must be an integer in 1..{high}")
    return value

def _entries(name):
    data = json.loads(CATALOGS[name].read_text()) if CATALOGS[name].exists() else []
    return data if isinstance(data, list) else data.get("packs", [])

def _pack_dir(library, entry):
    return LIBRARIES[library] / entry["category"] / entry["slug"] if library == "kenney" else LIBRARIES[library] / entry["slug"]

def _files(directory):
    if not directory.is_dir() or directory.is_symlink():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and not p.is_symlink() and p.suffix.lower() in SUFFIXES)

def catalog():
    """Packs actually present on disk: id, title, tags, license and file counts by kind."""
    rows = []
    for library in LIBRARIES:
        for entry in _entries(library):
            files = _files(_pack_dir(library, entry))
            if not files:
                continue
            kinds = {}
            for f in files:
                kinds[f.suffix.lower().lstrip(".")] = kinds.get(f.suffix.lower().lstrip("."), 0) + 1
            pack_id = f"{library}:{entry['category']}/{entry['slug']}" if library == "kenney" else f"oga:{entry['slug']}"
            rows.append({"id": pack_id, "title": entry.get("title", entry["slug"]), "tags": entry.get("tags", [])[:8],
                         "license": "CC0" if library == "kenney" else entry.get("license", "unknown"), "files": kinds})
    return rows

def catalog_fingerprint():
    return digest([[r["id"], r["files"]] for r in catalog()])

def catalog_text(rows, limit=150000):
    lines = []
    for r in rows:
        lines.append(f"{r['id']} | {r['title']} | {','.join(r['tags'])} | {r['license']} | "
                     + " ".join(f"{k}:{v}" for k, v in sorted(r["files"].items())))
    text = "\n".join(lines)
    return text[:limit]

def pack_root(pack_id):
    library, _, rest = pack_id.partition(":")
    if library not in LIBRARIES or not rest or ".." in Path(rest).parts:
        raise ValueError(f"Unknown asset pack id: {pack_id}")
    root = (LIBRARIES[library] / rest).resolve()
    if not root.is_relative_to(LIBRARIES[library].resolve()) or not root.is_dir():
        raise ValueError(f"Unknown asset pack id: {pack_id}")
    return root

def image_problem(path):
    """Why an image file is not offered or copyable (oversized or unreadable), else None."""
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    try:
        with Image.open(path) as image:
            width, height = image.size
    except (OSError, ValueError, Image.DecompressionBombError):
        return "unreadable image"
    if max(width, height) > MAX_IMAGE_SIDE:
        return f"image is {width}x{height} px; the longest side must be at most {MAX_IMAGE_SIDE} px"
    return None

def listing(pack_ids, max_files):
    """File sources the Developer may copy, as `<pack id>/<relative path>`; oversized/unreadable images are left out."""
    out = []
    for pack_id in pack_ids:
        root = pack_root(pack_id)
        for f in _files(root):
            if len(out) >= max_files:
                return out
            if image_problem(f) is None and f.stat().st_size <= MAX_FILE:
                out.append(f"{pack_id}/{f.relative_to(root).as_posix()}")
    return out

def resolve(source, pack_ids):
    """Absolute library file for a `<pack id>/<relative path>` source within the selected packs."""
    pack_id = next((p for p in pack_ids if source.startswith(p + "/")), None)
    if pack_id is None:
        raise ValueError(f"Asset source is not inside a selected pack: {source}")
    root = pack_root(pack_id)
    relative = Path(source[len(pack_id) + 1:])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid asset source: {source}")
    path = root / relative
    if path.is_symlink() or not path.is_file() or path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"Asset source does not exist or has an unsupported type: {source}")
    if path.stat().st_size > MAX_FILE:
        raise ValueError(f"Asset source exceeds {MAX_FILE // 1024**2} MB: {source}")
    problem = image_problem(path)
    if problem:
        raise ValueError(f"Asset source rejected ({problem}): {source}")
    return pack_id, path

def validate_copies(project, copies, pack_ids):
    prepared, total = [], 0
    project = Path(project).resolve()
    for copy in copies:
        pack_id, source = resolve(copy.source, pack_ids)
        destination = Path(copy.destination)
        if destination.is_absolute() or ".." in destination.parts or not destination.parts or destination.parts[0] != "assets":
            raise ValueError("Asset destinations must be relative paths under assets/, e.g. assets/player.png")
        if destination.suffix.lower() != source.suffix.lower():
            raise ValueError("Asset destination must keep the source file extension")
        target = (project / destination).resolve()
        if not target.is_relative_to(project):
            raise ValueError("Asset destination escapes the project")
        total += source.stat().st_size
        prepared.append((pack_id, source, target))
    if total > MAX_COPY_TOTAL:
        raise ValueError("Asset copies exceed the per-edit size budget")
    if len({t for _, _, t in prepared}) != len(prepared):
        raise ValueError("Duplicate asset destinations")
    return prepared

def apply_copies(project, copies, pack_ids):
    prepared = validate_copies(project, copies, pack_ids)
    for pack_id, source, target in prepared:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        license_file = pack_root(pack_id) / "LICENSE.txt"
        if license_file.is_file() and not license_file.is_symlink():
            notice = Path(project) / "assets" / "LICENSES" / (pack_id.replace(":", "_").replace("/", "_") + ".txt")
            notice.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(license_file, notice)
    return len(prepared)

def project_assets(project):
    project = Path(project)
    return sorted(p.relative_to(project).as_posix() for p in project.rglob("*")
                  if p.is_file() and not p.is_symlink() and p.suffix.lower() in SUFFIXES
                  and not any(x.startswith(".") for x in p.relative_to(project).parts))
