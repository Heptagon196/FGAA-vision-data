"""Build and verify FGAA 5-partition FP16 icon & battle visual embedding index from Chaldea data.

Designed for both automated GitHub Actions updates and offline local builds:
1. Stage 1 fast check (~1s): fetches `version.json` from Chaldea data host and computes
   `chaldeaFilesDigest` over `servants.*.json` + `craftEssences.*.json`. If unchanged vs
   the previous published `avatar-vision-manifest.json` (and `model.sha256` matches),
   exits immediately with `changed=false`.
2. Stage 2 semantic diff (~5s): downloads/updates ONLY `servants.*.json` + `craftEssences.*.json`,
   builds the full playable servant (ascensions + costumes across faces, battle status, and
   command cards) & ALL Craft Essence catalog with mechanics-grounded `gameplay_form_id`, and
   computes `galleryFingerprint`. If unchanged (e.g. text-only Chaldea update), exits with `changed=false`.
3. Stage 3 build & verify (~25-45s on CPU): incrementally fetches only missing PNG icons into
   `--icon-cache`, deduplicates byte-identical PNGs per `(source, entity_id, gameplay_form_id)`,
   runs the pinned FP32 ONNX encoder (`fgaa-icon-embed-mnv3s-v2.onnx`) on CPU to produce:
     - `index_servant_square.fp16`  (`extraAssets.faces`, `[N_svt_face, 128]` float16_le)
     - `index_ce_square.fp16`       (`extraAssets.faces`, `[N_ce, 128]` float16_le)
     - `index_ce_strip.fp16`        (`extraAssets.equipFace` 150×68 official horizontal strip `[N_ce, 128]`,
                                     with per-CE fallback to `extraAssets.faces` dual-band crops if absent)
     - `index_servant_status.fp16`  (`extraAssets.status`, `[2 * N_svt_status, 128]` full + upper `[0.04,0,0.96,0.74]`)
     - `index_servant_command.fp16` (`extraAssets.commands`, `[2 * N_svt_cmd, 128]` full + upper `[0.04,0,0.96,0.76]`)
     - `index_manifest.json`
   Verifies L2 norms, zero NaNs, partition sizes/hashes, and self-retrieval sanity, then
   packages `fgaa-icon-index-v2-<version>.zip`, `avatar-vision-manifest.json`,
   and `SHA256SUMS.txt` for GitHub Releases.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import zipfile

import numpy as np
import onnxruntime as ort
from PIL import Image

_THIS_DIR = Path(__file__).resolve().parent
ROOT = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from gameplay_forms import resolve_gameplay_form_id, resolve_np_card_type, resolve_np_skill_changes  # noqa: E402

DEFAULT_MANIFEST_PATH = ROOT / "resources/avatar-model/manifest.json"
DEFAULT_VISION_CONFIG_PATH = ROOT / "resources/avatar-model/vision_config.json"
GAMEPLAY_FORMS_PATH = _THIS_DIR / "gameplay_forms.py"
USER_AGENT = "FGAA-AvatarIndexBuilder/1.0"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def is_valid_png_bytes(data: bytes) -> bool:
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return False
    if b"IEND" not in data[-24:]:
        return False
    w, h = struct.unpack(">II", data[16:24])
    return w > 0 and h > 0


def http_get_bytes(urls: List[str], timeout: int = 30, retries: int = 3) -> Tuple[bytes, str]:
    last_err: Optional[Exception] = None
    for url in urls:
        for attempt in range(retries):
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return resp.read(), url
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code == 404:
                    break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
            time.sleep(0.4 * (2 ** attempt))
    raise RuntimeError(f"HTTP GET failed for {urls}: {last_err}") from last_err


def load_previous_manifest(source: Optional[str]) -> Optional[Dict[str, Any]]:
    if not source:
        return None
    if source.startswith("http://") or source.startswith("https://"):
        req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise
    p = Path(source)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def compute_vision_config_sha256(vision_config_path: Optional[Path]) -> str:
    if vision_config_path is None or not vision_config_path.is_file():
        return "none"
    parsed = json.loads(vision_config_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"vision_config.json must be a JSON object: {vision_config_path}")
    canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(canonical)


def compute_build_config_digest(
    pinned_manifest: Dict[str, Any],
    vision_config_path: Optional[Path] = DEFAULT_VISION_CONFIG_PATH,
    gameplay_forms_path: Optional[Path] = GAMEPLAY_FORMS_PATH,
) -> Tuple[str, str, Dict[str, Any]]:
    """Compute a deterministic digest covering schema, model, preprocessing, partition views,
    form-mapping rules (`gameplay_forms.py`), and `vision_config.json`.

    Any change to thresholds, mini-fan geometry, partition views, preprocessing spec, form-mapping rules,
    model SHA-256, or schemaVersion produces a distinct digest and forces an incremental release.
    """
    model_cfg = pinned_manifest["model"]
    index_cfg = pinned_manifest["index"]
    vision_cfg_sha = compute_vision_config_sha256(vision_config_path)
    gameplay_forms_sha = (
        sha256_file(gameplay_forms_path)
        if gameplay_forms_path is not None and gameplay_forms_path.is_file()
        else "none"
    )
    partitions_canonical = {
        pname: {
            "file": str(spec.get("file", "")),
            "kind": str(spec.get("kind", "")),
            "source": str(spec.get("source", "")),
            "views": spec.get("views") or [],
            **(
                {
                    "fallbackSource": str(spec["fallbackSource"]),
                    "fallbackViews": spec.get("fallbackViews") or [],
                }
                if spec.get("fallbackSource")
                else {}
            ),
        }
        for pname, spec in sorted((index_cfg.get("partitions") or {}).items())
    }
    payload = {
        "schemaVersion": int(pinned_manifest["schemaVersion"]),
        "minAppFormatVersion": int(pinned_manifest.get("minAppFormatVersion", pinned_manifest["schemaVersion"])),
        "modelSha256": str(model_cfg["sha256"]).lower(),
        "preprocessing": model_cfg.get("input") or {},
        "dtype": str(index_cfg.get("dtype", "float16_le")),
        "partitionViews": partitions_canonical,
        "gameplayFormsSha256": gameplay_forms_sha,
        "visionConfigSha256": vision_cfg_sha,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return sha256_bytes(canonical), vision_cfg_sha, payload


def evaluate_incremental_change(
    prev_manifest: Optional[Dict[str, Any]],
    expected_model_sha: str,
    build_config_digest: str,
    chaldea_files_digest: Optional[str] = None,
    gallery_fingerprint: Optional[str] = None,
    force: bool = False,
) -> Tuple[bool, str]:
    """Decide whether a new release bundle must be built and why."""
    if force:
        return True, "forced"
    if prev_manifest is None:
        return True, "no_previous_release"
    prev_idx = prev_manifest.get("index") or {}
    if str(prev_idx.get("modelSha256", "")).lower() != expected_model_sha.lower():
        return True, "model_changed"
    if str(prev_idx.get("buildConfigDigest", "")).lower() != build_config_digest.lower():
        return True, "build_config_changed"
    if gallery_fingerprint is not None:
        if str(prev_idx.get("galleryFingerprint", "")).lower() != gallery_fingerprint.lower():
            return True, "gallery_changed"
        return False, "gallery_fingerprint_unchanged"
    if chaldea_files_digest is not None:
        if str(prev_idx.get("chaldeaFilesDigest", "")).lower() != chaldea_files_digest.lower():
            return True, "chaldea_files_changed"
        return False, "chaldea_files_unchanged"
    return True, "unknown"


def resolve_distinct_index_version(
    date_part: str,
    chaldea_timestamp: int,
    build_config_digest: str,
    prev_manifest: Optional[Dict[str, Any]],
    explicit_index_version: Optional[str] = None,
) -> str:
    """Resolve a release index version, adding a short config hash suffix whenever a config-only update collides."""
    if explicit_index_version:
        return explicit_index_version
    base_version = f"{date_part}.{chaldea_timestamp}" if chaldea_timestamp > 0 else date_part
    if prev_manifest is None:
        return base_version
    prev_version = str((prev_manifest.get("index") or {}).get("version", ""))
    if prev_version == base_version or prev_version.startswith(f"{base_version}.cfg"):
        candidate = f"{base_version}.cfg{build_config_digest[:8]}"
        if candidate != prev_version:
            return candidate
        return f"{base_version}.cfg{build_config_digest[:12]}"
    return base_version


def compute_chaldea_files_digest(version_data: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    files = version_data.get("files") or {}
    relevant: List[Dict[str, Any]] = []
    for fname in sorted(files.keys()):
        entry = files[fname]
        key = str(entry.get("key", ""))
        if key in ("servants", "craftEssences", "baseTds", "baseSkills", "baseFunctions"):
            relevant.append(
                {
                    "filename": str(entry.get("filename", fname)),
                    "key": key,
                    "size": int(entry.get("size", 0)),
                    "hash": str(entry.get("hash", "")).lower(),
                }
            )
    canonical = json.dumps(relevant, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical), relevant


def fetch_chaldea_shards(
    chaldea_dir: Path,
    mirrors: List[str],
    offline: bool = False,
) -> Tuple[Dict[str, Any], str, List[Path], List[Path], Optional[Path], Optional[Path], Optional[Path]]:
    chaldea_dir.mkdir(parents=True, exist_ok=True)
    version_path = chaldea_dir / "version.json"

    if offline:
        if version_path.is_file():
            version_data = json.loads(version_path.read_text(encoding="utf-8"))
            digest, _ = compute_chaldea_files_digest(version_data)
        else:
            version_data = {"timestamp": 0, "utc": "offline", "files": {}}
            digest = "offline"
        svt_files = sorted(chaldea_dir.glob("servants.*.json"))
        ce_files = sorted(chaldea_dir.glob("craftEssences.*.json"))
        base_tds_path = chaldea_dir / "baseTds.json"
        base_skills_path = chaldea_dir / "baseSkills.json"
        base_funcs_path = chaldea_dir / "baseFunctions.json"
        if not svt_files or not ce_files:
            raise RuntimeError(f"Offline chaldea_dir missing servants.*.json or craftEssences.*.json: {chaldea_dir}")
        return (
            version_data,
            digest,
            svt_files,
            ce_files,
            base_tds_path if base_tds_path.is_file() else None,
            base_skills_path if base_skills_path.is_file() else None,
            base_funcs_path if base_funcs_path.is_file() else None,
        )

    ver_urls = [f"{m.rstrip('/')}/version.json" for m in mirrors]
    raw_ver, _ = http_get_bytes(ver_urls, timeout=30)
    version_data = json.loads(raw_ver.decode("utf-8"))
    digest, relevant = compute_chaldea_files_digest(version_data)
    version_path.write_bytes(raw_ver)

    def fetch_shard(entry: Dict[str, Any]) -> Path:
        fname = entry["filename"]
        if Path(fname).name != fname:
            raise ValueError(f"Unsafe shard filename: {fname!r}")
        dest = chaldea_dir / fname
        expected_size = int(entry["size"])
        expected_hash = str(entry["hash"]).lower()
        if dest.is_file() and dest.stat().st_size == expected_size:
            if hashlib.md5(dest.read_bytes()).hexdigest().lower().startswith(expected_hash):
                return dest
        urls = [f"{m.rstrip('/')}/{fname}" for m in mirrors]
        data, _ = http_get_bytes(urls, timeout=60)
        if expected_size > 0 and len(data) != expected_size:
            raise RuntimeError(f"Shard {fname} size mismatch: {len(data)} != {expected_size}")
        if expected_hash and not hashlib.md5(data).hexdigest().lower().startswith(expected_hash):
            raise RuntimeError(f"Shard {fname} MD5 prefix mismatch (expected {expected_hash})")
        dest.write_bytes(data)
        return dest

    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = list(pool.map(fetch_shard, relevant))

    svt_files = sorted(p for p in fetched if p.name.startswith("servants."))
    ce_files = sorted(p for p in fetched if p.name.startswith("craftEssences."))
    by_name = {p.name: p for p in fetched}
    return (
        version_data,
        digest,
        svt_files,
        ce_files,
        by_name.get("baseTds.json"),
        by_name.get("baseSkills.json"),
        by_name.get("baseFunctions.json"),
    )


def _load_id_map(path: Optional[Path], id_key: str = "id") -> Dict[int, Dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw.values() if isinstance(raw, dict) else raw
    out: Dict[int, Dict[str, Any]] = {}
    for item in items:
        if isinstance(item, dict) and item.get(id_key) is not None:
            try:
                out[int(item[id_key])] = item
            except (TypeError, ValueError):
                pass
    return out


def build_catalog_entries(
    svt_files: List[Path],
    ce_files: List[Path],
    max_ces: Optional[int] = None,
    base_tds_path: Optional[Path] = None,
    base_skills_path: Optional[Path] = None,
    base_funcs_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """Build deterministic canonical catalog covering ALL playable servants and ALL Craft Essences."""
    tds_by_id = _load_id_map(base_tds_path, "id")
    skills_by_id = _load_id_map(base_skills_path, "id")
    funcs_by_id = _load_id_map(base_funcs_path, "funcId")
    has_np_skill_metadata = bool(tds_by_id and skills_by_id and funcs_by_id)
    servants: List[Dict[str, Any]] = []
    for p in svt_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        servants.extend(d if isinstance(d, list) else d.values())
    servants.sort(key=lambda x: (int(x.get("collectionNo", 999999)), int(x["id"])))

    entries: List[Dict[str, Any]] = []
    auto_multiform_entities: List[Dict[str, str]] = []
    auto_multiform_costumes: List[Dict[str, str]] = []
    seen_auto_entities = set()

    for s in servants:
        if s.get("type") == "enemyCollectionDetail":
            continue
        svt_id = int(s["id"])
        entity_id = f"svt_{svt_id}"
        name = str(s.get("name", entity_id))
        rarity = int(s.get("rarity", 0))
        collection_no = int(s.get("collectionNo", 0))
        np_skill_changes = (
            resolve_np_skill_changes(s, skills_by_id, funcs_by_id, tds_by_id)
            if has_np_skill_metadata
            else []
        )
        extra_assets = s.get("extraAssets") or {}
        for source_key, id_prefix in (("faces", ""), ("status", "status_"), ("commands", "command_")):
            asset_group = extra_assets.get(source_key) or {}
            if not isinstance(asset_group, dict):
                continue
            asc_map = asset_group.get("ascension") or {}
            cos_map = asset_group.get("costume") or {}

            for asc_key in sorted(asc_map.keys(), key=lambda k: int(k) if str(k).isdigit() else 999):
                url = asc_map[asc_key]
                if not url:
                    continue
                asc_val: Any = int(asc_key) if str(asc_key).isdigit() else str(asc_key)
                base_icon_id = f"svt_{svt_id}_asc{asc_key}"
                item_id = f"{id_prefix}{base_icon_id}"
                form_id, rule_src = resolve_gameplay_form_id(
                    entity_id=entity_id,
                    icon_id=base_icon_id,
                    ascension=asc_val if isinstance(asc_val, int) else None,
                    servant_record=s,
                )
                np_card_type = resolve_np_card_type(
                    servant_record=s,
                    tds_by_id=tds_by_id,
                    ascension=asc_val if isinstance(asc_val, int) else None,
                )
                if source_key == "faces" and rule_src.startswith("auto_") and entity_id not in seen_auto_entities:
                    seen_auto_entities.add(entity_id)
                    auto_multiform_entities.append({"entity_id": entity_id, "name": name, "reason": rule_src})
                entry = {
                    "id": item_id,
                    "base_icon_id": base_icon_id,
                    "entity_id": entity_id,
                    "gameplay_form_id": form_id,
                    "kind": "servant",
                    "source": source_key,
                    "asset_type": "ascension",
                    "name": name,
                    "rarity": rarity,
                    "collection_no": collection_no,
                    "url": str(url),
                }
                if np_card_type is not None:
                    entry["np_card_type"] = np_card_type
                if np_skill_changes:
                    entry["np_skill_changes"] = np_skill_changes
                entries.append(entry)

            for cos_key in sorted(cos_map.keys(), key=lambda k: int(k) if str(k).isdigit() else 999999):
                url = cos_map[cos_key]
                if not url:
                    continue
                base_icon_id = f"svt_{svt_id}_cos{cos_key}"
                item_id = f"{id_prefix}{base_icon_id}"
                form_id, rule_src = resolve_gameplay_form_id(
                    entity_id=entity_id,
                    icon_id=base_icon_id,
                    ascension=None,
                    servant_record=s,
                    costume_key=str(cos_key),
                )
                np_card_type = resolve_np_card_type(
                    servant_record=s,
                    tds_by_id=tds_by_id,
                    costume_key=str(cos_key),
                )
                if source_key == "faces" and "auto_costume" in rule_src:
                    auto_multiform_costumes.append(
                        {"id": item_id, "entity_id": entity_id, "name": name, "form_id": form_id, "reason": rule_src}
                    )
                entry = {
                    "id": item_id,
                    "base_icon_id": base_icon_id,
                    "entity_id": entity_id,
                    "gameplay_form_id": form_id,
                    "kind": "servant",
                    "source": source_key,
                    "asset_type": "costume",
                    "name": name,
                    "rarity": rarity,
                    "collection_no": collection_no,
                    "url": str(url),
                }
                if np_card_type is not None:
                    entry["np_card_type"] = np_card_type
                if np_skill_changes:
                    entry["np_skill_changes"] = np_skill_changes
                entries.append(entry)

    ces: List[Dict[str, Any]] = []
    for p in ce_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        ces.extend(d if isinstance(d, list) else d.values())
    ces.sort(key=lambda x: (int(x.get("collectionNo", 999999)), int(x["id"])))
    if max_ces is not None and max_ces > 0:
        ces = ces[:max_ces]

    for c in ces:
        ce_id = int(c["id"])
        entity_id = f"ce_{ce_id}"
        name = str(c.get("name", entity_id))
        rarity = int(c.get("rarity", 0))
        collection_no = int(c.get("collectionNo", 0))
        extra_assets = c.get("extraAssets") or {}

        for source_key, id_prefix in (("faces", ""), ("equipFace", "equipface_")):
            equip_map = (extra_assets.get(source_key) or {}).get("equip") or {}
            if not equip_map:
                continue
            first_key = sorted(equip_map.keys(), key=lambda k: int(k) if str(k).isdigit() else 999)[0]
            url = equip_map[first_key]
            if not url:
                continue
            entries.append(
                {
                    "id": f"{id_prefix}{entity_id}",
                    "base_icon_id": entity_id,
                    "entity_id": entity_id,
                    "gameplay_form_id": entity_id,
                    "kind": "ce",
                    "source": source_key,
                    "asset_type": "ce",
                    "name": name,
                    "rarity": rarity,
                    "collection_no": collection_no,
                    "url": str(url),
                }
            )

    fp_payload = [
        (
            e["id"],
            e["entity_id"],
            e["gameplay_form_id"],
            e["kind"],
            e["source"],
            e["asset_type"],
            e["url"],
            e.get("np_card_type"),
            e.get("np_skill_changes") or None,
        )
        for e in entries
    ]
    fingerprint = sha256_bytes(json.dumps(fp_payload, separators=(",", ":")).encode("utf-8"))
    stats = {
        "catalog_candidates": len(entries),
        "servant_candidates": sum(1 for e in entries if e["kind"] == "servant" and e["source"] == "faces"),
        "servant_ascension_candidates": sum(
            1 for e in entries if e["source"] == "faces" and e["asset_type"] == "ascension"
        ),
        "servant_costume_candidates": sum(
            1 for e in entries if e["source"] == "faces" and e["asset_type"] == "costume"
        ),
        "servant_status_candidates": sum(1 for e in entries if e["source"] == "status"),
        "servant_command_candidates": sum(1 for e in entries if e["source"] == "commands"),
        "ce_candidates": sum(1 for e in entries if e["kind"] == "ce" and e["source"] == "faces"),
        "ce_equipface_candidates": sum(1 for e in entries if e["kind"] == "ce" and e["source"] == "equipFace"),
        "auto_detected_multiform_entities": auto_multiform_entities,
        "auto_detected_multiform_costumes": auto_multiform_costumes,
        "has_np_skill_metadata": has_np_skill_metadata,
        "np_skill_change_servants": len({e["entity_id"] for e in entries if e.get("np_skill_changes")}),
    }
    return entries, fingerprint, stats


def rewrite_asset_urls(url: str, asset_mirrors: List[str]) -> List[str]:
    candidates = [url]
    for mirror in asset_mirrors:
        m = mirror.rstrip("/")
        if url.startswith("https://static.atlasacademy.io") and not m.endswith("static.atlasacademy.io"):
            candidates.append(url.replace("https://static.atlasacademy.io", m, 1))
    # Deduplicate preserving order
    out: List[str] = []
    for u in candidates:
        if u not in out:
            out.append(u)
    return out


def ensure_icons_downloaded(
    entries: List[Dict[str, Any]],
    icon_cache: Path,
    asset_mirrors: List[str],
    offline: bool = False,
    workers: int = 16,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Ensure PNGs exist in `icon_cache`, deduplicating byte-identical PNGs per `(entity_id, gameplay_form_id)`."""
    icon_cache.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    missing = 0

    def fetch_one(entry: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[Path], bool]:
        dest = icon_cache / f"{entry['id']}.png"
        if dest.is_file():
            raw = dest.read_bytes()
            if is_valid_png_bytes(raw):
                return entry, dest, False
        if offline:
            return entry, None, False
        urls = rewrite_asset_urls(entry["url"], asset_mirrors)
        try:
            raw, _ = http_get_bytes(urls, timeout=20, retries=3)
            if is_valid_png_bytes(raw):
                tmp = dest.with_name(f".{dest.name}.tmp")
                tmp.write_bytes(raw)
                tmp.replace(dest)
                return entry, dest, True
        except Exception:
            pass
        return entry, None, False

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(fetch_one, entries))

    seen_hash_per_form: Dict[Tuple[str, str, str], set] = {}
    deduped: List[Dict[str, Any]] = []
    for entry, path, did_dl in results:
        if did_dl:
            downloaded += 1
        if path is None:
            missing += 1
            continue
        file_hash = sha256_file(path)
        key = (str(entry.get("source", "faces")), entry["entity_id"], entry["gameplay_form_id"])
        bucket = seen_hash_per_form.setdefault(key, set())
        if file_hash in bucket:
            continue
        bucket.add(file_hash)
        deduped.append({**entry, "local_path": path})

    return deduped, downloaded, missing


def load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        return im.convert("RGB")


def crop_normalized_box(img: Image.Image, box: List[float]) -> Image.Image:
    w, h = img.size
    x0 = max(0, int(round(w * box[0])))
    y0 = max(0, int(round(h * box[1])))
    x1 = min(w, max(x0 + 1, int(round(w * box[2]))))
    y1 = min(h, max(y0 + 1, int(round(h * box[3]))))
    return img.crop((x0, y0, x1, y1))


def preprocess_rgb(img: Image.Image, input_size: int) -> np.ndarray:
    if img.size != (input_size, input_size):
        img = img.resize((input_size, input_size), Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
    chw = np.transpose(arr, (2, 0, 1))
    return (chw - IMAGENET_MEAN) / IMAGENET_STD


def embed_batch(
    session: ort.InferenceSession,
    tensors: List[np.ndarray],
    batch_size: int = 64,
    output_name: str = "embedding",
) -> np.ndarray:
    if not tensors:
        return np.zeros((0, 128), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    avail_outputs = [o.name for o in session.get_outputs()]
    resolved_output = output_name if output_name in avail_outputs else avail_outputs[0]
    out: List[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = np.stack(tensors[i : i + batch_size], axis=0).astype(np.float32)
        emb = session.run([resolved_output], {input_name: batch})[0].astype(np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        out.append(emb / np.clip(norms, 1e-8, None))
    return np.concatenate(out, axis=0)


def sanity_check_index(
    out_dir: Path,
    manifest: Dict[str, Any],
    expected_model_sha256: str,
    partition_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    if str(manifest["model_sha256"]).lower() != expected_model_sha256.lower():
        raise RuntimeError("Index manifest model_sha256 mismatch")
    checked = {}
    pnames = partition_names or list((manifest.get("partitions") or {}).keys())
    for pname in pnames:
        p = manifest["partitions"][pname]
        fp = out_dir / p["file"]
        raw = fp.read_bytes()
        if len(raw) != int(p["size_bytes"]):
            raise RuntimeError(f"Partition {pname} size mismatch")
        if sha256_bytes(raw) != p["sha256"]:
            raise RuntimeError(f"Partition {pname} sha256 mismatch")
        n_rows, dim = int(p["shape"][0]), int(p["shape"][1])
        if n_rows != len(p["rows"]) or n_rows == 0 or dim != 128:
            raise RuntimeError(f"Partition {pname} invalid shape {p['shape']} vs {len(p['rows'])} rows")
        arr = np.frombuffer(raw, dtype="<f2").reshape(n_rows, dim).astype(np.float32)
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"Partition {pname} contains NaN/Inf")
        norms = np.linalg.norm(arr, axis=1)
        if float(norms.min()) < 0.99 or float(norms.max()) > 1.01:
            raise RuntimeError(f"Partition {pname} L2 norm out of bounds: [{norms.min()}, {norms.max()}]")
        # Self-retrieval sanity check on up to 32 deterministic vectors
        step = max(1, n_rows // 32)
        sample_idx = np.arange(0, n_rows, step)[:32]
        sims = arr[sample_idx] @ arr.T
        preds = np.argmax(sims, axis=1)
        exact_self = 0
        for q_pos, pred_idx in zip(sample_idx, preds):
            if p["rows"][int(q_pos)]["gameplay_form_id"] == p["rows"][int(pred_idx)]["gameplay_form_id"]:
                exact_self += 1
        if exact_self != len(sample_idx):
            raise RuntimeError(f"Partition {pname} self-retrieval failed: {exact_self}/{len(sample_idx)}")
        checked[pname] = {
            "rows": n_rows,
            "min_norm": round(float(norms.min()), 6),
            "max_norm": round(float(norms.max()), 6),
            "self_retrieval_ok": f"{exact_self}/{len(sample_idx)}",
        }
    return checked


def build_release_bundle(
    pinned_manifest: Dict[str, Any],
    onnx_path: Path,
    entries: List[Dict[str, Any]],
    chaldea_version: Dict[str, Any],
    chaldea_files_digest: str,
    gallery_fingerprint: str,
    out_dir: Path,
    index_version: str,
    intra_threads: int = 4,
    vision_config_path: Optional[Path] = DEFAULT_VISION_CONFIG_PATH,
    has_np_skill_metadata: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model_cfg = pinned_manifest["model"]
    index_cfg = pinned_manifest["index"]
    expected_model_sha = str(model_cfg["sha256"]).lower()
    actual_model_sha = sha256_file(onnx_path)
    if actual_model_sha != expected_model_sha:
        raise RuntimeError(f"ONNX SHA-256 mismatch: {actual_model_sha} != {expected_model_sha}")

    input_size = int(model_cfg["input"]["width"])
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    part_specs: Dict[str, Dict[str, Any]] = index_cfg["partitions"]
    part_tensors: Dict[str, List[np.ndarray]] = {pname: [] for pname in part_specs}
    part_rows: Dict[str, List[Dict[str, Any]]] = {pname: [] for pname in part_specs}

    # Index partitions by (kind, source) for O(1) routing during image preprocessing.
    # Also track primary entities per partition so optional `fallbackSource` + `fallbackViews`
    # seamlessly cover any entity whose primary source asset (e.g. `equipFace`) is absent.
    route_map: Dict[Tuple[str, str], List[Tuple[str, List[Dict[str, Any]], bool]]] = {}
    primary_entities_by_part: Dict[str, set] = {pname: set() for pname in part_specs}
    for pname, pspec in part_specs.items():
        kind = str(pspec["kind"])
        src = str(pspec.get("source", "faces"))
        route_map.setdefault((kind, src), []).append((pname, list(pspec["views"]), False))
        fb_src = pspec.get("fallbackSource")
        fb_views = pspec.get("fallbackViews")
        if fb_src and fb_views:
            route_map.setdefault((kind, str(fb_src)), []).append((pname, list(fb_views), True))

    for e in entries:
        ekind = str(e["kind"])
        esrc = str(e.get("source", "faces"))
        for pname, _, is_fallback in route_map.get((ekind, esrc), ()):
            if not is_fallback:
                primary_entities_by_part[pname].add(e["entity_id"])

    for e in entries:
        rkey = (str(e["kind"]), str(e.get("source", "faces")))
        targets = route_map.get(rkey)
        if not targets:
            continue
        active_targets = [
            (pname, views)
            for pname, views, is_fallback in targets
            if (not is_fallback) or (e["entity_id"] not in primary_entities_by_part[pname])
        ]
        if not active_targets:
            continue
        rgb = load_rgb_image(e["local_path"])
        base_meta = {
            "id": e["id"],
            "base_icon_id": e.get("base_icon_id", e["id"]),
            "entity_id": e["entity_id"],
            "gameplay_form_id": e["gameplay_form_id"],
            "kind": e["kind"],
            "source": e.get("source", "faces"),
            "asset_type": e.get("asset_type", e["kind"]),
            "name": e["name"],
        }
        if e.get("np_card_type"):
            base_meta["np_card_type"] = e["np_card_type"]
        if e.get("np_skill_changes"):
            base_meta["np_skill_changes"] = e["np_skill_changes"]
        full_t_cache: Optional[np.ndarray] = None
        for pname, views in active_targets:
            for v in views:
                box = list(v["box"])
                if box == [0.0, 0.0, 1.0, 1.0]:
                    if full_t_cache is None:
                        full_t_cache = preprocess_rgb(rgb, input_size=input_size)
                    t_arr = full_t_cache
                else:
                    cropped = crop_normalized_box(rgb, box)
                    t_arr = preprocess_rgb(cropped, input_size=input_size)
                part_tensors[pname].append(t_arr)
                part_rows[pname].append({**base_meta, "view": v["name"], "crop_box": box})

    index_dir = out_dir / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    partitions_info: Dict[str, Any] = {}
    total_index_bytes = 0
    total_vectors = 0
    archive_files = ["index_manifest.json"]

    for pname, pspec in part_specs.items():
        fname = str(pspec["file"])
        emb_f32 = embed_batch(session, part_tensors[pname])
        rows = part_rows[pname]
        emb_f16 = np.ascontiguousarray(emb_f32.astype("<f2"))
        p_path = index_dir / fname
        emb_f16.tofile(str(p_path))
        size_b = p_path.stat().st_size
        total_index_bytes += size_b
        total_vectors += int(emb_f16.shape[0])
        archive_files.append(fname)
        norms = np.linalg.norm(emb_f16.astype(np.float32), axis=1) if len(emb_f16) > 0 else np.array([1.0])
        partitions_info[pname] = {
            "file": fname,
            "kind": str(pspec["kind"]),
            "source": str(pspec.get("source", "faces")),
            "dtype": "float16_le",
            "shape": list(emb_f16.shape),
            "num_vectors": int(emb_f16.shape[0]),
            "embedding_dim": int(emb_f16.shape[1]) if emb_f16.ndim == 2 else 128,
            "size_bytes": size_b,
            "size_mb": round(size_b / (1024.0 ** 2), 4),
            "min_l2_norm_fp16": round(float(norms.min()), 6),
            "max_l2_norm_fp16": round(float(norms.max()), 6),
            "sha256": sha256_file(p_path),
            "rows": rows,
        }

    built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    schema_ver = int(pinned_manifest["schemaVersion"])
    build_config_digest, vision_cfg_sha, _ = compute_build_config_digest(pinned_manifest, vision_config_path)
    index_manifest = {
        "schema_version": schema_ver,
        "index_version": index_version,
        "built_utc": built_utc,
        "model_id": model_cfg["modelId"],
        "model_version": model_cfg["version"],
        "model_sha256": expected_model_sha,
        "chaldea_timestamp": int(chaldea_version.get("timestamp", 0)),
        "chaldea_utc": str(chaldea_version.get("utc", "")),
        "chaldea_files_digest": chaldea_files_digest,
        "gallery_fingerprint": gallery_fingerprint,
        "build_config_digest": build_config_digest,
        "vision_config_sha256": vision_cfg_sha,
        "preprocessing": model_cfg["input"],
        "has_np_skill_metadata": bool(has_np_skill_metadata),
        "total_vectors": total_vectors,
        "total_index_bytes": total_index_bytes,
        "total_index_mb": round(total_index_bytes / (1024.0 ** 2), 4),
        "partitions": partitions_info,
    }
    index_manifest_path = index_dir / "index_manifest.json"
    index_manifest_path.write_text(json.dumps(index_manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    sanity = sanity_check_index(index_dir, index_manifest, expected_model_sha, list(part_specs.keys()))

    # Optionally include calibrated vision_config.json inside the deterministic index ZIP for OTA delivery
    if vision_config_path is not None and vision_config_path.is_file():
        parsed_cfg = json.loads(vision_config_path.read_text(encoding="utf-8"))
        if not isinstance(parsed_cfg, dict):
            raise ValueError(f"vision_config.json must be a JSON object: {vision_config_path}")
        (index_dir / "vision_config.json").write_bytes(vision_config_path.read_bytes())
        archive_files.append("vision_config.json")

    # Package deterministic ZIP archive (flat file list for safe extraction)
    model_major = str(model_cfg["version"]).split(".")[0] or "v2"
    zip_name = f"fgaa-icon-index-{model_major}-{index_version}.zip"
    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fname in archive_files:
            fp = index_dir / fname
            zi = zipfile.ZipInfo(filename=fname, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, fp.read_bytes())

    zip_bytes = zip_path.stat().st_size
    zip_sha = sha256_file(zip_path)
    gh_repo = index_cfg["githubRepo"]
    release_tag = index_cfg["releaseTag"]
    asset_url = f"https://github.com/{gh_repo}/releases/download/{release_tag}/{zip_name}"

    # Build top-level OTA release manifest (`avatar-vision-manifest.json`)
    ota_manifest = {
        "schemaVersion": int(pinned_manifest["schemaVersion"]),
        "minAppFormatVersion": int(pinned_manifest["minAppFormatVersion"]),
        "generatedUtc": built_utc,
        "model": {
            "modelId": model_cfg["modelId"],
            "version": model_cfg["version"],
            "filename": model_cfg["filename"],
            "bytes": int(model_cfg["bytes"]),
            "sha256": expected_model_sha,
            "hfRepo": model_cfg["hfRepo"],
            "hfTag": model_cfg["hfTag"],
            "hfRevision": model_cfg["hfRevision"],
            "hfPath": model_cfg["hfPath"],
            "mirrors": model_cfg["mirrors"],
            "input": model_cfg["input"],
            "output": model_cfg["output"],
            **({"auxOutput": model_cfg["auxOutput"]} if model_cfg.get("auxOutput") else {}),
        },
        "index": {
            "version": index_version,
            "modelSha256": expected_model_sha,
            "chaldeaTimestamp": int(chaldea_version.get("timestamp", 0)),
            "chaldeaUtc": str(chaldea_version.get("utc", "")),
            "chaldeaFilesDigest": chaldea_files_digest,
            "galleryFingerprint": gallery_fingerprint,
            "buildConfigDigest": build_config_digest,
            "visionConfigSha256": vision_cfg_sha,
            "assetName": zip_name,
            "assetUrl": asset_url,
            "bytes": zip_bytes,
            "sha256": zip_sha,
            "totalVectors": total_vectors,
            "totalUncompressedBytes": total_index_bytes,
            "partitions": {
                pname: {
                    "file": p["file"],
                    "numVectors": p["num_vectors"],
                    "sizeBytes": p["size_bytes"],
                    "sha256": p["sha256"],
                }
                for pname, p in partitions_info.items()
            },
        },
    }
    ota_manifest_path = out_dir / "avatar-vision-manifest.json"
    ota_manifest_path.write_text(json.dumps(ota_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    sums_path = out_dir / "SHA256SUMS.txt"
    sums_lines = [
        f"{zip_sha}  {zip_name}",
        f"{sha256_file(ota_manifest_path)}  avatar-vision-manifest.json",
    ]
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    return {
        "changed": True,
        "index_version": index_version,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_vectors": total_vectors,
        "total_index_mb": round(total_index_bytes / (1024.0 ** 2), 4),
        "zip_name": zip_name,
        "zip_mb": round(zip_bytes / (1024.0 ** 2), 4),
        "zip_sha256": zip_sha,
        "ota_manifest_path": str(ota_manifest_path),
        "sanity": sanity,
    }


def load_previous_index_manifest(
    prev_manifest: Optional[Dict[str, Any]],
    prev_index_manifest_path: Optional[Path] = None,
    timeout: int = 60,
) -> Optional[Dict[str, Any]]:
    """Load the previous release's `index_manifest.json` (local file/zip or remote release ZIP) for catalog diffing."""
    if prev_index_manifest_path is not None and prev_index_manifest_path.is_file():
        if prev_index_manifest_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(prev_index_manifest_path, "r") as zf:
                return json.loads(zf.read("index_manifest.json").decode("utf-8"))
        return json.loads(prev_index_manifest_path.read_text(encoding="utf-8"))
    if not prev_manifest:
        return None
    asset_url = str((prev_manifest.get("index") or {}).get("assetUrl") or "").strip()
    if not (asset_url.startswith("http://") or asset_url.startswith("https://")):
        return None
    try:
        raw_zip, _ = http_get_bytes([asset_url], timeout=timeout, retries=2)
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            return json.loads(zf.read("index_manifest.json").decode("utf-8"))
    except Exception:
        return None


def _numeric_id_key(entity_id: str) -> Tuple[int, str]:
    digits = "".join(ch for ch in entity_id if ch.isdigit())
    return (int(digits) if digits else 0, entity_id)


def diff_catalog_entities(
    prev_index_manifest: Optional[Dict[str, Any]],
    new_index_manifest: Dict[str, Any],
) -> Dict[str, List[Tuple[str, str]]]:
    """Return newly added servants, costumes, and Craft Essences between two `index_manifest.json` snapshots."""
    if prev_index_manifest is None:
        return {"servants": [], "costumes": [], "ces": []}

    def extract_entities(idx_manifest: Dict[str, Any], part_key: str) -> Dict[str, str]:
        rows = ((idx_manifest.get("partitions") or {}).get(part_key) or {}).get("rows") or []
        out: Dict[str, str] = {}
        for r in rows:
            eid = str(r.get("entity_id") or "").strip()
            if eid and eid not in out:
                out[eid] = str(r.get("name") or eid).strip()
        return out

    def extract_costumes(idx_manifest: Dict[str, Any]) -> Dict[str, str]:
        rows = ((idx_manifest.get("partitions") or {}).get("servant_square") or {}).get("rows") or []
        out: Dict[str, str] = {}
        for r in rows:
            if str(r.get("asset_type") or "") != "costume":
                continue
            bid = str(r.get("base_icon_id") or r.get("id") or "").strip()
            if bid and bid not in out:
                out[bid] = str(r.get("name") or bid).strip()
        return out

    prev_svts = extract_entities(prev_index_manifest, "servant_square")
    new_svts = extract_entities(new_index_manifest, "servant_square")
    prev_ces = extract_entities(prev_index_manifest, "ce_square")
    new_ces = extract_entities(new_index_manifest, "ce_square")
    prev_cos = extract_costumes(prev_index_manifest)
    new_cos = extract_costumes(new_index_manifest)

    added_svts = sorted(
        [(eid, name) for eid, name in new_svts.items() if eid not in prev_svts],
        key=lambda x: _numeric_id_key(x[0]),
    )
    added_cos = sorted(
        [(bid, name) for bid, name in new_cos.items() if bid not in prev_cos],
        key=lambda x: _numeric_id_key(x[0]),
    )
    added_ces = sorted(
        [(eid, name) for eid, name in new_ces.items() if eid not in prev_ces],
        key=lambda x: _numeric_id_key(x[0]),
    )
    return {"servants": added_svts, "costumes": added_cos, "ces": added_ces}


def _format_entity_list_zh(title: str, items: List[Tuple[str, str]], collapse_threshold: int = 40) -> List[str]:
    if not items:
        return []
    lines = [f"### {title}（共 {len(items)} 项）", ""]
    bullet_lines = [f"- **{name}**（`{eid}`）" for eid, name in items]
    if len(items) > collapse_threshold:
        lines.append(f"<details><summary>展开查看全部 {len(items)} 项</summary>")
        lines.append("")
        lines.extend(bullet_lines)
        lines.append("")
        lines.append("</details>")
    else:
        lines.extend(bullet_lines)
    lines.append("")
    return lines


def render_release_notes_zh(
    pinned_manifest: Dict[str, Any],
    result: Dict[str, Any],
    new_index_manifest: Dict[str, Any],
    prev_manifest: Optional[Dict[str, Any]] = None,
    prev_index_manifest: Optional[Dict[str, Any]] = None,
) -> str:
    """Render Chinese GitHub Release notes including newly added servants, costumes, and CEs."""
    model_cfg = pinned_manifest["model"]
    model_ver = str(model_cfg.get("version", ""))
    hf_repo = str(model_cfg.get("hfRepo", "heptagon196/fgaa-models"))
    hf_tag = str(model_cfg.get("hfTag", ""))
    model_file = str(model_cfg.get("filename", ""))
    idx_ver = str(result.get("index_version", ""))
    zip_name = str(result.get("zip_name", ""))
    zip_mb = float(result.get("zip_mb", 0.0))
    total_vecs = int(result.get("total_vectors", 0))
    sanity = result.get("sanity") or {}

    svt_sq_n = int((sanity.get("servant_square") or {}).get("rows", 0))
    ce_sq_n = int((sanity.get("ce_square") or {}).get("rows", 0))
    ce_st_n = int((sanity.get("ce_strip") or {}).get("rows", 0))
    st_n = int((sanity.get("servant_status") or {}).get("rows", 0))
    cmd_n = int((sanity.get("servant_command") or {}).get("rows", 0))

    lines: List[str] = [
        "本 Release 由上游 [Chaldea Data](https://github.com/chaldea-center/chaldea-data) 与 [Atlas Academy](https://atlasacademy.io/) 官方素材自动构建，提供 FGAA 视觉识别引擎所需的 **5 分区 FP16 向量索引**。",
        "",
        "## 版本概览",
        "",
        f"- **索引版本**：`{idx_ver}`",
        f"- **绑定模型**：[`{hf_repo}`](https://huggingface.co/{hf_repo}) · `{model_ver}`（Tag `{hf_tag}`，`{model_file}`）",
        f"- **总向量数**：`{total_vecs:,}`（ZIP 压缩包 `{zip_name}`，约 `{zip_mb:.2f} MiB`）",
        f"- **分区明细**：`servant_square` `{svt_sq_n:,}` · `ce_square` `{ce_sq_n:,}` · `ce_strip` `{ce_st_n:,}` · `servant_status` `{st_n:,}` · `servant_command` `{cmd_n:,}`",
        "- **数据来源**：[chaldea-center/chaldea-data](https://github.com/chaldea-center/chaldea-data)（`https://data.chaldea.center`）· [Atlas Academy](https://atlasacademy.io/)",
        "",
        "## 本次新增内容",
        "",
    ]

    if prev_index_manifest is None:
        lines.append("- 当前为该索引通道基线发布（或未获取到上一版索引明细），已全量收录上述从者、灵衣与概念礼装。")
        lines.append("")
    else:
        diff = diff_catalog_entities(prev_index_manifest, new_index_manifest)
        prev_ver = str(((prev_manifest or {}).get("index") or {}).get("version") or prev_index_manifest.get("index_version") or "")
        if prev_ver:
            lines.append(f"> 对比上一版本：`{prev_ver}`")
            lines.append("")
        if not diff["servants"] and not diff["costumes"] and not diff["ces"]:
            lines.append("- 相比上一版本**无新增从者、灵衣或礼装**（本次为模型权重 / 索引视角 / 校准配置更新）。")
            lines.append("")
        else:
            lines.extend(_format_entity_list_zh("新增从者", diff["servants"]))
            lines.extend(_format_entity_list_zh("新增灵衣", diff["costumes"]))
            lines.extend(_format_entity_list_zh("新增概念礼装", diff["ces"]))

    lines.extend([
        "## 发布产物",
        "",
        "- `avatar-vision-manifest.json`：OTA 元数据与 SHA-256 校验清单",
        f"- `{zip_name}`：5 分区 FP16 向量索引压缩包（含 `vision_config.json`）",
        "- `SHA256SUMS.txt`：产物校验和",
        "",
    ])
    return "\n".join(lines)


def write_github_outputs(path: Optional[Path], values: Dict[str, Any]) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as f:
        for k, v in values.items():
            s = str(v).lower() if isinstance(v, bool) else str(v)
            f.write(f"{k}={s}\n")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--onnx", type=Path, default=None, help="Path to verified ONNX encoder")
    parser.add_argument("--chaldea-dir", type=Path, default=ROOT / ".cache/avatar-index-build/chaldea")
    parser.add_argument("--icon-cache", type=Path, default=ROOT / ".cache/avatar-index-build/icons")
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".cache/avatar-index-build/out")
    parser.add_argument("--prev-manifest", default=None, help="Previous avatar-vision-manifest.json URL or path")
    parser.add_argument("--check-only", action="store_true", help="Only run Stage 1+2 diff check without encoding")
    parser.add_argument("--force", action="store_true", help="Ignore previous manifest digest and force rebuild")
    parser.add_argument("--offline", action="store_true", help="Use local chaldea-dir and icon-cache without network")
    parser.add_argument("--max-ces", type=int, default=None, help="Optional cap on CEs (for fast local smoke tests)")
    parser.add_argument("--index-version", default=None, help="Override version label (default YYYYMMDD.<chaldea_ts>)")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads")
    parser.add_argument(
        "--vision-config",
        type=Path,
        default=DEFAULT_VISION_CONFIG_PATH,
        help="Optional vision_config.json to embed in the index ZIP for OTA delivery",
    )
    parser.add_argument(
        "--prev-index-manifest",
        type=Path,
        default=None,
        help="Optional previous index_manifest.json (or release .zip) for diffing newly added servants/CEs",
    )
    parser.add_argument(
        "--release-notes-out",
        type=Path,
        default=None,
        help="Optional path to write Chinese Markdown release notes (defaults to <out-dir>/release-notes.md)",
    )
    parser.add_argument("--github-output", type=Path, default=None, help="Path to $GITHUB_OUTPUT file")
    args = parser.parse_args(argv)

    pinned = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_model_sha = str(pinned["model"]["sha256"]).lower()
    build_config_digest, vision_cfg_sha, _ = compute_build_config_digest(pinned, args.vision_config)
    prev_for_notes = load_previous_manifest(args.prev_manifest) if args.prev_manifest else None
    prev = None if args.force else prev_for_notes
    chaldea_mirrors = list(pinned["index"]["chaldeaDataMirrors"])
    asset_mirrors = list(pinned["index"]["atlasAssetMirrors"])

    # Stage 1: fast version.json + build-config check when online
    if not args.offline and prev is not None:
        ver_urls = [f"{m.rstrip('/')}/version.json" for m in chaldea_mirrors]
        raw_ver, _ = http_get_bytes(ver_urls, timeout=30)
        ver_data = json.loads(raw_ver.decode("utf-8"))
        chaldea_digest, _ = compute_chaldea_files_digest(ver_data)
        stage1_changed, stage1_reason = evaluate_incremental_change(
            prev_manifest=prev,
            expected_model_sha=expected_model_sha,
            build_config_digest=build_config_digest,
            chaldea_files_digest=chaldea_digest,
            force=args.force,
        )
        if not stage1_changed:
            summary = {
                "changed": False,
                "stage": 1,
                "reason": stage1_reason,
                "chaldea_timestamp": ver_data.get("timestamp", 0),
                "chaldea_files_digest": chaldea_digest,
                "build_config_digest": build_config_digest,
                "vision_config_sha256": vision_cfg_sha,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            write_github_outputs(args.github_output, {"changed": False, "reason": stage1_reason})
            return 0

    # Stage 2: download/read servants.*, craftEssences.*, baseTds/Skills/Functions, compute gallery + build-config fingerprint
    ver_data, chaldea_digest, svt_files, ce_files, base_tds_path, base_skills_path, base_funcs_path = fetch_chaldea_shards(
        chaldea_dir=args.chaldea_dir,
        mirrors=chaldea_mirrors,
        offline=args.offline,
    )
    entries, gallery_fp, catalog_stats = build_catalog_entries(
        svt_files,
        ce_files,
        max_ces=args.max_ces,
        base_tds_path=base_tds_path,
        base_skills_path=base_skills_path,
        base_funcs_path=base_funcs_path,
    )
    stage2_changed, stage2_reason = evaluate_incremental_change(
        prev_manifest=prev,
        expected_model_sha=expected_model_sha,
        build_config_digest=build_config_digest,
        gallery_fingerprint=gallery_fp,
        force=args.force,
    )
    if not stage2_changed:
        summary = {
            "changed": False,
            "stage": 2,
            "reason": stage2_reason,
            "chaldea_timestamp": ver_data.get("timestamp", 0),
            "chaldea_files_digest": chaldea_digest,
            "gallery_fingerprint": gallery_fp,
            "build_config_digest": build_config_digest,
            "vision_config_sha256": vision_cfg_sha,
            **catalog_stats,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        write_github_outputs(args.github_output, {"changed": False, "reason": stage2_reason})
        return 0

    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    ts_part = int(ver_data.get("timestamp", 0))
    index_version = resolve_distinct_index_version(
        date_part=date_part,
        chaldea_timestamp=ts_part,
        build_config_digest=build_config_digest,
        prev_manifest=prev,
        explicit_index_version=args.index_version,
    )

    if args.check_only:
        summary = {
            "changed": True,
            "stage": 2,
            "reason": stage2_reason,
            "index_version": index_version,
            "chaldea_timestamp": ts_part,
            "chaldea_files_digest": chaldea_digest,
            "gallery_fingerprint": gallery_fp,
            "build_config_digest": build_config_digest,
            "vision_config_sha256": vision_cfg_sha,
            **catalog_stats,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        write_github_outputs(
            args.github_output,
            {
                "changed": True,
                "reason": stage2_reason,
                "index_version": index_version,
                "gallery_fingerprint": gallery_fp,
                "build_config_digest": build_config_digest,
            },
        )
        return 0

    if args.onnx is None or not args.onnx.is_file():
        raise SystemExit("--onnx must point to a verified ONNX model file when building index")

    deduped, dl_count, missing_count = ensure_icons_downloaded(
        entries=entries,
        icon_cache=args.icon_cache,
        asset_mirrors=asset_mirrors,
        offline=args.offline,
    )
    if not deduped:
        raise RuntimeError("No valid icon PNGs available to encode")

    result = build_release_bundle(
        pinned_manifest=pinned,
        onnx_path=args.onnx,
        entries=deduped,
        chaldea_version=ver_data,
        chaldea_files_digest=chaldea_digest,
        gallery_fingerprint=gallery_fp,
        out_dir=args.out_dir,
        index_version=index_version,
        intra_threads=args.threads,
        vision_config_path=args.vision_config,
        has_np_skill_metadata=bool(catalog_stats.get("has_np_skill_metadata")),
    )
    result["icons_downloaded"] = dl_count
    result["icons_missing"] = missing_count
    result["catalog"] = catalog_stats

    new_index_manifest = json.loads((args.out_dir / "index" / "index_manifest.json").read_text(encoding="utf-8"))
    prev_index_manifest = load_previous_index_manifest(
        prev_manifest=prev_for_notes,
        prev_index_manifest_path=args.prev_index_manifest,
    )
    notes_md = render_release_notes_zh(
        pinned_manifest=pinned,
        result=result,
        new_index_manifest=new_index_manifest,
        prev_manifest=prev_for_notes,
        prev_index_manifest=prev_index_manifest,
    )
    notes_path = args.release_notes_out or (args.out_dir / "release-notes.md")
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text(notes_md, encoding="utf-8")
    result["release_notes_path"] = str(notes_path)

    print(json.dumps(result, ensure_ascii=False, indent=2))
    write_github_outputs(
        args.github_output,
        {
            "changed": True,
            "index_version": index_version,
            "zip_name": result["zip_name"],
            "release_notes_path": str(notes_path),
            "total_vectors": result["total_vectors"],
            "servant_ascension_count": sum(
                1 for e in deduped if e.get("source") == "faces" and e.get("asset_type") == "ascension"
            ),
            "servant_costume_count": sum(
                1 for e in deduped if e.get("source") == "faces" and e.get("asset_type") == "costume"
            ),
            "servant_status_count": sum(1 for e in deduped if e.get("source") == "status"),
            "servant_command_count": sum(1 for e in deduped if e.get("source") == "commands"),
            "ce_count": sum(1 for e in deduped if e.get("kind") == "ce"),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
