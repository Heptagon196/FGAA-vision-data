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
     - `index_ce_strip.fp16`        (`extraAssets.faces`, `[2 * N_ce, 128]` dual-band `[0.18,0.46]` + `[0.26,0.58]`)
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

from gameplay_forms import resolve_gameplay_form_id  # noqa: E402

DEFAULT_MANIFEST_PATH = ROOT / "resources/avatar-model/manifest.json"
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


def compute_chaldea_files_digest(version_data: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]]]:
    files = version_data.get("files") or {}
    relevant: List[Dict[str, Any]] = []
    for fname in sorted(files.keys()):
        entry = files[fname]
        key = str(entry.get("key", ""))
        if key in ("servants", "craftEssences"):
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
) -> Tuple[Dict[str, Any], str, List[Path], List[Path]]:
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
        if not svt_files or not ce_files:
            raise RuntimeError(f"Offline chaldea_dir missing servants.*.json or craftEssences.*.json: {chaldea_dir}")
        return version_data, digest, svt_files, ce_files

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
    return version_data, digest, svt_files, ce_files


def build_catalog_entries(
    svt_files: List[Path],
    ce_files: List[Path],
    max_ces: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
    """Build deterministic canonical catalog covering ALL playable servants and ALL Craft Essences."""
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
                if source_key == "faces" and rule_src.startswith("auto_") and entity_id not in seen_auto_entities:
                    seen_auto_entities.add(entity_id)
                    auto_multiform_entities.append({"entity_id": entity_id, "name": name, "reason": rule_src})
                entries.append(
                    {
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
                )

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
                if source_key == "faces" and "auto_costume" in rule_src:
                    auto_multiform_costumes.append(
                        {"id": item_id, "entity_id": entity_id, "name": name, "form_id": form_id, "reason": rule_src}
                    )
                entries.append(
                    {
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
                )

    ces: List[Dict[str, Any]] = []
    for p in ce_files:
        d = json.loads(p.read_text(encoding="utf-8"))
        ces.extend(d if isinstance(d, list) else d.values())
    ces.sort(key=lambda x: (int(x.get("collectionNo", 999999)), int(x["id"])))
    if max_ces is not None and max_ces > 0:
        ces = ces[:max_ces]

    for c in ces:
        ce_id = int(c["id"])
        equip_map = ((c.get("extraAssets") or {}).get("faces") or {}).get("equip") or {}
        if not equip_map:
            continue
        first_key = sorted(equip_map.keys(), key=lambda k: int(k) if str(k).isdigit() else 999)[0]
        url = equip_map[first_key]
        if not url:
            continue
        entity_id = f"ce_{ce_id}"
        entries.append(
            {
                "id": entity_id,
                "base_icon_id": entity_id,
                "entity_id": entity_id,
                "gameplay_form_id": entity_id,
                "kind": "ce",
                "source": "faces",
                "asset_type": "ce",
                "name": str(c.get("name", entity_id)),
                "rarity": int(c.get("rarity", 0)),
                "collection_no": int(c.get("collectionNo", 0)),
                "url": str(url),
            }
        )

    fp_payload = [
        (e["id"], e["entity_id"], e["gameplay_form_id"], e["kind"], e["source"], e["asset_type"], e["url"])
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
        "ce_candidates": sum(1 for e in entries if e["kind"] == "ce"),
        "auto_detected_multiform_entities": auto_multiform_entities,
        "auto_detected_multiform_costumes": auto_multiform_costumes,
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


def embed_batch(session: ort.InferenceSession, tensors: List[np.ndarray], batch_size: int = 64) -> np.ndarray:
    if not tensors:
        return np.zeros((0, 128), dtype=np.float32)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    out: List[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = np.stack(tensors[i : i + batch_size], axis=0).astype(np.float32)
        emb = session.run([output_name], {input_name: batch})[0].astype(np.float32)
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

    # Index partitions by (kind, source) for O(1) routing during image preprocessing
    route_map: Dict[Tuple[str, str], List[Tuple[str, Dict[str, Any]]]] = {}
    for pname, pspec in part_specs.items():
        rkey = (str(pspec["kind"]), str(pspec.get("source", "faces")))
        route_map.setdefault(rkey, []).append((pname, pspec))

    for e in entries:
        rkey = (str(e["kind"]), str(e.get("source", "faces")))
        targets = route_map.get(rkey)
        if not targets:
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
        full_t_cache: Optional[np.ndarray] = None
        for pname, pspec in targets:
            for v in pspec["views"]:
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
        "preprocessing": model_cfg["input"],
        "total_vectors": total_vectors,
        "total_index_bytes": total_index_bytes,
        "total_index_mb": round(total_index_bytes / (1024.0 ** 2), 4),
        "partitions": partitions_info,
    }
    index_manifest_path = index_dir / "index_manifest.json"
    index_manifest_path.write_text(json.dumps(index_manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    sanity = sanity_check_index(index_dir, index_manifest, expected_model_sha, list(part_specs.keys()))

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
        },
        "index": {
            "version": index_version,
            "modelSha256": expected_model_sha,
            "chaldeaTimestamp": int(chaldea_version.get("timestamp", 0)),
            "chaldeaUtc": str(chaldea_version.get("utc", "")),
            "chaldeaFilesDigest": chaldea_files_digest,
            "galleryFingerprint": gallery_fingerprint,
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
    parser.add_argument("--github-output", type=Path, default=None, help="Path to $GITHUB_OUTPUT file")
    args = parser.parse_args(argv)

    pinned = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_model_sha = str(pinned["model"]["sha256"]).lower()
    prev = None if args.force else load_previous_manifest(args.prev_manifest)
    chaldea_mirrors = list(pinned["index"]["chaldeaDataMirrors"])
    asset_mirrors = list(pinned["index"]["atlasAssetMirrors"])

    # Stage 1: fast version.json check when online
    if not args.offline and prev is not None:
        ver_urls = [f"{m.rstrip('/')}/version.json" for m in chaldea_mirrors]
        raw_ver, _ = http_get_bytes(ver_urls, timeout=30)
        ver_data = json.loads(raw_ver.decode("utf-8"))
        chaldea_digest, _ = compute_chaldea_files_digest(ver_data)
        prev_idx = prev.get("index") or {}
        if (
            str(prev_idx.get("chaldeaFilesDigest", "")).lower() == chaldea_digest
            and str(prev_idx.get("modelSha256", "")).lower() == expected_model_sha
        ):
            summary = {
                "changed": False,
                "stage": 1,
                "reason": "chaldea_files_unchanged",
                "chaldea_timestamp": ver_data.get("timestamp", 0),
                "chaldea_files_digest": chaldea_digest,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            write_github_outputs(args.github_output, {"changed": False, "reason": "chaldea_files_unchanged"})
            return 0

    # Stage 2: download/read servants.* & craftEssences.*, compute gallery fingerprint
    ver_data, chaldea_digest, svt_files, ce_files = fetch_chaldea_shards(
        chaldea_dir=args.chaldea_dir,
        mirrors=chaldea_mirrors,
        offline=args.offline,
    )
    entries, gallery_fp, catalog_stats = build_catalog_entries(svt_files, ce_files, max_ces=args.max_ces)
    if prev is not None:
        prev_idx = prev.get("index") or {}
        if (
            str(prev_idx.get("galleryFingerprint", "")).lower() == gallery_fp
            and str(prev_idx.get("modelSha256", "")).lower() == expected_model_sha
        ):
            summary = {
                "changed": False,
                "stage": 2,
                "reason": "gallery_fingerprint_unchanged",
                "chaldea_timestamp": ver_data.get("timestamp", 0),
                "chaldea_files_digest": chaldea_digest,
                "gallery_fingerprint": gallery_fp,
                **catalog_stats,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            write_github_outputs(args.github_output, {"changed": False, "reason": "gallery_fingerprint_unchanged"})
            return 0

    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    ts_part = int(ver_data.get("timestamp", 0))
    index_version = args.index_version or (f"{date_part}.{ts_part}" if ts_part > 0 else date_part)

    if args.check_only:
        summary = {
            "changed": True,
            "stage": 2,
            "reason": "forced" if args.force else ("no_previous_release" if prev is None else "gallery_changed"),
            "index_version": index_version,
            "chaldea_timestamp": ts_part,
            "chaldea_files_digest": chaldea_digest,
            "gallery_fingerprint": gallery_fp,
            **catalog_stats,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        write_github_outputs(
            args.github_output,
            {
                "changed": True,
                "index_version": index_version,
                "gallery_fingerprint": gallery_fp,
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
    )
    result["icons_downloaded"] = dl_count
    result["icons_missing"] = missing_count
    result["catalog"] = catalog_stats
    print(json.dumps(result, ensure_ascii=False, indent=2))
    write_github_outputs(
        args.github_output,
        {
            "changed": True,
            "index_version": index_version,
            "zip_name": result["zip_name"],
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
