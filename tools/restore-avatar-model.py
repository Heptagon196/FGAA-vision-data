"""Restore and verify the pinned FGAA avatar/CE icon embedding ONNX model (and optional baseline FP16 index).

Mirrors `tools/restore-ocr-model.py` conventions:
- Never commits `.onnx` or `.fp16` binaries into Git.
- Reads pinned HF Hub commit SHA, byte length, and SHA-256 from `resources/avatar-model/manifest.json`.
- Supports official Hugging Face Hub, HF-Mirror, or a custom HTTPS endpoint (plus standard HTTP_PROXY/HTTPS_PROXY).
- Supports `--verify` for offline zero-write CI/build checks.
- Optionally restores the latest matching 5-partition FP16 index (`--with-index`) from GitHub Releases
  (strictly enforcing `index.modelSha256 == model.sha256` and `schemaVersion <= 2`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "resources/avatar-model/manifest.json"
DEFAULT_VISION_CONFIG_PATH = ROOT / "resources/avatar-model/vision_config.json"
DEFAULT_CACHE_DIR = ROOT / ".cache/avatar-model-source"
DEFAULT_TARGETS = (
    ROOT / "resources/mxu/resource/model/avatar",
    ROOT / "resources/maa/model/avatar",
)
SUPPORTED_SCHEMA_VERSION = 3
USER_AGENT = "FGAA-AvatarModelRestore/3.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_hf_bases(mirror: str, manifest: dict) -> list[str]:
    model_mirrors = list(manifest["model"].get("mirrors") or ["https://huggingface.co", "https://hf-mirror.com"])
    if mirror == "auto":
        return [m.rstrip("/") for m in model_mirrors]
    if mirror == "official":
        return ["https://huggingface.co"]
    if mirror == "hf-mirror":
        return ["https://hf-mirror.com"]
    if mirror.startswith("https://") or mirror.startswith("http://"):
        return [mirror.rstrip("/")]
    raise ValueError(f"Unsupported HF mirror: {mirror!r}")


def apply_github_prefix(url: str, github_proxy: str | None) -> str:
    if not github_proxy:
        return url
    prefix = github_proxy.rstrip("/")
    if not (prefix.startswith("https://") or prefix.startswith("http://")):
        raise ValueError(f"Unsupported GitHub proxy prefix: {github_proxy!r}")
    return f"{prefix}/{url}"


def download_bytes(urls: list[str], timeout: int = 120) -> tuple[bytes, str]:
    last_error: Exception | None = None
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            return data, url
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
    raise RuntimeError(f"Download failed from all candidates ({urls}): {last_error}") from last_error


def is_valid_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    if expected_bytes > 0 and path.stat().st_size != expected_bytes:
        return False
    return sha256_file(path) == expected_sha256.lower()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def restore_model(
    manifest: dict,
    targets: list[Path],
    cache_dir: Path,
    mirror: str,
    verify_only: bool,
    local_source: Path | None = None,
) -> Path:
    m = manifest["model"]
    filename = str(m["filename"])
    expected_bytes = int(m["bytes"])
    expected_sha256 = str(m["sha256"]).lower()
    cache_path = cache_dir / filename

    if verify_only:
        missing = [str(t / filename) for t in targets if not is_valid_file(t / filename, expected_bytes, expected_sha256)]
        if missing:
            raise SystemExit(f"Missing or invalid avatar ONNX model: {', '.join(missing)}")
        print(f"Verified {filename} ({expected_bytes} B, sha256={expected_sha256[:12]}...) in {len(targets)} target(s).")
        return targets[0] / filename

    # 1. Obtain verified model in cache
    if is_valid_file(cache_path, expected_bytes, expected_sha256):
        source_desc = f"cache ({cache_path})"
    elif local_source is not None and is_valid_file(local_source, expected_bytes, expected_sha256):
        cache_dir.mkdir(parents=True, exist_ok=True)
        write_atomic(cache_path, local_source.read_bytes())
        source_desc = f"local ({local_source})"
    else:
        bases = resolve_hf_bases(mirror, manifest)
        urls = [f"{base}/{m['hfRepo']}/resolve/{m['hfRevision']}/{m['hfPath']}" for base in bases]
        data, used_url = download_bytes(urls, timeout=180)
        if len(data) != expected_bytes:
            raise SystemExit(
                f"Downloaded {filename} size mismatch from {used_url}: got {len(data)} B, expected {expected_bytes} B"
            )
        actual_sha = hashlib.sha256(data).hexdigest().lower()
        if actual_sha != expected_sha256:
            raise SystemExit(
                f"Downloaded {filename} SHA-256 mismatch from {used_url}: got {actual_sha}, expected {expected_sha256}"
            )
        write_atomic(cache_path, data)
        source_desc = used_url

    # 2. Copy atomically into all target directories (alongside default vision_config.json if present)
    model_bytes = cache_path.read_bytes()
    vision_cfg_bytes = (
        DEFAULT_VISION_CONFIG_PATH.read_bytes()
        if DEFAULT_VISION_CONFIG_PATH.is_file()
        else None
    )
    for target in targets:
        dest = target / filename
        if not is_valid_file(dest, expected_bytes, expected_sha256):
            write_atomic(dest, model_bytes)
        if vision_cfg_bytes is not None:
            cfg_dest = target / "vision_config.json"
            if not cfg_dest.is_file() or cfg_dest.read_bytes() != vision_cfg_bytes:
                write_atomic(cfg_dest, vision_cfg_bytes)

    print(f"Restored {filename} ({expected_bytes} B, sha256={expected_sha256[:12]}...) from {source_desc}.")
    return targets[0] / filename


def verify_index_dir(
    index_dir: Path,
    expected_model_sha256: str,
    required_partitions: tuple[str, ...] = (
        "servant_square",
        "ce_square",
        "ce_strip",
        "servant_status",
        "servant_command",
    ),
) -> dict:
    manifest_file = index_dir / "index_manifest.json"
    if not manifest_file.is_file():
        raise ValueError(f"Missing {manifest_file}")
    idx = json.loads(manifest_file.read_text(encoding="utf-8"))
    if str(idx.get("model_sha256", "")).lower() != expected_model_sha256.lower():
        raise ValueError(
            f"Index model_sha256 mismatch: {idx.get('model_sha256')} != {expected_model_sha256}"
        )
    partitions = idx.get("partitions") or {}
    for pname in required_partitions:
        if pname not in partitions:
            raise ValueError(f"Index missing partition {pname!r}")
        p = partitions[pname]
        fp = index_dir / p["file"]
        if not is_valid_file(fp, int(p["size_bytes"]), str(p["sha256"])):
            raise ValueError(f"Index partition {fp} failed size/SHA-256 verification")
    return idx


def restore_index(
    manifest: dict,
    targets: list[Path],
    cache_dir: Path,
    github_proxy: str | None,
    verify_only: bool,
    index_manifest_url: str | None = None,
) -> None:
    expected_model_sha = str(manifest["model"]["sha256"]).lower()
    required_partitions = tuple((manifest.get("index", {}).get("partitions") or {}).keys()) or (
        "servant_square",
        "ce_square",
        "ce_strip",
        "servant_status",
        "servant_command",
    )
    if verify_only:
        for t in targets:
            verify_index_dir(t / "index", expected_model_sha, required_partitions)
        print(f"Verified {len(required_partitions)}-partition FP16 index in {len(targets)} target(s).")
        return

    manifest_url = index_manifest_url or str(manifest["index"]["manifestUrl"])
    urls = [apply_github_prefix(manifest_url, github_proxy)]
    if github_proxy:
        urls.append(manifest_url)
    raw_manifest, used_url = download_bytes(urls, timeout=60)
    remote = json.loads(raw_manifest.decode("utf-8"))

    schema_ver = int(remote.get("schemaVersion", 0))
    if schema_ver > SUPPORTED_SCHEMA_VERSION:
        raise SystemExit(
            f"Remote avatar-vision-manifest schemaVersion={schema_ver} > supported {SUPPORTED_SCHEMA_VERSION}"
        )
    remote_model_sha = str(remote.get("model", {}).get("sha256", "")).lower()
    idx_meta = remote.get("index") or {}
    idx_model_sha = str(idx_meta.get("modelSha256", "")).lower()
    if remote_model_sha != expected_model_sha or idx_model_sha != expected_model_sha:
        raise SystemExit(
            f"Remote index is bound to model sha256={idx_model_sha}, incompatible with pinned {expected_model_sha}"
        )

    asset_url = str(idx_meta["assetUrl"])
    asset_bytes = int(idx_meta["bytes"])
    asset_sha = str(idx_meta["sha256"]).lower()
    zip_name = str(idx_meta["assetName"])
    cached_zip = cache_dir / zip_name

    if not is_valid_file(cached_zip, asset_bytes, asset_sha):
        z_urls = [apply_github_prefix(asset_url, github_proxy)]
        if github_proxy:
            z_urls.append(asset_url)
        z_data, _ = download_bytes(z_urls, timeout=180)
        if len(z_data) != asset_bytes or hashlib.sha256(z_data).hexdigest().lower() != asset_sha:
            raise SystemExit(f"Downloaded index archive {zip_name} failed size/SHA-256 verification")
        write_atomic(cached_zip, z_data)

    # Extract safely into a temp staging dir, validate every partition, then swap atomically
    with tempfile.TemporaryDirectory(prefix="fgaa-avatar-idx-") as tmp_str:
        tmp_dir = Path(tmp_str)
        with zipfile.ZipFile(io.BytesIO(cached_zip.read_bytes()), "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 1:
                    raise SystemExit(f"Rejected unsafe archive member path: {member.filename!r}")
                (tmp_dir / rel.name).write_bytes(zf.read(member))
        idx_info = verify_index_dir(tmp_dir, expected_model_sha, required_partitions)
        for target in targets:
            dest_idx = target / "index"
            dest_idx.mkdir(parents=True, exist_ok=True)
            for item in tmp_dir.iterdir():
                write_atomic(dest_idx / item.name, item.read_bytes())

    print(
        f"Restored {len(required_partitions)}-partition FP16 index v{idx_meta.get('version')} "
        f"({idx_info.get('total_vectors')} vectors, {asset_bytes} B zip) from {used_url}."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help="Path to avatar model manifest.json")
    parser.add_argument("--verify", action="store_true", help="Verify installed files without network or writes")
    parser.add_argument(
        "--mirror",
        default="auto",
        help="HF mirror: auto (official -> hf-mirror), official, hf-mirror, or custom base URL",
    )
    parser.add_argument("--dest", type=Path, action="append", default=[], help="Custom target directory (repeatable)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Download cache directory")
    parser.add_argument("--local-source", type=Path, default=None, help="Optional local ONNX file to import offline")
    parser.add_argument("--with-index", action="store_true", help="Also restore/verify baseline FP16 index from Release")
    parser.add_argument("--github-proxy", default=None, help="Optional GitHub mirror prefix URL for index download")
    parser.add_argument("--index-manifest-url", default=None, help="Override remote avatar-vision-manifest.json URL")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    targets = args.dest if args.dest else list(DEFAULT_TARGETS)
    restore_model(
        manifest=manifest,
        targets=targets,
        cache_dir=args.cache_dir,
        mirror=args.mirror,
        verify_only=args.verify,
        local_source=args.local_source,
    )
    if args.with_index:
        restore_index(
            manifest=manifest,
            targets=targets,
            cache_dir=args.cache_dir,
            github_proxy=args.github_proxy,
            verify_only=args.verify,
            index_manifest_url=args.index_manifest_url,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
