"""Build the primary handoff and the supplemental raw-evidence archive."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

from .common import R2B, ROOT, log, sha256_file
from .rules import REPRESENTATIVE_ENCODED_DEVICES, REPRESENTATIVE_ENCODED_PROFILES, REPRESENTATIVE_RAW

PRIMARY_NAME = "PRIV12_R2B_PI_HANDOFF.zip"
SUPPLEMENTAL_NAME = "PRIV12_R2B_SUPPLEMENTAL_RAW.zip"


def _zip_members(destination: Path, files: list[tuple[Path, str]]) -> dict:
    hashes = []
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for path, arcname in files:
            archive.write(path, arcname)
            hashes.append(f"{sha256_file(path)}  {arcname}")
        manifest = "\n".join(hashes) + "\n"
        archive.writestr("manifests/r2b_internal_sha256.txt", manifest)
    return {"member_manifest_lines": len(hashes), "manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest()}


def verify_zip(destination: Path) -> dict:
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad:
            return {"pass": False, "crc_failure": bad}
        manifest = archive.read("manifests/r2b_internal_sha256.txt").decode().splitlines()
        listed = {}
        for line in manifest:
            digest, name = line.split(None, 1)
            listed[name] = digest
        names = set(archive.namelist())
        if set(listed) | {"manifests/r2b_internal_sha256.txt"} != names:
            return {"pass": False, "reason": "zip member set does not match the internal manifest"}
        mismatches = []
        for name, digest in listed.items():
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != digest:
                mismatches.append(name)
        return {"pass": not mismatches, "members": len(names), "mismatches": mismatches, "crc": "ok"}


def build() -> dict:
    primary_files = _primary_files()
    supplemental_files = _supplemental_files()
    cross = {
        "primary_zip": PRIMARY_NAME,
        "supplemental_zip": SUPPLEMENTAL_NAME,
        "primary_count": len(primary_files),
        "supplemental_count": len(supplemental_files),
        "rule": "Primary contains code, freeze, manifests, results, figures, logs, all fingerprints, all new bitstreams, and the pre-registered representative raw arrays. Supplemental contains the full arrays directory.",
    }
    cross_path = R2B / "manifests" / "r2b_archive_cross_reference.json"
    # The cross reference is an output written after the freeze. It is not part of the frozen implementation list.
    from .common import write_json
    write_json(cross_path, cross)
    primary_files.append((cross_path, "manifests/r2b_archive_cross_reference.json"))
    stage = ROOT / "PRIV12_R2B_STAGE_SHA256.txt"
    if stage.exists():
        primary_files.append((stage, "reports/PRIV12_R2B_STAGE_SHA256.txt"))
    primary_zip = ROOT / PRIMARY_NAME
    supplemental_zip = ROOT / SUPPLEMENTAL_NAME
    log(f"writing primary zip with {len(primary_files)} files")
    _zip_members(primary_zip, primary_files)
    primary_check = verify_zip(primary_zip)
    log(f"writing supplemental zip with {len(supplemental_files)} files")
    _zip_members(supplemental_zip, supplemental_files)
    supplemental_check = verify_zip(supplemental_zip)
    primary_sha = sha256_file(primary_zip)
    supplemental_sha = sha256_file(supplemental_zip)
    (ROOT / f"{PRIMARY_NAME}.sha256").write_text(f"{primary_sha}  {PRIMARY_NAME}\n", encoding="utf-8")
    (ROOT / f"{SUPPLEMENTAL_NAME}.sha256").write_text(f"{supplemental_sha}  {SUPPLEMENTAL_NAME}\n", encoding="utf-8")
    return {
        "primary_zip": str(primary_zip),
        "primary_bytes": primary_zip.stat().st_size,
        "primary_sha256": primary_sha,
        "primary_verify": primary_check,
        "supplemental_zip": str(supplemental_zip),
        "supplemental_bytes": supplemental_zip.stat().st_size,
        "supplemental_sha256": supplemental_sha,
        "supplemental_verify": supplemental_check,
    }


def _primary_files() -> list[tuple[Path, str]]:
    folders = ["src", "tests", "configs", "manifests", "results", "figures", "witnesses", "logs", "reports", "bitstreams", "fingerprints"]
    files = []
    for folder in folders:
        root = R2B / folder
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc" and path.name not in {".DS_Store", "r2b_archive_cross_reference.json"}:
                files.append((path, path.relative_to(R2B).as_posix()))
    for device, role in REPRESENTATIVE_RAW:
        for relative in (
            f"arrays/canonical/{device}_{role}_S640_0_207.yuv",
            f"arrays/canonical/{device}_{role}_S640_0_207.json",
            f"arrays/canonical/{device}_{role}_S640_n96.yuv",
            f"arrays/residuals/native/{device}_{role}_S640_w2.npy",
            f"arrays/residuals/native/{device}_{role}_S640_w2.json",
        ):
            path = R2B / relative
            if path.exists():
                files.append((path, relative))
    for profile in REPRESENTATIVE_ENCODED_PROFILES:
        for device, role in REPRESENTATIVE_ENCODED_DEVICES:
            for relative in (
                f"bitstreams/{device}_{role}_{profile}.mp4",
                f"arrays/decoded/{device}_{role}_{profile}_off.yuv",
                f"arrays/decoded/{device}_{role}_{profile}_on.yuv",
                f"arrays/residuals/encoded/{device}_{role}_{profile}_off_w2.npy",
                f"arrays/residuals/encoded/{device}_{role}_{profile}_on_w2.npy",
                f"arrays/grain/{device}_{role}_{profile}_luma_g.npy",
            ):
                path = R2B / relative
                if path.exists() and not any(existing[1] == relative for existing in files):
                    files.append((path, relative))
    return files


def _supplemental_files() -> list[tuple[Path, str]]:
    root = R2B / "arrays"
    files = []
    if root.exists():
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.name != ".DS_Store":
                files.append((path, path.relative_to(R2B).as_posix()))
    return files


def write_stage_index() -> Path:
    destination = ROOT / "PRIV12_R2B_STAGE_SHA256.txt"
    lines = []
    for path in sorted(R2B.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".DS_Store":
            continue
        if path.resolve() == destination.resolve():
            continue
        lines.append(f"{sha256_file(path)}  {path.relative_to(R2B).as_posix()}")
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return destination
