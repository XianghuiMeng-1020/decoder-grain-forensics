"""Bounded official downloads. One writer, resumable partials, finite retries."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from .common import NATIVE_ROOT, ROOT, log, sha256_file
from .protocol import DOWNLOAD_ATTEMPTS, REQUEST_GAP_SECONDS


def destination_for(device_id: str, relative_path: str) -> Path:
    return NATIVE_ROOT / device_id / relative_path


def _historical_candidates(relative_path: str) -> list[Path]:
    name = Path(relative_path).name
    native = ROOT / "datasets" / "VISION" / "native"
    return [native / name, native / "partial" / f"{name}.part"]


def _header_value(text: str, name: str) -> str | None:
    for line in text.splitlines():
        if line.lower().startswith(name.lower() + ":"):
            return line.split(":", 1)[1].strip()
    return None


def _request(url: str, output: Path | None, resume: bool) -> dict:
    header_dir = NATIVE_ROOT / "_headers"
    header_dir.mkdir(parents=True, exist_ok=True)
    header_path = header_dir / f"{os.getpid()}_{time.time_ns()}.headers"
    command = [
        "curl",
        "--http1.1",
        "--silent",
        "--show-error",
        "--location",
        "--fail",
        "--retry",
        "0",
        "--user-agent",
        "PRIV12-R6B0",
        "--dump-header",
        str(header_path),
    ]
    if output is not None:
        if resume:
            command.extend(["--continue-at", "-"])
        command.extend(["--output", str(output)])
    else:
        command.extend(["--head", "--output", os.devnull])
    command.append(url)
    started = time.monotonic()
    completed = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.monotonic() - started
    header_text = header_path.read_text(encoding="utf-8", errors="replace") if header_path.exists() else completed.stderr
    status = None
    for line in header_text.splitlines():
        if line.startswith("HTTP/"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                status = int(parts[1])
    return {
        "url": url,
        "status": status,
        "returncode": completed.returncode,
        "retry_after": _header_value(header_text, "Retry-After"),
        "content_length": _header_value(header_text, "Content-Length"),
        "elapsed_seconds": elapsed,
        "stderr": completed.stderr[-500:],
    }


def _sleep_for(response: dict) -> None:
    retry = response.get("retry_after")
    delay = REQUEST_GAP_SECONDS
    if retry and str(retry).isdigit():
        delay = max(delay, float(retry))
    time.sleep(min(delay, 120.0))


def acquire_file(device_id: str, relative_path: str, url: str, requests: list[dict]) -> dict:
    destination = destination_for(device_id, relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    head = _request(url, None, resume=False)
    head["method"] = "HEAD"
    requests.append(head)
    _sleep_for(head)
    expected = int(head["content_length"]) if head.get("content_length") and str(head["content_length"]).isdigit() else None
    if destination.exists() and destination.stat().st_size > 0 and (expected is None or destination.stat().st_size == expected):
        if _looks_valid(destination, relative_path):
            return _ready(destination, url, "existing_r6b0_copy", expected)
    for candidate in _historical_candidates(relative_path):
        if not candidate.exists() or candidate.stat().st_size == 0:
            continue
        if candidate.suffix == ".part" or candidate.name.endswith(".part"):
            continue
        if expected is not None and candidate.stat().st_size != expected:
            continue
        if not _looks_valid(candidate, relative_path):
            continue
        if destination.exists():
            destination.unlink()
        try:
            os.link(candidate, destination)
            method = "hardlink_existing_local"
        except OSError:
            shutil.copy2(candidate, destination)
            method = "copied_existing_local"
        log(f"reused {relative_path} via {method}")
        return _ready(destination, url, method, expected)
    partial = destination.with_suffix(destination.suffix + ".part")
    last = head
    failures = 0
    resumes = 0
    while failures < DOWNLOAD_ATTEMPTS and resumes < 40:
        if partial.exists() and not _looks_valid(partial, relative_path):
            partial.unlink()
        before = partial.stat().st_size if partial.exists() else 0
        last = _request(url, partial, resume=before > 0)
        last["method"] = "GET"
        last["attempt"] = failures + 1
        last["resume_cycle"] = resumes
        requests.append(last)
        after = partial.stat().st_size if partial.exists() else 0
        if last["returncode"] == 0 and partial.exists() and _looks_valid(partial, relative_path):
            if expected is None or after == expected:
                partial.replace(destination)
                log(f"downloaded {relative_path} bytes {destination.stat().st_size}")
                return _ready(destination, url, "downloaded", expected)
        if after > before and partial.exists() and _looks_valid(partial, relative_path):
            resumes += 1
            log(f"resume {relative_path} bytes {after} of {expected}")
            _sleep_for(last)
            continue
        failures += 1
        if _transport_error(last):
            time.sleep(20)
        _sleep_for(last)
    return {
        "ok": False,
        "relative_path": relative_path,
        "url": url,
        "status": last.get("status"),
        "reason": "download failed or the payload was not a native image or video",
        "transport": _transport_error(last),
    }


def _transport_error(response: dict) -> bool:
    if response.get("status") in {400, 401, 403, 404, 410}:
        return False
    text = response.get("stderr") or ""
    return any(token in text for token in ("curl: (6)", "curl: (7)", "curl: (18)", "curl: (28)", "curl: (52)", "curl: (56)"))


def _looks_valid(path: Path, relative_path: str) -> bool:
    with path.open("rb") as handle:
        magic = handle.read(16)
    lower = relative_path.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return magic.startswith(b"\xff\xd8\xff")
    if lower.endswith((".mov", ".mp4")):
        return b"ftyp" in magic or magic[4:8] == b"ftyp"
    return False


def _ready(path: Path, url: str, method: str, expected: int | None) -> dict:
    return {
        "ok": True,
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "url": url,
        "method": method,
        "content_length": expected,
    }
