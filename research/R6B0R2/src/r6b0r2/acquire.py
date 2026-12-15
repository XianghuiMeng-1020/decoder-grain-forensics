"""Resumable official downloads for this recovery stage.

One writer. An attempt that does not grow a valid partial consumes the
retry budget. Growing partials resume. At most two additional no-progress
attempts follow the first attempt.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from .common import LOGS, NATIVE_ROOT, log, sha256_file

MAX_NO_PROGRESS = 3
MAX_RESUMES = 40


def destination_for(device_id: str, relative_path: str) -> Path:
    return NATIVE_ROOT / device_id / relative_path


def _request(url: str, output: Path | None, resume: bool) -> dict:
    header_path = LOGS / "_headers" / f"{os.getpid()}_{time.time_ns()}.headers"
    header_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "curl",
        "--http1.1",
        "--silent",
        "--show-error",
        "--location",
        "--fail",
        "--retry",
        "0",
        "--speed-limit",
        "1024",
        "--speed-time",
        "30",
        "--user-agent",
        "PRIV12-R6B0R2",
        "--dump-header",
        str(header_path),
    ]
    if output is None:
        command.extend(["--head", "--output", os.devnull])
    else:
        if resume:
            command.extend(["--continue-at", "-"])
        command.extend(["--output", str(output)])
    command.append(url)
    import subprocess

    started = time.monotonic()
    completed = subprocess.run(command, capture_output=True, text=True)
    header_text = header_path.read_text(encoding="utf-8", errors="replace") if header_path.exists() else ""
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
        "content_length": _header_value(header_text, "Content-Length"),
        "retry_after": _header_value(header_text, "Retry-After"),
        "elapsed_seconds": time.monotonic() - started,
        "stderr": (completed.stderr or "")[-500:],
        "method": "HEAD" if output is None else "GET",
    }


def _header_value(text: str, name: str) -> str | None:
    for line in text.splitlines():
        if line.lower().startswith(name.lower() + ":"):
            return line.split(":", 1)[1].strip()
    return None


def _sleep(response: dict) -> None:
    delay = 1.0
    retry = response.get("retry_after")
    if retry and str(retry).isdigit():
        delay = max(delay, min(float(retry), 120.0))
    time.sleep(delay)


def _valid(path: Path, relative_path: str) -> bool:
    if not path.exists() or path.stat().st_size < 16:
        return False
    magic = path.read_bytes()[:16]
    lower = relative_path.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return magic.startswith(b"\xff\xd8\xff")
    if lower.endswith((".mov", ".mp4")):
        return b"ftyp" in magic
    return False


def _transport(response: dict) -> bool:
    if response.get("status") in {400, 401, 403, 404, 410}:
        return False
    text = response.get("stderr") or ""
    return any(token in text for token in ("curl: (6)", "curl: (7)", "curl: (18)", "curl: (28)", "curl: (52)", "curl: (56)"))


def acquire(device_id: str, relative_path: str, url: str, requests: list[dict]) -> dict:
    destination = destination_for(device_id, relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    head = _request(url, None, False)
    requests.append(head)
    _sleep(head)
    expected = int(head["content_length"]) if str(head.get("content_length") or "").isdigit() else None
    if destination.exists() and _valid(destination, relative_path) and (expected is None or destination.stat().st_size == expected):
        log(f"reuse complete {relative_path} {destination.stat().st_size}")
        return {"ok": True, "path": str(destination), "bytes": destination.stat().st_size, "sha256": sha256_file(destination), "method": "existing_complete", "content_length": expected}
    partial = destination.with_suffix(destination.suffix + ".part")
    failures = 0
    resumes = 0
    last = head
    while failures < MAX_NO_PROGRESS and resumes < MAX_RESUMES:
        before = partial.stat().st_size if partial.exists() else 0
        last = _request(url, partial, before > 0)
        last["attempt"] = failures + 1
        last["resume_cycle"] = resumes
        requests.append(last)
        after = partial.stat().st_size if partial.exists() else 0
        if last["returncode"] == 0 and partial.exists() and _valid(partial, relative_path) and (expected is None or after == expected):
            partial.replace(destination)
            log(f"downloaded {relative_path} {destination.stat().st_size}")
            return {"ok": True, "path": str(destination), "bytes": destination.stat().st_size, "sha256": sha256_file(destination), "method": "downloaded", "content_length": expected}
        if after > before and partial.exists() and _valid(partial, relative_path):
            resumes += 1
            log(f"resume {relative_path} {after} of {expected}")
            _sleep(last)
            continue
        failures += 1
        log(f"no-progress {relative_path} attempt {failures} status {last.get('status')} {last.get('stderr')[:180]}")
        if _transport(last):
            time.sleep(20)
        _sleep(last)
    return {"ok": False, "relative_path": relative_path, "url": url, "reason": "download failed within two additional no-progress attempts", "transport": _transport(last), "bytes": partial.stat().st_size if partial.exists() else 0}
