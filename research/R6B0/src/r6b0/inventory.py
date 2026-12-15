"""Official VISION inventory and deterministic source ordering."""

from __future__ import annotations

from .common import INVENTORY_PATH, selection_digest
from .protocol import DEVICES, FLAT_NAMESPACE, VIDEO_NAMESPACE


def load_official_urls() -> dict[str, list[str]]:
    grouped = {device["device_id"]: [] for device in DEVICES}
    prefixes = {device["official_dirname"]: device["device_id"] for device in DEVICES}
    for line in INVENTORY_PATH.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        marker = "/VISION/dataset/"
        if marker not in text:
            continue
        relative = text.split(marker, 1)[1]
        dirname = relative.split("/", 1)[0]
        if dirname not in prefixes:
            continue
        grouped[prefixes[dirname]].append(text)
    return grouped


def _relative(url: str, dirname: str) -> str:
    marker = f"/dataset/{dirname}/"
    return url.split(marker, 1)[1]


def _native_video(relative: str) -> bool:
    if not relative.startswith("videos/"):
        return False
    parts = relative.split("/")
    if len(parts) < 3:
        return False
    folder = parts[1]
    if folder.endswith("WA") or folder.endswith("YT"):
        return False
    name = parts[-1].lower()
    return name.endswith(".mov") or name.endswith(".mp4")


def classify(device: dict, urls: list[str]) -> dict[str, list[dict]]:
    dirname = device["official_dirname"]
    images = []
    flat_videos = []
    still_videos = []
    move_videos = []
    for url in urls:
        relative = _relative(url, dirname)
        row = {
            "device_id": device["device_id"],
            "official_dirname": dirname,
            "relative_path": relative,
            "url": url,
            "selection_key": "",
        }
        if relative.startswith("images/flat/") and relative.lower().endswith((".jpg", ".jpeg")):
            row["resource_class"] = "flat_still_image"
            row["selection_key"] = selection_digest(FLAT_NAMESPACE, device["device_id"], relative)
            images.append(row)
        elif _native_video(relative) and relative.startswith("videos/flat/"):
            row["resource_class"] = "flat_video"
            row["scenario"] = "flat"
            row["capture_mode"] = _mode(relative)
            row["selection_key"] = selection_digest(VIDEO_NAMESPACE, device["device_id"], relative)
            flat_videos.append(row)
        elif _native_video(relative) and (relative.startswith("videos/indoor/") or relative.startswith("videos/outdoor/")):
            mode = _mode(relative)
            row["scenario"] = "indoor" if "/indoor/" in relative else "outdoor"
            row["capture_mode"] = mode
            row["selection_key"] = selection_digest(VIDEO_NAMESPACE, device["device_id"], relative)
            if mode == "still":
                row["resource_class"] = "natural_still_video"
                still_videos.append(row)
            elif mode == "move":
                row["resource_class"] = "natural_move_video"
                move_videos.append(row)
    images.sort(key=lambda row: (row["selection_key"], row["relative_path"]))
    for bucket in (flat_videos, still_videos, move_videos):
        bucket.sort(key=lambda row: (row["selection_key"], row["relative_path"]))
    return {
        "flat_images": images,
        "flat_videos": flat_videos,
        "still_videos": still_videos,
        "move_videos": move_videos,
    }


def _mode(relative: str) -> str:
    name = relative.rsplit("/", 1)[-1]
    if "_still_" in name:
        return "still"
    if "_move_" in name:
        return "move"
    if "_panrot_" in name:
        return "panrot"
    return "unlabeled"


def inventory_rows() -> list[dict]:
    urls = load_official_urls()
    rows = []
    for device in DEVICES:
        classes = classify(device, urls[device["device_id"]])
        for kind, items in classes.items():
            for index, item in enumerate(items):
                rows.append(
                    {
                        "device_id": device["device_id"],
                        "official_dirname": device["official_dirname"],
                        "model": device["model"],
                        "cohort_role": device["role"],
                        "previously_used_in_priv12": device["previously_used_in_priv12"],
                        "bucket": kind,
                        "order_index": index,
                        "resource_class": item["resource_class"],
                        "scenario": item.get("scenario", "flat_image"),
                        "capture_mode": item.get("capture_mode", "still_image"),
                        "relative_path": item["relative_path"],
                        "url": item["url"],
                        "selection_key": item["selection_key"],
                        "license": "CC BY-SA 4.0",
                    }
                )
    return rows
