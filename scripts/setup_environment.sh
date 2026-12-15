#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
python3 -m pip install -e ".[dev]"
python3 - << 'PY'
import shutil
import subprocess
checks = ["python3", "ffmpeg", "ffprobe"]
for name in checks:
    print(f"{name}: {shutil.which(name) or 'not found'}")
for command in (["ffmpeg", "-version"], ["ffprobe", "-version"]):
    if shutil.which(command[0]):
        print(subprocess.check_output(command, text=True).splitlines()[0])
encoder = shutil.which("SvtAv1EncApp")
if encoder:
    print(subprocess.check_output([encoder, "--version"], text=True, stderr=subprocess.STDOUT).splitlines()[0])
else:
    print("SvtAv1EncApp: not found")
print("Registered SVT-AV1 version: 4.3.0")
print("Registered libaom version: 3.12.1")
print("dav1d is required only when building the grain decoder.")
PY
python3 -c "import decoder_grain_forensics; print(decoder_grain_forensics.configure())"
