#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$root"
python -m pip install -U pip
python -m pip install -e ".[dev]"
python - << 'PY'
import shutil
import subprocess
import sys
print(f"python: {sys.version.split()[0]}")
if sys.version_info < (3, 13):
    raise SystemExit("The reference environment is Python 3.13. Create the virtual environment with python3.13.")
checks = ["ffmpeg", "ffprobe"]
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
bundled="$root/toolchain/libaom/3.12.1/bin/aomenc"
if [ -x "$bundled" ]; then
  "$bundled" --help 2>&1 | awk '/AOMedia Project AV1 Encoder/{print; exit}'
else
  echo "bundled aomenc 3.12.1: not found"
fi
python -c "import decoder_grain_forensics; print(decoder_grain_forensics.configure())"
