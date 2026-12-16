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
from pathlib import Path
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
print("SVT-AV1 4.3.0 is the temporal-origin encoder.")
historical = Path("toolchain/svt-av1/4.0.1/bin/SvtAv1EncApp")
if historical.is_file():
    print(subprocess.check_output([str(historical), "--version"], text=True, stderr=subprocess.STDOUT).splitlines()[0])
else:
    print("SVT-AV1 4.0.1: not built. Run scripts/build_svt_av1_4_0_1.sh")
print("SVT-AV1 4.3.0 does not replace bitstreams registered under 4.0.1.")
print("Registered libaom version: 3.12.1")
print("scripts/build_libaom_3_12_1.sh builds that release and does not substitute a newer libaom.")
print("dav1d is required only when building the grain decoder. Historical media used dav1d 1.5.5.")
PY
bundled="$root/toolchain/libaom/3.12.1/bin/aomenc"
if [ -x "$bundled" ]; then
  "$bundled" --help 2>&1 | awk '/AOMedia Project AV1 Encoder/{print; exit}'
else
  echo "bundled aomenc 3.12.1: not found"
fi
python -c "import decoder_grain_forensics; print(decoder_grain_forensics.configure())"
