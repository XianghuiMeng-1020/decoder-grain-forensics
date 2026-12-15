#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
source="$root/research/R2B/src/decoder/priv12_grain.c"
out="$root/research/R2B/build/libpriv12grain_r2b.dylib"
mkdir -p "$root/research/R2B/build"
cc -dynamiclib -O2 -I/opt/homebrew/include -L/opt/homebrew/lib -ldav1d \
  -install_name "$out" -o "$out" "$source"
echo "built $out"
