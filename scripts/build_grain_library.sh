#!/bin/sh
# Build the dav1d film-grain wrapper used by paired decoding.
# Darwin writes libpriv12grain_r2b.dylib. Linux writes libpriv12grain_r2b.so.
# The historical reference library was built on macOS against dav1d 1.5.5.
# A different dav1d does not establish the same bitstream identities.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
source="$root/research/R2B/src/decoder/priv12_grain.c"
build="$root/research/R2B/build"
mkdir -p "$build"

if pkg-config --exists dav1d 2>/dev/null; then
  cflags=$(pkg-config --cflags dav1d)
  libs=$(pkg-config --libs dav1d)
elif [ "$(uname -s)" = "Darwin" ] && [ -d /opt/homebrew/include ]; then
  cflags="-I/opt/homebrew/include"
  libs="-L/opt/homebrew/lib -ldav1d"
else
  echo "dav1d headers were not found. Install dav1d and pkg-config, then rerun this script." >&2
  exit 1
fi

system=$(uname -s)
if [ "$system" = "Darwin" ]; then
  out="$build/libpriv12grain_r2b.dylib"
  # shellcheck disable=SC2086
  cc -dynamiclib -O2 $cflags -install_name "$out" -o "$out" "$source" $libs
elif [ "$system" = "Linux" ]; then
  out="$build/libpriv12grain_r2b.so"
  # shellcheck disable=SC2086
  cc -shared -fPIC -O2 $cflags -o "$out" "$source" $libs
else
  echo "No grain-decoder build is provided for $system." >&2
  exit 1
fi

echo "built $out"
if pkg-config --exists dav1d 2>/dev/null; then
  echo "linked dav1d $(pkg-config --modversion dav1d)"
fi
echo "Historical grain-decoder runs used dav1d 1.5.5. This build does not substitute a newer codec for those registered bitstream identities."
