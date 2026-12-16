#!/bin/sh
# Build SVT-AV1 4.0.1 into toolchain/svt-av1/4.0.1.
# This does not replace the system SVT-AV1 4.3.0 encoder.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
version=4.0.1
prefix="$root/toolchain/svt-av1/$version"
archive="$prefix/src/SVT-AV1-$version.tar.gz"
source_dir="$prefix/src/SVT-AV1-$version"
url="https://github.com/AOMediaCodec/SVT-AV1/archive/refs/tags/v$version.tar.gz"
expected_sha256=fb3e983b82955575e01bce260d2bee6551f329db8154e4a0f69947093354d3dc

if ! command -v nasm >/dev/null 2>&1; then
  echo "nasm is required to build SVT-AV1 $version" >&2
  exit 1
fi
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake is required to build SVT-AV1 $version" >&2
  exit 1
fi

mkdir -p "$prefix/src"
if [ ! -f "$archive" ]; then
  curl -fL --retry 3 --retry-delay 2 -o "$archive.partial" "$url"
  mv "$archive.partial" "$archive"
fi
actual_sha256=$(shasum -a 256 "$archive" | awk '{print $1}')
if [ "$actual_sha256" != "$expected_sha256" ]; then
  echo "SVT-AV1 $version archive checksum mismatch" >&2
  echo "expected $expected_sha256" >&2
  echo "actual   $actual_sha256" >&2
  exit 1
fi
if [ ! -d "$source_dir" ]; then
  tar -xzf "$archive" -C "$prefix/src"
fi
cmake -S "$source_dir" -B "$prefix/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix"
cmake --build "$prefix/build" --parallel
cmake --install "$prefix/build"
app="$prefix/bin/SvtAv1EncApp"
if [ "$(uname -s)" = "Darwin" ]; then
  if ! otool -l "$app" | grep -F '@loader_path/../lib' >/dev/null; then
    install_name_tool -add_rpath '@loader_path/../lib' "$app"
  fi
fi
version_text=$("$app" --version 2>&1 || true)
printf '%s\n' "$version_text"
printf '%s\n' "$version_text" | grep -F "v$version" >/dev/null
if printf '%s\n' "$version_text" | grep -F 'v4.3.0' >/dev/null; then
  echo "built encoder reports 4.3.0" >&2
  exit 1
fi
echo "SVT-AV1 $version installed at $prefix"
echo "The system SvtAv1EncApp is left unchanged."
