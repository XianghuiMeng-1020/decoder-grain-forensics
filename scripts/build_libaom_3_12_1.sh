#!/bin/sh
# Build libaom 3.12.1. This does not download or use a newer libaom.
# The tracked binaries in toolchain/libaom/3.12.1 are the registered macOS build.
# A platform that cannot run them gets a separate tree at toolchain/libaom/3.12.1-local.
set -eu
root=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
version=3.12.1
registered="$root/toolchain/libaom/$version"
prefix="$root/toolchain/libaom/$version-local"
archive="$prefix/src/libaom-$version.tar.gz"
source_dir="$prefix/src/libaom-$version"
url="https://storage.googleapis.com/aom-releases/libaom-$version.tar.gz"
expected_sha256=9e9775180dec7dfd61a79e00bda3809d43891aee6b2e331ff7f26986207ea22e
expected_bytes=5497367

reports_version() {
  bin=$1
  if [ ! -x "$bin" ]; then
    return 1
  fi
  text=$("$bin" --help 2>&1 || true)
  printf '%s\n' "$text" | grep -F "AV1 Encoder $version" >/dev/null
}

if reports_version "$registered/bin/aomenc"; then
  echo "Using the registered libaom $version binary at $registered/bin/aomenc"
  echo "This script does not replace that binary and does not substitute a newer libaom."
  exit 0
fi

echo "The registered libaom $version binary did not run on this platform."
echo "Building $version into $prefix"
if ! command -v cmake >/dev/null 2>&1; then
  echo "cmake is required to build libaom $version" >&2
  exit 1
fi
mkdir -p "$prefix/src"
if [ ! -f "$archive" ]; then
  curl -fL --retry 3 --retry-delay 2 -o "$archive.partial" "$url"
  mv "$archive.partial" "$archive"
fi
actual_bytes=$(wc -c < "$archive" | tr -d ' ')
if [ "$actual_bytes" != "$expected_bytes" ]; then
  echo "libaom $version archive size mismatch" >&2
  exit 1
fi
if command -v shasum >/dev/null 2>&1; then
  actual_sha256=$(shasum -a 256 "$archive" | awk '{print $1}')
else
  actual_sha256=$(sha256sum "$archive" | awk '{print $1}')
fi
if [ "$actual_sha256" != "$expected_sha256" ]; then
  echo "libaom $version archive checksum mismatch" >&2
  echo "expected $expected_sha256" >&2
  echo "actual   $actual_sha256" >&2
  exit 1
fi
if [ ! -d "$source_dir" ]; then
  tar -xzf "$archive" -C "$prefix/src"
fi
cmake -S "$source_dir" -B "$prefix/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" -DENABLE_TESTS=0 -DENABLE_DOCS=0 -DENABLE_EXAMPLES=0
cmake --build "$prefix/build" --parallel
cmake --install "$prefix/build"
if ! reports_version "$prefix/bin/aomenc"; then
  echo "built aomenc did not report $version" >&2
  exit 1
fi
echo "libaom $version installed at $prefix"
echo "This local build is not a substitute for bitstreams registered with the macOS 3.12.1 binary."
echo "Cross-platform reproduction of those bitstreams is not established by compiling this tag."
