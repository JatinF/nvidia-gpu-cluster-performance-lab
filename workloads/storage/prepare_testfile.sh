#!/usr/bin/env bash
# Create a disposable test file for read-only fio / gdsio benchmarks. Refuses to overwrite.
set -euo pipefail
TARGET="${1:?usage: prepare_testfile.sh /benchmark-data/testfile [size, default 16G]}"
SIZE="${2:-16G}"
if [ -e "$TARGET" ]; then echo "refusing to overwrite existing $TARGET" >&2; exit 1; fi
mkdir -p "$(dirname "$TARGET")"
fio --name=prepare --filename="$TARGET" --rw=write --bs=1M --size="$SIZE" --direct=1 --ioengine=libaio --iodepth=32
echo "prepared $TARGET ($SIZE). Read benchmark:"
echo "  fio --name=checkpoint-read --filename=$TARGET --rw=read --bs=1M --iodepth=32 --direct=1 --runtime=30 --time_based --readonly --output-format=json"
