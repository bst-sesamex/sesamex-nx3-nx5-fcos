#!/bin/sh
# Runs fcos-resnet50-det on test_data/000000000139.jpg and writes test_data/fcos-resnet50-det_inferresult.jpg
# (or fcos-resnet50-det-a1000_inferresult.jpg on a1000).
# Usage: sh run_demo.sh [a1000|c1200]
set -e
cd "$(dirname "$0")"
CHIP=$(echo "${1:-c1200}" | tr '[:upper:]' '[:lower:]' | sed 's/^-//')
case "$CHIP" in
  a1000|c1200) ;;
  *) echo "usage: sh run_demo.sh [a1000|c1200]" >&2; exit 1 ;;
esac
if [ -n "${BSNN_ROOT:-}" ]; then
  export LD_LIBRARY_PATH="$BSNN_ROOT/lib:$LD_LIBRARY_PATH"
fi
V=fcos-resnet50-det
if [ "$CHIP" = "a1000" ]; then
  OUT="../../test_data/${V}-a1000_inferresult.jpg"
else
  OUT="../../test_data/${V}_inferresult.jpg"
fi
"./build-$CHIP/fcos_resnet50_det" -i ../../test_data/000000000139.jpg \
  -m "$(pwd)/../../model/$CHIP/$V-$CHIP/$V.meta" -o "$OUT" -l 20
