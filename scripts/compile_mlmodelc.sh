#!/usr/bin/env bash
set -euo pipefail

# Sequential Core ML compiler wrapper with free disk safety guard.
# Checks >= 2x model size free before starting, monitors free disk space
# against a 1.2 GiB safety floor during compilation, and removes the
# source .mlpackage after successful compilation unless --keep-mlpackage is set.

MIN_FREE_KB=1258291   # 1.2 GiB in 1024-byte blocks
KEEP_MLPACKAGE=0

usage() {
  cat <<'EOF'
Usage:
  compile_mlmodelc.sh [--keep-mlpackage] [--min-free-kb <KB>] <mlpackage_path> <out_dir>

Options:
  --keep-mlpackage      Do not delete the source .mlpackage after compilation
  --min-free-kb <KB>    Watchdog free-space floor in 1024-byte blocks (default: 1258291 ~= 1.2 GiB)
  -h, --help            Show this help message
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --keep-mlpackage)
      KEEP_MLPACKAGE=1
      shift
      ;;
    --min-free-kb)
      MIN_FREE_KB="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

if [[ "${#POSITIONAL[@]}" -ne 2 ]]; then
  usage >&2
  exit 1
fi

MLPKG="${POSITIONAL[0]}"
OUT_DIR="${POSITIONAL[1]}"

if [[ ! -d "$MLPKG" ]]; then
  echo "ERROR: $MLPKG not found or not a directory" >&2
  exit 1
fi

MODEL_KB=$(du -sk "$MLPKG" | awk '{print $1}')
FREE_KB=$(df -k / | awk 'NR==2 {print $4}')
NEED_KB=$((MODEL_KB * 2))

echo "Model: $MLPKG (${MODEL_KB} KB), Free space: ${FREE_KB} KB, Need >= ${NEED_KB} KB (watchdog floor: ${MIN_FREE_KB} KB)"
if [[ "$FREE_KB" -lt "$NEED_KB" ]] || [[ "$FREE_KB" -lt "$MIN_FREE_KB" ]]; then
  echo "ERROR: Insufficient free space (${FREE_KB} KB)" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
xcrun coremlcompiler compile "$MLPKG" "$OUT_DIR" &
CPID=$!

# Free space watchdog loop
while kill -0 "$CPID" 2>/dev/null; do
  CUR_FREE=$(df -k / | awk 'NR==2 {print $4}')
  if [[ "$CUR_FREE" -lt "$MIN_FREE_KB" ]]; then
    echo "WATCHDOG TRIGGERED: free space ${CUR_FREE} KB < ${MIN_FREE_KB} KB; killing compile PID $CPID" >&2
    kill -9 "$CPID" 2>/dev/null || true
    exit 3
  fi
  sleep 1
done

set +e
wait "$CPID"
RC=$?
set -e
if [[ "$RC" -ne 0 ]]; then
  echo "ERROR: coremlcompiler exited with $RC" >&2
  exit "$RC"
fi

if [[ "$KEEP_MLPACKAGE" -eq 0 ]]; then
  rm -rf "$MLPKG"
  echo "Compiled and removed $MLPKG; free space now: $(df -h / | awk 'NR==2 {print $4}')"
else
  echo "Compiled $MLPKG (kept source package); free space now: $(df -h / | awk 'NR==2 {print $4}')"
fi
