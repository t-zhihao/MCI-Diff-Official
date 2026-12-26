#!/usr/bin/env bash
# Sync local MCI-Diff workspace to a remote GPU server over SSH and execute a
# command with automatic virtual-environment selection and least-loaded GPU
# scheduling.
#
# Configuration via optional gitignored `.env.local` in the repo root, env vars,
# or CLI flags:
#   MCI_DIFF_HOST           SSH host alias or user@host (required unless --host set)
#   MCI_DIFF_REMOTE_DIR     Remote workspace directory  (required unless --remote-dir set)
#   MCI_DIFF_REMOTE_PYTHON  Optional explicit remote Python binary path
#   MCI_DIFF_LLM_PATH       Optional offline LLM checkpoint path forwarded to remote shell
#
# Usage:
#   ./scripts/run_on_server.sh [options] -- <remote command...>
#   ./scripts/run_on_server.sh --host gpu-box --remote-dir ~/mci-diff -- pytest -v
#   ./scripts/run_on_server.sh -- python scripts/run_pipeline.py --config configs/synthetic_smoke.yaml --generate-synthetic
#   ./scripts/run_on_server.sh --sync-only
#   ./scripts/run_on_server.sh --pull-outputs outputs/synthetic_smoke
#
# Options:
#   --host <alias>          SSH host alias or user@host (default: $MCI_DIFF_HOST)
#   --remote-dir <path>     Remote workspace path (default: $MCI_DIFF_REMOTE_DIR)
#   --gpu <id|auto|cpu>     GPU index to expose via CUDA_VISIBLE_DEVICES (default: auto)
#   --python <path|auto>    Remote python interpreter path (default: $MCI_DIFF_REMOTE_PYTHON or auto)
#   --no-sync               Skip rsync push before running command
#   --sync-only             Only rsync local code to remote workspace and exit
#   --pull-outputs <rel>    After remote command (or standalone), pull relative output dir back locally
#   -h, --help              Show this help

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${LOCAL_DIR}/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${LOCAL_DIR}/.env.local"
  set +a
fi

REMOTE_HOST="${MCI_DIFF_HOST:-}"
REMOTE_DIR="${MCI_DIFF_REMOTE_DIR:-}"
GPU_SPEC="auto"
PYTHON_SPEC="${MCI_DIFF_REMOTE_PYTHON:-auto}"
LLM_PATH_ENV="${MCI_DIFF_LLM_PATH:-}"
DO_SYNC=1
SYNC_ONLY=0
PULL_REL=""

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10)

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

REMOTE_CMD=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      REMOTE_HOST="$2"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="$2"
      shift 2
      ;;
    --gpu)
      GPU_SPEC="$2"
      shift 2
      ;;
    --python)
      PYTHON_SPEC="$2"
      shift 2
      ;;
    --no-sync)
      DO_SYNC=0
      shift
      ;;
    --sync-only)
      SYNC_ONLY=1
      shift
      ;;
    --pull-outputs)
      PULL_REL="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      REMOTE_CMD=("$@")
      break
      ;;
    *)
      REMOTE_CMD=("$@")
      break
      ;;
  esac
done

if [[ -z "${REMOTE_HOST}" ]]; then
  echo "[ERROR] Remote host is not set. Pass --host <alias> or set MCI_DIFF_HOST (e.g. in .env.local)." >&2
  exit 2
fi

if [[ -z "${REMOTE_DIR}" || "${REMOTE_DIR}" == "/" ]]; then
  echo "[ERROR] Refusing empty or root remote directory: '${REMOTE_DIR}'. Pass --remote-dir or set MCI_DIFF_REMOTE_DIR." >&2
  exit 2
fi

if [[ ! -d "${LOCAL_DIR}" ]]; then
  echo "[ERROR] Local workspace not found: ${LOCAL_DIR}" >&2
  exit 2
fi

if [[ "${DO_SYNC}" -eq 1 ]]; then
  echo "[run_on_server] Ensuring remote directory exists on ${REMOTE_HOST}:${REMOTE_DIR} ..."
  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}'"

  echo "[run_on_server] Syncing ${LOCAL_DIR}/ -> ${REMOTE_HOST}:${REMOTE_DIR}/ ..."
  rsync -az --delete \
    --exclude '/.git/' \
    --exclude '/.venv/' \
    --exclude '/.tmp/' \
    --exclude '/data/' \
    --exclude '/outputs/' \
    --exclude '/.env' \
    --exclude '/.env.local' \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.pytest_cache/' \
    --exclude '.mypy_cache/' \
    --exclude '*.egg-info/' \
    --exclude '.DS_Store' \
    -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
    "${LOCAL_DIR}/" "${REMOTE_HOST}:${REMOTE_DIR}/"
fi

if [[ "${SYNC_ONLY}" -eq 1 ]]; then
  echo "[run_on_server] Sync complete."
  exit 0
fi

if [[ ${#REMOTE_CMD[@]} -gt 0 ]]; then
  QUOTED_CMD=""
  for arg in "${REMOTE_CMD[@]}"; do
    printf -v q '%q' "$arg"
    QUOTED_CMD+="${q} "
  done

  echo "[run_on_server] Launching on ${REMOTE_HOST} (gpu=${GPU_SPEC}, python=${PYTHON_SPEC}): ${REMOTE_CMD[*]}"
  ssh "${SSH_OPTS[@]}" "${REMOTE_HOST}" bash -s -- "${REMOTE_DIR}" "${GPU_SPEC}" "${PYTHON_SPEC}" "${LLM_PATH_ENV}" "${QUOTED_CMD}" <<'EOF'
set -euo pipefail

REMOTE_DIR="$1"
GPU_SPEC="$2"
PYTHON_SPEC="$3"
LLM_PATH_ENV="$4"
USER_CMD="$5"

cd "${REMOTE_DIR}"
mkdir -p "${REMOTE_DIR}/.tmp"
export TMPDIR="${REMOTE_DIR}/.tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"

if [[ -n "${LLM_PATH_ENV}" ]]; then
  export MCI_DIFF_LLM_PATH="${LLM_PATH_ENV}"
fi

# 1. Select Python interpreter
if [[ "${PYTHON_SPEC}" == "auto" ]]; then
  CANDIDATE_PYTHONS=(
    "${REMOTE_DIR}/.venv/bin/python"
    "$(command -v python3 || true)"
  )
  SELECTED_PY=""
  for cand in "${CANDIDATE_PYTHONS[@]}"; do
    if [[ -n "${cand}" && -x "${cand}" ]]; then
      if "${cand}" -c "import torch, numpy, scipy, sklearn, yaml, matplotlib" >/dev/null 2>&1; then
        SELECTED_PY="${cand}"
        break
      fi
      if [[ -z "${SELECTED_PY}" ]]; then
        SELECTED_PY="${cand}"
      fi
    fi
  done
  if [[ -z "${SELECTED_PY}" ]]; then
    echo "[ERROR] No usable python3 found on remote host." >&2
    exit 1
  fi
else
  SELECTED_PY="${PYTHON_SPEC}"
fi

VENV_BIN="$(dirname "${SELECTED_PY}")"
export PATH="${VENV_BIN}:${PATH}"
export PYTHONPATH="${REMOTE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLBACKEND="Agg"
export TOKENIZERS_PARALLELISM="false"

# 2. Select least-loaded GPU if requested
if [[ "${GPU_SPEC}" == "cpu" ]]; then
  export CUDA_VISIBLE_DEVICES=""
elif [[ "${GPU_SPEC}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    BEST_GPU="$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits \
      | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); printf "%s %d %d\n", $1, $2, $3}' \
      | sort -k2,2nr -k3,3n \
      | head -n 1 \
      | awk '{print $1}')"
    if [[ -n "${BEST_GPU}" ]]; then
      export CUDA_VISIBLE_DEVICES="${BEST_GPU}"
    fi
  fi
else
  export CUDA_VISIBLE_DEVICES="${GPU_SPEC}"
fi

echo "[remote] host=$(hostname) python=${SELECTED_PY} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
eval "${USER_CMD}"
EOF
fi

if [[ -n "${PULL_REL}" ]]; then
  LOCAL_DEST="${LOCAL_DIR}/${PULL_REL}"
  mkdir -p "$(dirname "${LOCAL_DEST}")"
  echo "[run_on_server] Pulling ${REMOTE_HOST}:${REMOTE_DIR}/${PULL_REL} -> ${LOCAL_DEST} ..."
  rsync -az \
    -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
    "${REMOTE_HOST}:${REMOTE_DIR}/${PULL_REL}" "$(dirname "${LOCAL_DEST}")/"
fi
