#!/usr/bin/env bash
# Serve philbert440/Qwen4-35B-A3B-AWQ on a Quadro RTX 8000 (SM75, 48 GiB)
# using the SM75 vLLM fork (weicj/vLLM-2080Ti-Definitive v0.3.5-post8) and
# RadixArk/Qwen4-35B-A3B-Dflash2 speculative decoding.

export CUDA_VISIBLE_DEVICES=1

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

# ---------------------------------------------------------------------------
# Pinned sources
# ---------------------------------------------------------------------------
FORK_REPO="${FORK_REPO:-weicj/vLLM-2080Ti-Definitive}"
FORK_COMMIT="${FORK_COMMIT:-e2682f08c7a444830aed0653074f6fcffd584860}"
BASE_IMAGE="${BASE_IMAGE:-ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post8}"
PATCHED_IMAGE="${PATCHED_IMAGE:-qwen4-awq-rtx8000:0.3.5-post8}"

TARGET_REPO="${TARGET_REPO:-philbert440/Qwen4-35B-A3B-AWQ}"
TARGET_REVISION="${TARGET_REVISION:-aa4a6ecfa184eb6f7ca1c5428e6f38a5d378eeb2}"
DRAFT_REPO="${DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DRAFT_REVISION="${DRAFT_REVISION:-cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7}"

# ---------------------------------------------------------------------------
# Runtime / model paths (override via environment)
# ---------------------------------------------------------------------------
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT/.runtime}"
FORK_DIR="$RUNTIME_DIR/vllm-2080ti-definitive"
MODEL_ROOT="${MODEL_ROOT:-$ROOT/models}"
MODEL_DIR="${MODEL_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-AWQ}"
DRAFT_DIR="${DRAFT_DIR:-$MODEL_ROOT/Qwen4-35B-A3B-Dflash2}"
HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"

# ---------------------------------------------------------------------------
# Serving configuration (override via environment)
# ---------------------------------------------------------------------------
GPU_DEVICES="${GPU_DEVICES:-0}"       # RTX 8000 is GPU 0 on this host
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
PORT="${PORT:-8000}"
SERVICE_SCOPE="${SERVICE_SCOPE:-lan}" # lan -> 0.0.0.0, local -> 127.0.0.1
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b-awq}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-a3b-awq-rtx8000}"
MODE="${MODE:-fast}"                  # fast -> FULL_DECODE_ONLY CUDA graphs; normal fallback

# Route parameters (defaults match the 1M / 4-stream RTX 8000 profile)
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"
GPU_UTIL="${GPU_UTIL:-0.94}"
DFLASH_TOKENS="${DFLASH_TOKENS:-7}"
MESSAGE_TYPE="${MESSAGE_TYPE:-text+image}"

# Launcher-side policies
PLE_PLACEMENT="${PLE_PLACEMENT:-ram}"              # ~19 GiB FP8 PLE table in pinned host RAM
DISABLE_PREFIX_CACHING="${DISABLE_PREFIX_CACHING:-1}" # avoids Qwen4 FP8-KV/align checkpoint bug (#296)
ENABLE_AUTO_TOOL_CHOICE="${ENABLE_AUTO_TOOL_CHOICE:-1}"
MOE_BACKEND="${MOE_BACKEND:-marlin}"               # AutoAWQ -> Marlin WNA16 (not Humming)

FORCE_REBUILD="${FORCE_REBUILD:-0}"
FORCE_DOWNLOAD="${FORCE_DOWNLOAD:-0}"
VERIFY_CHECKSUMS="${VERIFY_CHECKSUMS:-0}"

PROFILE_REL="local/rtx8000-qwen4-awq.env"
PROFILE_TEMPLATE="$ROOT/profiles/rtx8000.env"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { printf '[run.sh] %s\n' "$*" >&2; }
die() { printf '[run.sh] ERROR: %s\n' "$*" >&2; exit 1; }

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

abspath() {
  realpath -m -- "$1"
}

show_help() {
  cat <<'EOF'
Usage: ./run.sh [COMMAND]

Commands (default: serve):
  serve          Download/verify assets if needed, build the patched image, and start vLLM
  --download     Download the AWQ target and DFlash2 draft into ./models (no start)
  --build        Build the patched SM75 runtime image only
  --print-config Print the resolved launcher/vLLM command without starting
  --stop         Stop the managed vLLM container started by the launcher
  --logs         Follow the most recent launcher log
  --help         Show this help

Common environment overrides:
  MODEL_DIR, DRAFT_DIR, MODEL_ROOT
  PORT (8000), SERVICE_SCOPE (lan|local), SERVED_NAME
  CONTAINER_NAME (qwen4-35b-a3b-awq-rtx8000)
  GPU_DEVICES (0), TP_SIZE (1), PP_SIZE (1)
  MAX_MODEL_LEN (1048576), MAX_NUM_SEQS (4), MAX_BATCHED_TOKENS (4096)
  GPU_UTIL (0.94), KV_CACHE_DTYPE (fp8), DFLASH_TOKENS (1..7, default 7)
  PLE_PLACEMENT (ram|ssd|auto, default ram)
  DISABLE_PREFIX_CACHING (1), ENABLE_AUTO_TOOL_CHOICE (1)
  MODE (fast|normal|safe), MOE_BACKEND (marlin|humming)
  FORCE_REBUILD (0|1), FORCE_DOWNLOAD (0|1), VERIFY_CHECKSUMS (0|1)
  PATCHED_IMAGE, BASE_IMAGE, FORK_COMMIT, TARGET_REVISION, DRAFT_REVISION
  Any exported VLLM_* variable (for example VLLM_QWEN4_SM75_TUNING=1) is
  forwarded to the container by the launcher.

Examples:
  ./run.sh
  ./run.sh --print-config
  MAX_MODEL_LEN=262144 MAX_NUM_SEQS=4 ./run.sh
  VLLM_QWEN4_SM75_TUNING=1 ./run.sh
EOF
}

check_prerequisites() {
  need_cmd docker
  need_cmd curl
  need_cmd tar
  need_cmd nvidia-smi
  docker info >/dev/null 2>&1 || die "Docker daemon is not available."

  local idx cap
  IFS=',' read -r -a _gpus <<<"$GPU_DEVICES"
  for idx in "${_gpus[@]}"; do
    cap="$(nvidia-smi -i "$idx" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d '[:space:]')" ||
      die "GPU index $idx not found (GPU_DEVICES=$GPU_DEVICES)."
    [[ "$cap" == "7.5" ]] ||
      die "GPU $idx has compute capability ${cap:-unknown}; this runtime requires SM75 (e.g. Quadro RTX 8000)."
  done
}

check_nvidia_docker_runtime() {
  local runtimes
  runtimes="$(docker info --format '{{json .Runtimes}}' 2>/dev/null || true)"
  if [[ "$runtimes" == *'"nvidia"'* ]]; then
    return 0
  fi
  cat >&2 <<'EOF'
[run.sh] ERROR: Docker cannot use the NVIDIA GPUs because the NVIDIA container
[run.sh] runtime is not installed/configured (docker Runtimes has no "nvidia").
[run.sh]
[run.sh] Install the NVIDIA Container Toolkit, configure Docker, and restart it:
[run.sh]
[run.sh]   curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
[run.sh]     sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
[run.sh]   curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
[run.sh]     sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
[run.sh]     sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
[run.sh]   sudo apt-get update
[run.sh]   sudo apt-get install -y nvidia-container-toolkit
[run.sh]   sudo nvidia-ctk runtime configure --runtime=docker
[run.sh]   sudo systemctl restart docker
[run.sh]
[run.sh] Verify with:
[run.sh]   docker run --rm --gpus device=0 --entrypoint nvidia-smi qwen4-awq-rtx8000:0.3.5-post8
[run.sh] Then rerun ./run.sh.
EOF
  exit 1
}

validate_overrides() {
  [[ "$DFLASH_TOKENS" =~ ^[1-7]$ ]] ||
    die "DFLASH_TOKENS must be an integer from 1 to 7 (block size 8 draft)."
  [[ "$MAX_MODEL_LEN" =~ ^[1-9][0-9]*$ ]] &&
    (( MAX_MODEL_LEN <= 1048576 )) ||
    die "MAX_MODEL_LEN must be between 1 and 1048576."
  [[ "$MAX_NUM_SEQS" =~ ^[1-9][0-9]*$ ]] || die "MAX_NUM_SEQS must be a positive integer."
  [[ "$MAX_BATCHED_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_BATCHED_TOKENS must be a positive integer."
  [[ "$GPU_UTIL" =~ ^0\.[0-9]+$ || "$GPU_UTIL" =~ ^0$ ]] || die "GPU_UTIL must be a decimal in (0,1), e.g. 0.94."
  [[ "$TP_SIZE" =~ ^[1-9][0-9]*$ && "$PP_SIZE" =~ ^[1-9][0-9]*$ ]] ||
    die "TP_SIZE and PP_SIZE must be positive integers."
  case "$KV_CACHE_DTYPE" in
    fp8|float16) ;;
    *) die "KV_CACHE_DTYPE must be fp8 or float16 for this Qwen4 AWQ profile." ;;
  esac
  case "$PLE_PLACEMENT" in
    ram|ssd|auto) ;;
    *) die "PLE_PLACEMENT must be ram, ssd, or auto." ;;
  esac
  case "$MOE_BACKEND" in
    marlin|humming) ;;
    *) die "MOE_BACKEND must be marlin or humming." ;;
  esac
  case "$MODE" in
    fast|normal|safe|aggressive) ;;
    *) die "MODE must be fast, normal, safe, or aggressive." ;;
  esac
  case "$SERVICE_SCOPE" in
    lan|local) ;;
    *) die "SERVICE_SCOPE must be lan or local." ;;
  esac
  case "$MESSAGE_TYPE" in
    text-only|text+image) ;;
    *) die "MESSAGE_TYPE must be text-only or text+image." ;;
  esac
  [[ "$CONTAINER_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
    die "CONTAINER_NAME must be a valid Docker container name."
}

ensure_fork() {
  if [[ -f "$FORK_DIR/launcher.sh" ]] &&
     [[ "$(cat "$FORK_DIR/.fork-commit" 2>/dev/null || true)" == "$FORK_COMMIT" ]]; then
    return 0
  fi
  need_cmd curl
  need_cmd tar
  log "Fetching $FORK_REPO @ $FORK_COMMIT ..."
  mkdir -p "$RUNTIME_DIR"
  local tmp
  tmp="$(mktemp -d "$RUNTIME_DIR/fork.XXXXXX")"
  if ! curl -fsSL "https://codeload.github.com/$FORK_REPO/tar.gz/$FORK_COMMIT" |
       tar -xz --strip-components=1 -C "$tmp"; then
    rm -rf "$tmp"
    if [[ -f "$FORK_DIR/launcher.sh" ]]; then
      log "WARNING: could not refresh fork tarball; using existing $FORK_DIR"
      return 0
    fi
    die "Failed to fetch $FORK_REPO @ $FORK_COMMIT"
  fi
  bash -n "$tmp/launcher.sh" || { rm -rf "$tmp"; die "Downloaded launcher.sh failed syntax check"; }
  [[ "$(cat "$tmp/VERSION" 2>/dev/null)" == "0.3.5-post8" ]] ||
    log "WARNING: fork VERSION is '$(cat "$tmp/VERSION" 2>/dev/null || true)', expected 0.3.5-post8"
  rm -rf "$FORK_DIR"
  mv "$tmp" "$FORK_DIR"
  printf '%s\n' "$FORK_COMMIT" > "$FORK_DIR/.fork-commit"
}

ensure_base_image() {
  if docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  log "Pulling SM75 runtime base image $BASE_IMAGE ..."
  docker pull "$BASE_IMAGE"
}

ensure_runtime_image() {
  if [[ "$FORCE_REBUILD" != "1" ]] && docker image inspect "$PATCHED_IMAGE" >/dev/null 2>&1; then
    return 0
  fi
  ensure_base_image
  log "Building patched runtime image $PATCHED_IMAGE (AutoAWQ + TP1 DFlash2 gate) ..."
  docker build --pull=false \
    --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --tag "$PATCHED_IMAGE" \
    --file "$ROOT/docker/Dockerfile.rtx8000" \
    "$ROOT"
}

set_profile_key() {
  local file=$1 key=$2 value=$3
  local tmp
  tmp="$(mktemp "${file}.XXXXXX")"
  awk -v k="$key" -v v="$value" '
    BEGIN { done = 0 }
    index($0, k "=") == 1 { print k "=" v; done = 1; next }
    { print }
    END { if (!done) print k "=" v }
  ' "$file" > "$tmp"
  mv "$tmp" "$file"
}

write_profile() {
  [[ -f "$PROFILE_TEMPLATE" ]] || die "Missing profile template: $PROFILE_TEMPLATE"
  local dst="$FORK_DIR/profiles/$PROFILE_REL"
  mkdir -p "$(dirname -- "$dst")"
  cp "$PROFILE_TEMPLATE" "$dst"
  set_profile_key "$dst" KV_CACHE_DTYPE "$KV_CACHE_DTYPE"
  set_profile_key "$dst" MAX_MODEL_LEN "$MAX_MODEL_LEN"
  set_profile_key "$dst" GPU_UTIL "$GPU_UTIL"
  set_profile_key "$dst" MAX_BATCHED_TOKENS "$MAX_BATCHED_TOKENS"
  set_profile_key "$dst" MAX_NUM_SEQS "$MAX_NUM_SEQS"
  set_profile_key "$dst" MESSAGE_TYPE "$MESSAGE_TYPE"
  set_profile_key "$dst" SPECULATIVE_TOKENS "$DFLASH_TOKENS"
}

check_host_resources() {
  if [[ -r /proc/meminfo && "$PLE_PLACEMENT" == "ram" ]]; then
    local avail_kb avail_gib
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    avail_gib=$(( avail_kb / 1024 / 1024 ))
    if (( avail_gib < 28 )); then
      log "WARNING: only ${avail_gib} GiB host RAM available; PLE_PLACEMENT=ram needs about 20 GiB pinned for the FP8 PLE table. Consider PLE_PLACEMENT=ssd."
    fi
  fi
}

check_disk_for_download() {
  local path=$1 needed_kb=$2 avail_kb
  mkdir -p "$path"
  avail_kb="$(df -Pk "$path" | awk 'NR==2 {print $4}')"
  (( avail_kb >= needed_kb )) ||
    die "Not enough free disk space under $path (need about $(( needed_kb / 1024 / 1024 )) GiB, have $(( avail_kb / 1024 / 1024 )) GiB)."
}

checkpoint_ready() {
  local dir=$1 kind=$2
  [[ -f "$dir/config.json" ]] || return 1
  case "$kind" in
    target)
      [[ -s "$dir/model.safetensors.index.json" ]] || return 1
      local shards shard count=0
      shards="$(grep -oE 'model-[0-9]{5}-of-[0-9]{5}\.safetensors' \
        "$dir/model.safetensors.index.json" | sort -u || true)"
      [[ -n "$shards" ]] || return 1
      while IFS= read -r shard; do
        [[ -s "$dir/$shard" ]] || return 1
        count=$((count + 1))
      done <<<"$shards"
      (( count > 0 ))
      ;;
    draft)
      [[ -s "$dir/model.safetensors" ]]
      ;;
    *)
      return 1
      ;;
  esac
}

download_repo() {
  local repo=$1 revision=$2 dest=$3 kind=$4
  local marker="$dest/.run-sh-download-complete"
  local expected
  expected="$(printf '%s@%s' "$repo" "$revision")"

  if [[ "$FORCE_DOWNLOAD" != "1" ]] && checkpoint_ready "$dest" "$kind"; then
    if [[ "$(cat "$marker" 2>/dev/null || true)" != "$expected" ]]; then
      printf '%s\n' "$expected" > "$marker"
    fi
    log "Already complete: $dest"
    return 0
  fi

  mkdir -p "$dest"
  log "Downloading $repo @ $revision -> $dest ..."
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --revision "$revision" --local-dir "$dest"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --revision "$revision" --local-dir "$dest"
  else
    ensure_runtime_image
    mkdir -p "$HF_HOME"
    docker run --rm \
      --user "$(id -u):$(id -g)" \
      --env HOME=/tmp \
      --env "HF_HOME=$HF_HOME" \
      --mount "type=bind,source=$dest,target=$dest" \
      --mount "type=bind,source=$HF_HOME,target=$HF_HOME" \
      --entrypoint python3 \
      "$PATCHED_IMAGE" - "$repo" "$revision" "$dest" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, revision, local_dir = sys.argv[1:4]
snapshot_download(repo_id=repo_id, revision=revision, local_dir=local_dir)
PY
  fi
  checkpoint_ready "$dest" "$kind" ||
    die "Download finished but $dest is incomplete (missing config/index/weight file)."
  printf '%s\n' "$expected" > "$marker"
}

ensure_models() {
  MODEL_DIR="$(abspath "$MODEL_DIR")"
  DRAFT_DIR="$(abspath "$DRAFT_DIR")"

  if [[ "$FORCE_DOWNLOAD" != "1" ]] &&
     checkpoint_ready "$MODEL_DIR" target &&
     checkpoint_ready "$DRAFT_DIR" draft; then
    return 0
  fi

  if [[ "$FORCE_DOWNLOAD" == "1" ]] || ! checkpoint_ready "$MODEL_DIR" target; then
    check_disk_for_download "$(dirname -- "$MODEL_DIR")" $(( 48 * 1024 * 1024 ))
  fi
  if [[ "$FORCE_DOWNLOAD" == "1" ]] || ! checkpoint_ready "$DRAFT_DIR" draft; then
    check_disk_for_download "$(dirname -- "$DRAFT_DIR")" $(( 2 * 1024 * 1024 ))
  fi

  download_repo "$TARGET_REPO" "$TARGET_REVISION" "$MODEL_DIR" target
  download_repo "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT_DIR" draft

  if [[ "$VERIFY_CHECKSUMS" == "1" && -f "$MODEL_DIR/SHA256SUMS" ]]; then
    log "Verifying target SHA256SUMS (reads the full ~47 GB checkpoint) ..."
    (cd "$MODEL_DIR" && sha256sum -c --ignore-missing SHA256SUMS)
  fi
  checkpoint_ready "$MODEL_DIR" target ||
    die "Target checkpoint is incomplete: $MODEL_DIR"
  checkpoint_ready "$DRAFT_DIR" draft ||
    die "Draft checkpoint is incomplete: $DRAFT_DIR"
}

launcher_args() {
  LAUNCHER_ARGS=(
    --model-dir "$MODEL_DIR"
    --speculative-model "$DRAFT_DIR"
    --profile "$PROFILE_REL"
    --mode "$MODE"
    --gpu-devices "$GPU_DEVICES"
    --tp-size "$TP_SIZE"
    --pp-size "$PP_SIZE"
    --port "$PORT"
    --service-scope "$SERVICE_SCOPE"
    --served-name "$SERVED_NAME"
    --ple-placement "$PLE_PLACEMENT"
    --disable-prefix-caching "$DISABLE_PREFIX_CACHING"
    --enable-auto-tool-choice "$ENABLE_AUTO_TOOL_CHOICE"
  )
}

write_docker_wrapper() {
  # The pinned fork launcher has no --container-name flag, so wrap its docker
  # command and inject --name when it creates the server container.
  local real_docker bin_dir tmp
  real_docker="$(command -v docker)" || die "Required command not found: docker"
  bin_dir="$RUNTIME_DIR/docker-bin"
  mkdir -p "$bin_dir"
  tmp="$(mktemp "$bin_dir/.docker.XXXXXX")"
  {
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'container_name=${RUN_SH_CONTAINER_NAME:-}\n'
    printf 'if [[ ${1:-} == create && -n $container_name ]]; then\n'
    printf '  shift\n'
    printf '  if %q container inspect "$container_name" >/dev/null 2>&1; then\n' "$real_docker"
    printf '    printf "[run.sh] Removing existing container %%s\\n" "$container_name" >&2\n'
    printf '    %q rm --force "$container_name" >/dev/null 2>&1 || true\n' "$real_docker"
    printf '  fi\n'
    printf '  exec %q create --name "$container_name" "$@"\n' "$real_docker"
    printf 'fi\n'
    printf 'exec %q "$@"\n' "$real_docker"
  } >"$tmp"
  chmod +x "$tmp"
  mv "$tmp" "$bin_dir/docker"
}

run_launcher() {
  local extra_args=("$@")
  write_profile
  write_docker_wrapper
  export VLLM_DOCKER_IMAGE="$PATCHED_IMAGE"
  export NON_INTERACTIVE=1
  if [[ "$MOE_BACKEND" == "marlin" ]]; then
    # Forces the launcher to pass --moe-backend marlin (AutoAWQ layout is
    # only supported by the Marlin WNA16 MoE path on SM75).
    export VLLM_SM75_PREFER_HUMMING=0
  fi
  launcher_args
  (
    cd "$FORK_DIR"
    export RUN_SH_CONTAINER_NAME="$CONTAINER_NAME"
    export VLLM_DOCKER_COMMAND=docker
    PATH="$RUNTIME_DIR/docker-bin:$PATH" \
      ./launcher.sh "${LAUNCHER_ARGS[@]}" "${extra_args[@]}"
  )
}

stop_service() {
  local stopped=0 pid_file cid pid
  if [[ -d "$FORK_DIR/run-logs" ]]; then
    for cid_file in "$FORK_DIR"/run-logs/vllm-*.pid.container; do
      [[ -f "$cid_file" ]] || continue
      cid="$(cat "$cid_file" 2>/dev/null || true)"
      if [[ -n "$cid" ]]; then
        docker rm -f "$cid" >/dev/null 2>&1 || true
      fi
      stopped=1
    done
    for pid_file in "$FORK_DIR"/run-logs/vllm-*.pid; do
      [[ -f "$pid_file" ]] || continue
      pid="$(cat "$pid_file" 2>/dev/null || true)"
      if [[ -n "$pid" ]]; then
        kill "$pid" >/dev/null 2>&1 || true
        sleep 1
        kill -9 "$pid" >/dev/null 2>&1 || true
      fi
      rm -f "$pid_file" "${pid_file}.container" "${pid_file}.token"
      stopped=1
    done
  fi
  if (( stopped )); then
    log "Stopped managed vLLM service."
  else
    log "No managed vLLM service found under $FORK_DIR/run-logs."
  fi
}

show_logs() {
  local latest
  latest="$(find "$FORK_DIR/run-logs" -maxdepth 1 -type f -name '*.log' -printf '%T@ %p\n' 2>/dev/null |
    sort -nr | awk 'NR==1 {sub(/^[^ ]+ /, ""); print}')"
  [[ -n "$latest" ]] || die "No launcher logs found under $FORK_DIR/run-logs."
  log "Tailing $latest (Ctrl-C to stop)"
  exec tail -n 100 -f "$latest"
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
COMMAND="serve"
case "${1:-}" in
  ""|serve) COMMAND="serve" ;;
  --download|download) COMMAND="download" ;;
  --build|build) COMMAND="build" ;;
  --print-config|print-config) COMMAND="print-config" ;;
  --stop|stop) COMMAND="stop" ;;
  --logs|logs) COMMAND="logs" ;;
  --help|-h) show_help; exit 0 ;;
  *) die "Unknown command: $1 (see ./run.sh --help)" ;;
esac

validate_overrides

if [[ "$COMMAND" == "stop" ]]; then
  ensure_fork
  stop_service
  exit 0
fi

if [[ "$COMMAND" == "logs" ]]; then
  ensure_fork
  show_logs
fi

if [[ "$COMMAND" == "build" ]]; then
  check_prerequisites
  ensure_runtime_image
  log "Runtime image ready: $PATCHED_IMAGE"
  exit 0
fi

if [[ "$COMMAND" == "print-config" ]]; then
  ensure_fork
  MODEL_DIR="$(abspath "$MODEL_DIR")"
  DRAFT_DIR="$(abspath "$DRAFT_DIR")"
  [[ -f "$MODEL_DIR/config.json" ]] ||
    die "Missing $MODEL_DIR/config.json. Run ./run.sh --download first (or point MODEL_DIR at the checkpoint)."
  check_prerequisites
  run_launcher --print-config
  exit 0
fi

if [[ "$COMMAND" == "download" ]]; then
  check_prerequisites
  ensure_models
  ensure_fork
  write_profile
  log "Download complete."
  exit 0
fi

# COMMAND == serve
check_prerequisites
check_nvidia_docker_runtime
check_host_resources
ensure_models
ensure_fork
ensure_runtime_image
run_launcher
