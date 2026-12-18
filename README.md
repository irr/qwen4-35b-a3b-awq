# Qwen4-35B-A3B-AWQ + DFlash2 on Quadro RTX 8000 (SM75)

Serve `philbert440/Qwen4-35B-A3B-AWQ` on a single 48 GiB Quadro RTX 8000
(Turing, `sm_75`) with `RadixArk/Qwen4-35B-A3B-Dflash2` speculative decoding.

## Inference server

The runtime is **`weicj/vLLM-2080Ti-Definitive` v0.3.5-post8**
(`ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post8`, vLLM v0.34.0), the SM75
vLLM fork with Qwen4-35B-A3B, DFlash2/7, SM75 Marlin WNA16, FlashQLA, QSA,
FP8 KV, vision, and host-RAM PLE support.

Why not the alternatives:

- `philbert440/qwen4-v100` (1Cat-vLLM `qwen4sm70`) is SM70-only and asserts
  `major == 7 && minor == 0`; it refuses `sm_75`.
- Upstream vLLM / SGLang / TensorRT-LLM do not have this SM75 Qwen4
  QSA/AWQ/DFlash2 path.
- Basalt, qwen4_fast, qwengine, and Hyperflare require Ampere/Ada/Blackwell.

The 1Cat-vLLM model card's SM70 wheel is therefore not used.

## What `run.sh` does

1. Fetches the pinned SM75 fork (`weicj/vLLM-2080Ti-Definitive` commit
   `e2682f08c7a444830aed0653074f6fcffd584860`) into `.runtime/`.
2. Builds a tiny derived image `qwen4-awq-rtx8000:0.3.5-post8` on top of the
   published SM75 image. `patches/enable_qwen4_awq_tp1_dflash2.py` widens the
   fork's Qwen4 DFlash2 validation gate in
   `vllm/model_executor/models/config.py` to allow:
   - `model_config.quantization == "auto_awq"` (vLLM's resolved name for this
     `quant_method: awq` checkpoint), and
   - `tensor_parallel_size == 1` (single RTX 8000).

   No CUDA kernels are rebuilt.
3. Downloads `philbert440/Qwen4-35B-A3B-AWQ` and
   `RadixArk/Qwen4-35B-A3B-Dflash2` (pinned revisions) into `./models/` if
   they are not already complete.
4. Writes a local fork route profile and starts the fork's non-interactive
   launcher with:

   - `--quantization awq_marlin` + `--moe-backend marlin` (AutoAWQ GEMM →
     Marlin WNA16; Humming does not support the AutoAWQ layout)
   - `--dtype half`, `--trust-remote-code`, `--tensor-parallel-size 1`
   - `--kv-cache-dtype fp8`
   - DFlash2 (`method=dflash`, `num_speculative_tokens=7`, FP16 draft KV,
     `TRITON_ATTN` draft backend, greedy draft sampling)
   - PLE table in pinned host RAM (`--engram-config
     '{"cpu_offload":true,"disk_offload":false}'`), freeing ~19 GiB of VRAM
   - text + image input enabled
   - prefix caching disabled by default (avoids the known Qwen4 SM75 FP8-KV +
     `mamba-cache-mode align` checkpoint corruption/runaway, fork issue #296)
   - Qwen4 reasoning and tool-call parsers with automatic tool choice
   - `MODE=fast` → `FULL_DECODE_ONLY` CUDA graphs

## Container runtime setup (Docker + NVIDIA)

The server runs inside the SM75 vLLM Docker image. Docker must be able to pass
the RTX 8000 into containers, which requires the **NVIDIA Container Toolkit**.
Without it, `docker info` only lists `runc` and the launcher fails with:

```
Error response from daemon: could not select device driver "" with capabilities: [[gpu]]
```

`run.sh` checks for the `nvidia` Docker runtime before starting and prints the
install commands if it is missing.

### 1. Driver and Docker

- NVIDIA driver with CUDA 12.8+ support (CUDA 13.0 container; tested here with
  driver `595.104.02` on Pop!_OS 24.04).
- Docker Engine with the NVIDIA Container Toolkit.

Install the toolkit on Ubuntu / Pop!_OS (requires `sudo`):

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

`nvidia-ctk runtime configure --runtime=docker` adds the `nvidia` runtime to
`/etc/docker/daemon.json` (creating it if needed), for example:

```json
{
  "runtimes": {
    "nvidia": {
      "args": [],
      "path": "nvidia-container-runtime"
    }
  }
}
```

If `--gpus` still fails after the restart, configure it as the default runtime
and restart Docker again:

```bash
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo systemctl restart docker
```

### 2. Verify GPU access from Docker

```bash
nvidia-smi

# Runtimes JSON should now contain an "nvidia" entry
docker info --format '{{json .Runtimes}}'

# Build the patched image first if needed
./run.sh --build

# Smoke-test GPU passthrough with the RTX 8000 (GPU 0)
docker run --rm --gpus device=0 --entrypoint nvidia-smi qwen4-awq-rtx8000:0.3.5-post8
```

Then start the service:

```bash
./run.sh
```

### 3. What the launcher passes to Docker

`run.sh` does not call `docker run` directly; it delegates to the pinned fork's
`launcher.sh`, which creates the container with:

- Image: `qwen4-awq-rtx8000:0.3.5-post8` (local derived image built from
  `ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post8`; override with
  `PATCHED_IMAGE=...`)
- `--name qwen4-35b-a3b-awq-rtx8000` (override with `CONTAINER_NAME=...`)
- `--network host`
- `--gpus "\"device=<GPU-UUID>\""` for the card selected by `GPU_DEVICES=0`
  (the RTX 8000), with `CUDA_VISIBLE_DEVICES` set to that UUID
- `--ipc=host --init`
- `--user "$(id -u):$(id -g)"` and `--workdir` at the fork checkout
- Read-only bind mounts for the target checkpoint and DFlash2 draft
- Writable bind mounts for the Hugging Face cache and the fork's compile cache
  (`.runtime/vllm-2080ti-definitive/.cache/vllm-docker-cu130-0.34.0`)
- `HF_HOME` / `HF_HUB_CACHE` and exported `VLLM_*` / proxy environment variables
- GPU memory sizing from the route profile (`GPU_UTIL=0.94`)

The first build/pull needs roughly 26 GB for the runtime image and ~46 GB for
the checkpoints; `PLE_PLACEMENT=ram` additionally pins ~19 GiB of host RAM for
the FP8 PLE table (keep ~28 GiB free).

## Defaults

| Setting | Default |
| --- | ---: |
| `MAX_MODEL_LEN` | 262144 (256K) |
| `MAX_NUM_SEQS` | 4 |
| `MAX_BATCHED_TOKENS` | 4096 |
| `GPU_UTIL` | 0.94 |
| `KV_CACHE_DTYPE` | `fp8` |
| `DFLASH_TOKENS` | 7 (allowed 1..7) |
| `PLE_PLACEMENT` | `ram` |
| `DISABLE_PREFIX_CACHING` | 1 |
| `SERVICE_SCOPE` | `lan` (`0.0.0.0`; set `local` for `127.0.0.1`) |
| `PORT` | 8000 |
| `SERVED_NAME` | `qwen4-35b-a3b-awq` |
| `CONTAINER_NAME` | `qwen4-35b-a3b-awq-rtx8000` |

All are environment-overridable:

```bash
./run.sh                                  # download if needed, build image, start
./run.sh --print-config                   # print resolved launcher/vLLM command
./run.sh --download                       # download checkpoints only
./run.sh --build                          # build patched runtime image only
./run.sh --logs                           # tail newest launcher log
./run.sh --stop                           # stop managed service

# 4 x 256K streams (lower context per request)
MAX_MODEL_LEN=262144 MAX_NUM_SEQS=4 ./run.sh

# resume an interrupted checkpoint download explicitly
./run.sh --download
```

API after startup:

```bash
curl http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-awq","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

## Notes and tuning

- See [Container runtime setup](#container-runtime-setup-docker--nvidia) for
  installing/verifying the NVIDIA Container Toolkit (`docker info` must list an
  `nvidia` runtime). `run.sh` checks this before launching.
- The RTX 8000 must be the selected card (`GPU_DEVICES=0` by default). The
  script rejects non-`sm_75` devices.
- ~20 GiB of host RAM is required for `PLE_PLACEMENT=ram` plus headroom; use
  `PLE_PLACEMENT=ssd` on low-RAM hosts.
- `VLLM_QWEN4_SM75_TUNING=1` (and optionally
  `VLLM_SM75_QSA_INDEXER_CUBLAS=1`, `VLLM_SM75_QSA_ATTN_CUDA=1`) can be tried
  for extra SM75 tuning; the fork only enables these automatically for TP2/TP4.
  They are intentionally left off for the TP1 bring-up route.
- If FULL decode CUDA-graph capture fails, retry with `MODE=normal`.
- `DFLASH_TOKENS=3` can be faster on real chat workloads at the cost of fewer
  drafted tokens per step.
- `VERIFY_CHECKSUMS=1 ./run.sh` verifies the target `SHA256SUMS` (reads ~47 GB).
- Prefix caching can be re-enabled with `DISABLE_PREFIX_CACHING=0`, but test
  repeated long requests first on this SM75 Qwen4 FP8-KV route.
