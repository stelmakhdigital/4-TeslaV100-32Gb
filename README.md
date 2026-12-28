# 1Cat V2 on Tesla V100 (SM70)

A single Docker stack for local inference: the **onecat** engine (pure Rust +
AOT CUDA sm_70, no Python/PyTorch at runtime). Built by `Dockerfile.1cat`,
driven by one `Makefile` with unified targets.

One current version for everything: `V=v2.1.0` (image tag = source tag in `1CatRT`).

## Prerequisites: NVIDIA Container Toolkit

```bash
# Add the NVIDIA repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Point Docker at the NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo systemctl restart docker

# Check: GPUs visible inside a container
docker run --rm --gpus all nvidia/cuda:12.8.0-runtime-ubuntu22.04 nvidia-smi
```

## Quick start

```bash
cp .env.example .env      # fill in VLLM_API_KEY and HF_TOKEN
make v2-build             # build 1cat-onecat:v2.1.0
make flash-next-run       # Qwen3.8-Flash-Next on 4xV100, port 8000
make flash-next-test      # smoke request
make status               # container states
```

The first start of a model packs the weights into the `.1cw` cache
(`$(PACKS_DIR)`, default `~/.cache/1cat-packs`) — minutes to hours depending
on the model; later starts take tens of seconds. The cache disk needs roughly
the size of the weights in free space.

## Models

All models share one image; each has four targets:
`make <name>-run` / `-test` / `-logs` / `-stop`.

| name | model | port | drafter | notes |
|---|---|---:|---|---|
| `flash-next` | Qwen3.8-Flash-Next NVFP4 (125B-A6B MoE) | 8000 | DFlash2 (K≤5) by default | thinking enabled (`enable_thinking`) |
| `muse` | Muse Glimmer 1.5 30B NVFP4 | 8000 | DFlash2 assistant (K=7) | vision comes from the QAT weights, no separate vision image needed |
| `v2` | any model via onecat | 8000 | MTP (K=5) | `make v2-run MODEL=/models/... ID_MODEL=...` |
| `gguf` | Qwen3.8-27B GGUF (llama.cpp) | 8001 | MTP draft | different image/stack; `make gguf-dl` fetches weights + mmproj + draft |

Downloading Muse weights: `make muse-dl` (mirror `empiriolabsai`;
`MUSE_OWNER=meta-models` is the official source, 403 in unsupported regions).

## Diagnostics

```bash
make doctor      # GPUs, SM clocks, ECC, NVLink, C ABI
make status      # all containers managed by this Makefile
make shell       # bash inside the image (debugging)
make stop-all    # tear everything down
```

## Overriding parameters

Priority order: command-line argument > `.env` > Makefile default.
The full knob list lives in `.env.example` (`V`, `GPU`, `TP_SIZE`, `SPEC_TOKENS`,
`KV_CODEC`, `MAX_MODEL_LEN`, ...). Examples:

```bash
make flash-next-run GPU=0,1 TP_SIZE=2          # one-off
make v2-build SOURCE=main REFRESH=$(date +%s)  # build from fresh 1CatRT main
```

Roll back to an older image by tag only, no edits:

```bash
make flash-next-run FLASH_IMAGE_TAG=v2.0.1
make muse-run       MUSE_IMAGE_TAG=v2.0.1-vision
```

## Layout

```
Makefile          unified targets (help: make help)
Dockerfile.1cat   V2 image: AOT sm_70 + Rust onecat, build-time hygiene gates
.env              secrets + your overrides (gitignored)
.env.example      template (committed)
```

## Known quirks

- `docker ps` shows `(unhealthy)` even though `/health` returns `200`: the
  image's `HEALTHCHECK` builds its URL from an unresolved port variable.
  Harmless; fixed by hardcoding 8000 in `Dockerfile.1cat`.
- The first minutes after a start (cold expert cache) are slower — it warms up
  under traffic (same applies to the first benchmark after a restart).

## Videos

My video in which I talk in detail about my AI server build:

- https://www.youtube.com/watch?v=npJOnXrIjVk
- https://www.youtube.com/watch?v=PCodiquNJuI
