# ============================================================
# 1Cat V2 (onecat, Rust, SM70/V100) — single unified Makefile
#
# One current version for everything: V (image tag), SOURCE
# (defaults to V; may be a branch/tag/commit).
#
#   make help                 list all targets
#   make build             build image $(IMAGE):$(V)
#   make <model>-run          start a model (detached)
#   make <model>-test         smoke request  /  <model>-logs / <model>-stop
#
# Models:  flash-next (Qwen3.8-Flash-Next) | muse (Muse Glimmer 1.5,
#          vision in weights) | gguf (llama.cpp, port 8001)
#          (generic onecat target v2-* is commented out below — uncomment to re-enable)
#
# Rollback to an older image — by tag only, no edits:
#   make flash-next-run FLASH_IMAGE_TAG=v2.0.1   (muse: v2.0.1-vision)
#
# Notes:
#  - DFlash2 is enabled by default for flash-next and muse (--dflash2-dir).
#  - Muse Glimmer (vision) is supported by the engine since the 2.0.1 snapshot
#    (commit 651a55f); v2.1.0 has it (muse_glimmer_has_vision). No separate
#    "vision image" needed — vision lives in the weights (QAT tower), not the build.
#  - v1 (Python vLLM 1cat-vllm:v1.6.1) removed: no such image on disk, all on onecat.
#  - First model start packs the weights into .1cw in $(PACKS_DIR) — slow.
# ============================================================

# --- Version and build ---
V            ?= v2.1.0                  # current image tag (also the source tag)
SOURCE       ?= $(V)                    # branch/tag/commit of 1CatRT
ONECAT_REPO  ?= https://github.com/1CatAI/1CatRT.git   # source repo; set to your fork for patched builds
REFRESH      ?= latest                  # make build REFRESH=$$(date +%s) — re-clone source
DOCKERFILE   ?= Dockerfile.1cat
CONTEXT      ?= .
IMAGE        ?= 1cat-onecat

# --- Hardware / common run parameters ---
MODELS_DIR    ?= $(HOME)/LLM/models
PACKS_DIR     ?= $(HOME)/.cache/1cat-packs
GPU           ?= 0,1,2,3
TP_SIZE       ?= 4
MAX_MODEL_LEN ?= 262144
GPU_MEM_UTIL  ?= 0.89
SPEC_TOKENS   ?= 5                      # draft width (DFlash2 defaults to 7)
KV_CODEC      ?= int8                   # fp16 | int8 | tq4_nc

# --- Models ---
FLASH_DIR     ?= RadixArk_Qwen3.8-Flash-Next-NVFP4
FLASH_ID      ?= Qwen3.8-Flash-Next-NVFP4
FLASH_DRAFT   ?= Qwen3.8-Flash-Next-DFlash2
FLASH_IMAGE_TAG ?= $(V)
FLASH_CONTAINER ?= 1cat-flash-next
FLASH_PORT    ?= 8000
FLASH_ARGS    ?=                        # extra flags for flash-next-run

MUSE_DIR      ?= Muse-Glimmer-1.5-30B-NVFP4
MUSE_ID       ?= muse-glimmer-1.5
MUSE_DRAFT    ?= Muse-Glimmer-1.5-30B-NVFP4-assistant
# meta-models/* returns 403 in some regions; empiriolabsai is a byte-identical mirror.
# MUSE_OWNER=meta-models switches back to the official source.
MUSE_OWNER    ?= empiriolabsai
MUSE_IMAGE_TAG ?= $(V)                  # rollback: MUSE_IMAGE_TAG=v2.0.1-vision
MUSE_CONTAINER ?= 1cat-muse
MUSE_PORT     ?= 8000
MUSE_ARGS     ?=

# --- generic target: run any model via onecat without editing the Makefile ---
# (disabled for now — uncomment this block and the MODEL_TMPL v2 call below to re-enable)
# MODEL         ?= /models/$(FLASH_DIR)
# ID_MODEL      ?= $(FLASH_ID)
# V2_IMAGE_TAG  ?= $(V)
# V2_CONTAINER  ?= 1cat-onecat
# V2_PORT       ?= 8000
# V2_ARGS       ?=

ifneq (,$(wildcard .env))
    include .env
    export
endif

# --- Common docker run / onecat serve fragments ---
RUN_FLAGS := --ipc=host --ulimit memlock=-1 \
	-v $(MODELS_DIR):/models:ro \
	-v $(PACKS_DIR):/var/cache/onecat/packs \
	-e CUDA_DEVICE_ORDER=PCI_BUS_ID \
	-e CUDA_VISIBLE_DEVICES=$(GPU)

SERVE_FLAGS := --tp $(TP_SIZE) \
	--api-key $(VLLM_API_KEY) \
	--kv-codec $(KV_CODEC) \
	--max-context $(MAX_MODEL_LEN) \
	--gpu-memory-util $(GPU_MEM_UTIL) \
	--host 0.0.0.0 --port 8000

.PHONY: help build build-nocache doctor shell status stop-all \
	flash-next-run flash-next-test flash-next-logs flash-next-stop \
	muse-dl muse-run muse-test muse-logs muse-stop \
	gguf-dl gguf-run gguf-test gguf-logs gguf-stop

help: ## List targets
	@echo "Models: make <name>-run | <name>-test | <name>-logs | <name>-stop   (name: flash-next, muse, gguf)"
	@echo
	@grep -hE '^[a-zA-Z0-9_.-]+:.*## ' $(MAKEFILE_LIST) \
		| sed -E 's/^([^:]+):[[:space:]]*##[[:space:]]+/\1\t/' \
		| awk -F'\t' '{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ============================================================
# Build (one image for all models)
# ============================================================
build: ## Build $(IMAGE):$(V) (source = SOURCE)
	docker build -f $(DOCKERFILE) \
		--build-arg TAG=$(V) \
		--build-arg ONECAT_REPO=$(ONECAT_REPO) \
		--build-arg ONECAT_BRANCH=$(SOURCE) \
		--build-arg ONECAT_REFRESH=$(REFRESH) \
		-t $(IMAGE):$(V) $(CONTEXT)

build-nocache: ## Same, without layer cache
	docker build --no-cache -f $(DOCKERFILE) \
		--build-arg TAG=$(V) \
		--build-arg ONECAT_REPO=$(ONECAT_REPO) \
		--build-arg ONECAT_BRANCH=$(SOURCE) \
		--build-arg ONECAT_REFRESH=$(REFRESH) \
		-t $(IMAGE):$(V) $(CONTEXT)

# ============================================================
# Model targets: run / test / logs / stop — via template
# Template args:    1=name 2=container 3=port 4=image:tag
#                   5=model 6=served-id 7=drafter-dir(empty=none) 8=extras 9=human 10=user-knob
# ============================================================
define MODEL_TMPL
$(1)-run: ## Start $(9) (detached, port $(3))
	-docker rm -f $(2) 2>/dev/null || true
	mkdir -p $(PACKS_DIR)
	docker run -d --name $(2) $(RUN_FLAGS) -p $(3):8000 $(4) \
		serve --model $(5) --served-model-name $(6) $(SERVE_FLAGS) \
		$(if $(7),--dflash2-dir /models/$(7)) $(if $(8),$(8)) $(10)
	@echo "$(9): http://localhost:$(3)/v1/models (first start packs weights into .1cw — slow)"

$(1)-test: ## Smoke request against $(9)
	curl -s http://localhost:$(3)/v1/chat/completions \
		-H "Authorization: Bearer $(VLLM_API_KEY)" -H 'Content-Type: application/json' \
		-d '{"model":"$(6)","messages":[{"role":"user","content":"Say one word: ready"}],"max_tokens":16}'
	@echo

$(1)-logs: ## Logs of $(9)
	docker logs -f $(2)

$(1)-stop: ## Stop and remove $(2)
	-docker stop $(2) 2>/dev/null || true
	-docker rm $(2) 2>/dev/null || true
endef

$(eval $(call MODEL_TMPL,flash-next,$(FLASH_CONTAINER),$(FLASH_PORT),$(IMAGE):$(FLASH_IMAGE_TAG),\
	/models/$(FLASH_DIR),$(FLASH_ID),$(FLASH_DRAFT),\
	--mtp-steps $(SPEC_TOKENS) --default-chat-template-kwargs '{"enable_thinking":true}',\
	Qwen3.8-Flash-Next,$(FLASH_ARGS)))

$(eval $(call MODEL_TMPL,muse,$(MUSE_CONTAINER),$(MUSE_PORT),$(IMAGE):$(MUSE_IMAGE_TAG),\
	/models/$(MUSE_DIR),$(MUSE_ID),$(MUSE_DRAFT),,\
	Muse Glimmer 1.5 (vision in weights),$(MUSE_ARGS)))

# $(eval $(call MODEL_TMPL,v2,$(V2_CONTAINER),$(V2_PORT),$(IMAGE):$(V2_IMAGE_TAG),\
# 	$(MODEL),$(ID_MODEL),,--mtp-steps $(SPEC_TOKENS),generic onecat,$(V2_ARGS)))

# --- Muse helper targets ---
muse-dl: ## Download Muse Glimmer 1.5 NVFP4 + DFlash2 drafter into $(MODELS_DIR)
	hf download $(MUSE_OWNER)/$(MUSE_DIR) --local-dir $(MODELS_DIR)/$(MUSE_DIR)
	hf download $(MUSE_OWNER)/$(MUSE_DRAFT) --local-dir $(MODELS_DIR)/$(MUSE_DRAFT)

# ============================================================
# llama.cpp: Qwen3.8-27B GGUF (vision) — separate stack, port 8001
# ============================================================
GGUF_DIR       ?= Qwen3.8-27B-GGUF
GGUF_BASE      ?= https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
GGUF_WEIGHTS   ?= Qwen3.8-27B-UD-Q3_K_XL.gguf
GGUF_MMPROJ    ?= mmproj-F16.gguf
GGUF_DRAFT     ?= mtp-Qwen3.8-27B-Q4_0.gguf
GGUF_IMAGE     ?= ghcr.io/ggml-org/llama.cpp:server-cuda
GGUF_CONTAINER ?= qwen38-27b
GGUF_PORT      ?= 8001
GGUF_GPU       ?= 4
GGUF_NGL       ?= 8
GGUF_CTX       ?= 16384

gguf-dl: ## Download Qwen3.8-27B GGUF (weights + mmproj + MTP draft)
	mkdir -p $(MODELS_DIR)/$(GGUF_DIR)
	cd $(MODELS_DIR)/$(GGUF_DIR) && \
	wget -c $(GGUF_BASE)/$(GGUF_WEIGHTS) && \
	wget -c $(GGUF_BASE)/$(GGUF_MMPROJ) && \
	wget -c $(GGUF_BASE)/MTP/$(GGUF_DRAFT)

gguf-run: ## Start Qwen3.8-27B GGUF (llama.cpp, GPU $(GGUF_GPU), port $(GGUF_PORT))
	-docker rm -f $(GGUF_CONTAINER) 2>/dev/null || true
	docker run -d --name $(GGUF_CONTAINER) \
		--restart unless-stopped \
		--gpus '"device=$(GGUF_GPU)"' \
		-p $(GGUF_PORT):8080 \
		-v $(MODELS_DIR):/models:ro \
		$(GGUF_IMAGE) \
		--model /models/$(GGUF_DIR)/$(GGUF_WEIGHTS) \
		--mmproj /models/$(GGUF_DIR)/$(GGUF_MMPROJ) \
		--model-draft /models/$(GGUF_DIR)/$(GGUF_DRAFT) --spec-draft-n-max 4 \
		--n-gpu-layers $(GGUF_NGL) --flash-attn on \
		-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
		-c $(GGUF_CTX) --jinja \
		--host 0.0.0.0 --port 8080 \
		--api-key $(VLLM_API_KEY)
	@echo "GGUF server: http://localhost:$(GGUF_PORT)/v1 (vision: grep mtmd in the logs)"

gguf-test: ## Smoke request against Qwen3.8-27B GGUF
	curl -s http://localhost:$(GGUF_PORT)/v1/chat/completions \
		-H "Authorization: Bearer $(VLLM_API_KEY)" -H 'Content-Type: application/json' \
		-d '{"model":"gguf","messages":[{"role":"user","content":"Say one word: ready"}],"max_tokens":16}'
	@echo

gguf-logs: ## Logs of $(GGUF_CONTAINER)
	docker logs -f $(GGUF_CONTAINER)

gguf-stop: ## Stop and remove $(GGUF_CONTAINER)
	-docker stop $(GGUF_CONTAINER)
	-docker rm $(GGUF_CONTAINER)

# ============================================================
# Diagnostics and upkeep
# ============================================================
doctor: ## onecat doctor: GPUs, SM clocks, ECC, NVLink, C ABI
	docker run --rm --gpus all --ipc=host $(IMAGE):$(V) doctor

shell: ## bash inside the $(IMAGE):$(V) image for debugging
	docker run --rm -it --gpus all --ipc=host \
		-v $(MODELS_DIR):/models:ro -v $(PACKS_DIR):/var/cache/onecat/packs \
		--entrypoint bash $(IMAGE):$(V)

status: ## Status of all containers managed by this Makefile
	docker ps -a --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}' \
		--filter name=1cat- --filter name=qwen38-27b

stop-all: ## Stop all containers managed by this Makefile
	-docker rm -f $(FLASH_CONTAINER) $(MUSE_CONTAINER) $(GGUF_CONTAINER) 2>/dev/null || true
