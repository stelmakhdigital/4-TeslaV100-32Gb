# Makefile для сборки и запуска 1Cat-vLLM в Docker
# Использование: make help

# --- Параметры (можно переопределить: make build IMAGE=myrepo/1cat:dev) ---
IMAGE          ?= 1cat-vllm
TAG            ?= main
DOCKERFILE     ?= Dockerfile.1cat-main
CONTEXT        ?= .
MODELS_DIR     ?= $(HOME)/LLM/models
HF_TOKEN       ?=
CONTAINER_NAME ?= 1cat-vllm
PORT           ?= 8000

# Параметры запуска vLLM для Flash-Next
MODEL          ?= /models/RadixArk_Qwen3.8-Flash-Next-NVFP4
ID_MODEL       ?= Qwen3.8-Flash-Next-NVFP4
GPU            ?= 0,1,2,3
TP_SIZE        ?= 4
DCP_SIZE       ?= 2
KV_CACHE_DTYPE ?= float16
MAX_MODEL_LEN  ?= 262144
GPU_MEM_UTIL   ?= 0.89
SPEC_TOKENS    ?= 5
EXTRA_ARGS     ?=

# Слой с git clone закеширован. make build REFRESH=$(date +%s) переклонирует main.
REFRESH        ?= latest

.PHONY: help build build-nocache run run-shell stop logs clean push check

ifneq (,$(wildcard .env))
    include .env
    export
endif

# Собираем строку с переменными окружения для docker run
DOCKER_ENV := $(if $(HF_TOKEN),-e HF_TOKEN=$(HF_TOKEN),)

help: ## Показать список целей
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

build: ## Собрать образ (кэш включён; REFRESH=$(date +%s) — взять свежий main)
	docker build -f $(DOCKERFILE) --build-arg ONECAT_REFRESH=$(REFRESH) -t $(IMAGE):$(TAG) $(CONTEXT)

build-nocache: ## Собрать образ без кэша (чистая сборка)
	docker build --no-cache -f $(DOCKERFILE) --build-arg ONECAT_REFRESH=$(REFRESH) -t $(IMAGE):$(TAG) $(CONTEXT)

check: ## Проверить, что кастомные SM70-расширения импортируются
	docker run --rm --gpus all $(IMAGE):$(TAG) \
		python -c "import torch, vllm, flash_attn_v100; \
		print('torch', torch.__version__); \
		print('vllm', vllm.__version__); \
		print('flash_attn_v100 OK')"


run: ## Запустить сервер vLLM (detached)
	-docker rm -f $(CONTAINER_NAME) 2>/dev/null || true
	docker run -d --name $(CONTAINER_NAME) \
		--ipc=host \
		-p $(PORT):8000 \
		-v $(MODELS_DIR):/models \
		-e CUDA_DEVICE_ORDER=PCI_BUS_ID \
		-e CUDA_VISIBLE_DEVICES=$(GPU) \
		--env-file .env \
		$(IMAGE):$(TAG) \
		vllm serve $(MODEL) \
			--served-model-name $(ID_MODEL) \
			--tensor-parallel-size $(TP_SIZE) \
			--decode-context-parallel-size $(DCP_SIZE) \
			--dtype half \
			--api-key $(VLLM_API_KEY) \
			--kv-cache-dtype $(KV_CACHE_DTYPE) \
			--max-model-len $(MAX_MODEL_LEN) \
			--max-num-batched-tokens 4096 \
			--max-num-seqs 8 \
			--gpu-memory-utilization $(GPU_MEM_UTIL) \
			--attention-backend FLASH_ATTN_V100 \
			--enable-prefix-caching \
			--partial-prefix-cache \
			--block-size 2048 \
			--mamba-block-size 2048 \
			--mamba-cache-mode align \
			--mixed-prefill-step-latency-ms 0 \
			--mamba-ssm-cache-dtype float32 \
			--enable-prompt-tokens-details \
			--kernel-config '{"sm70_hcx": true, "sm70_qsa_prep": true, "sm70_hcx_local_schedule": true, "hc_weight_storage": "sharded", "qsa_host_kv": true, "qsa_host_kv_dtype": "int8_per_token_head", "qsa_host_kv_draft_dtype": "int8_per_token_head", "qsa_host_kv_hot_dtype": "int8_per_token_head", "qsa_host_kv_hot_tokens": 262144, "qsa_host_kv_prefill_stage_tokens": 262144, "qsa_host_kv_trim_warmup_cache": true, "qsa_host_kv_state_blocks": 176, "qsa_host_kv_history_blocks": 768}' \
			--speculative-config '{"method": "mtp", "num_speculative_tokens": $(SPEC_TOKENS), "draft_sample_method": "greedy"}' \
			--enable-auto-tool-choice \
			--tool-call-parser qwen3_coder \
			--reasoning-parser qwen3 \
			--default-chat-template-kwargs '{"enable_thinking":true}' \
			--limit-mm-per-prompt '{"video":0,"audio":0}' \
			--seed 0 \
			--trust-remote-code \
			$(EXTRA_ARGS)
	@echo "Сервер запущен: http://localhost:$(PORT)/v1/models"


run-shell: ## Запустить интерактивный shell в контейнере (для отладки)
	docker run --rm -it --gpus all --ipc=host \
		-v $(MODELS_DIR):/models \
		$(DOCKER_ENV) \
		$(IMAGE):$(TAG) bash

stop: ## Остановить и удалить контейнер
	-docker stop $(CONTAINER_NAME)
	-docker rm $(CONTAINER_NAME)

logs: ## Смотреть логи запущенного контейнера
	docker logs -f $(CONTAINER_NAME)

push: ## Отправить образ в registry (нужен docker login)
	docker push $(IMAGE):$(TAG)

clean: ## Удалить локальный образ
	docker rm -f $(IMAGE) 2>/dev/null || true
	docker rmi $(IMAGE):$(TAG)

# ============================================================
# Qwen3.8-27B GGUF (vision) на RTX 2060 + CPU + RAM (llama.cpp)
# ============================================================
GGUF_DIR       ?= Qwen3.8-27B-GGUF
GGUF_MOUNT     ?= /models
GGUF_BASE      ?= https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main
GGUF_WEIGHTS   ?= Qwen3.8-27B-UD-Q3_K_XL.gguf
GGUF_MMPROJ    ?= mmproj-F16.gguf
GGUF_MTPDIR    ?= MTP
GGUF_DRAFT     ?= mtp-Qwen3.8-27B-Q4_0.gguf
GGUF_IMAGE     ?= ghcr.io/ggml-org/llama.cpp:server-cuda
GGUF_CONTAINER ?= qwen38-27b
GGUF_PORT      ?= 8001
GGUF_GPU       ?= 4
GGUF_NGL       ?= 8
GGUF_CTX       ?= 16384

.PHONY: gguf-dl gguf-run gguf-stop gguf-logs gguf-test

gguf-dl: ## Скачать GGUF-файлы Qwen3.8-27B (веса + mmproj + MTP draft)
	mkdir -p $(MODELS_DIR)/$(GGUF_DIR)
	cd $(MODELS_DIR)/$(GGUF_DIR) && \
	wget -c $(GGUF_BASE)/$(GGUF_WEIGHTS) && \
	wget -c $(GGUF_BASE)/$(GGUF_MMPROJ) && \
	wget -c $(GGUF_BASE)/$(GGUF_MTPDIR)/$(GGUF_DRAFT)

gguf-run: ## Запустить Qwen3.8-27B (vision) на RTX 2060, порт $(GGUF_PORT)
	-docker rm -f $(GGUF_CONTAINER) 2>/dev/null || true
	docker run -d --name $(GGUF_CONTAINER) \
		--restart unless-stopped \
		--gpus '"device=$(GGUF_GPU)"' \
		-p $(GGUF_PORT):8080 \
		-v $(MODELS_DIR):$(GGUF_MOUNT) \
		$(GGUF_IMAGE) \
		--model $(GGUF_MOUNT)/$(GGUF_DIR)/$(GGUF_WEIGHTS) \
		--mmproj $(GGUF_MOUNT)/$(GGUF_DIR)/$(GGUF_MMPROJ) \
		--model-draft $(GGUF_MOUNT)/$(GGUF_DIR)/$(GGUF_DRAFT) --spec-draft-n-max 4 \
		--n-gpu-layers $(GGUF_NGL) \
		--flash-attn on \
		-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
		-c $(GGUF_CTX) \
		--jinja \
		--host 0.0.0.0 --port 8080 \
		--api-key $(VLLM_API_KEY)
	@echo "Vision-сервер: http://localhost:$(GGUF_PORT)/v1"
	@echo "Проверка vision: docker logs $(GGUF_CONTAINER) | grep mtmd"

gguf-stop: ## Остановить и удалить контейнер qwen38-27b
	-docker stop $(GGUF_CONTAINER)
	-docker rm $(GGUF_CONTAINER)

gguf-logs: ## Логи qwen38-27b
	docker logs -f $(GGUF_CONTAINER)

gguf-test: ## Быстрый smoke-текстом через OpenAI API
	curl -s http://localhost:$(GGUF_PORT)/v1/chat/completions \
		-H "Authorization: Bearer $(VLLM_API_KEY)" \
		-H "Content-Type: application/json" \
		-d '{"model":"gguf","messages":[{"role":"user","content":"Скажи одно слово: готов"}],"max_tokens":16}'
	@echo
