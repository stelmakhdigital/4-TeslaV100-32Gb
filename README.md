# 1Cat V2 на Tesla V100 (SM70)

Единый Docker-стек для локального инференса: движок **onecat** (чистый Rust +
AOT CUDA sm_70, без Python/PyTorch в рантайме). Сборка — `Dockerfile.1cat`,
управление — один `Makefile` с унифицированными целями.

Актуальная версия одна на всё: `V=v2.1.0` (тег образа и источника `1CatRT`).

## Требования: NVIDIA Container Toolkit

```bash
# Добавить репозиторий NVIDIA
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# Docker на NVIDIA runtime
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo systemctl restart docker

# Проверка: GPU видны в контейнере
docker run --rm --gpus all nvidia/cuda:12.8.0-runtime-ubuntu22.04 nvidia-smi
```

## Быстрый старт

```bash
cp .env.example .env      # вписать VLLM_API_KEY и HF_TOKEN
make v2-build             # собрать 1cat-onecat:v2.1.0
make flash-next-run       # Qwen3.8-Flash-Next на 4xV100, порт 8000
make flash-next-test      # smoke-запрос
make status               # состояние контейнеров
```

Первый запуск модели упаковывает веса в `.1cw`-кэш (`$(PACKS_DIR)`,
по умолчанию `~/.cache/1cat-packs`) — минуты/часы в зависимости от модели;
дальнейшие старты — десятки секунд. В кэше нужно место ~ размер весов.

## Модели

Все модели — одним образом, у каждой четыре цели:
`make <name>-run` / `-test` / `-logs` / `-stop`.

| name | модель | порт | драфтер | примечание |
|---|---|---:|---|---|
| `flash-next` | Qwen3.8-Flash-Next NVFP4 (125B-A6B MoE) | 8000 | DFlash2 (K≤5) по умолчанию | мышление включено (`enable_thinking`) |
| `muse` | Muse Glimmer 1.5 30B NVFP4 | 8000 | DFlash2 assistant (K=7) | vision из QAT-весов, отдельный vision-образ не нужен |
| `v2` | любая модель onecat'ом | 8000 | MTP (K=5) | `make v2-run MODEL=/models/... ID_MODEL=...` |
| `gguf` | Qwen3.8-27B GGUF (llama.cpp) | 8001 | MTP draft | другой образ/стек; `make gguf-dl` качает веса+mmproj+draft |

Скачивание весов Muse: `make muse-dl` (зеркало `empiriolabsai`;
`MUSE_OWNER=meta-models` — официальный источник, 403 в неподдерживаемых регионах).

## Диагностика

```bash
make doctor      # GPU, SM-клоки, ECC, NVLink, C ABI
make status      # все контейнеры этого Makefile
make shell       # bash внутри образа (отладка)
make stop-all    # погасить всё
```

## Переопределение параметров

Порядок приоритетов: аргумент командной строки > `.env` > дефолт Makefile.
Полный список knobs — в `.env.example` (`V`, `GPU`, `TP_SIZE`, `SPEC_TOKENS`,
`KV_CODEC`, `MAX_MODEL_LEN`, ...). Примеры:

```bash
make flash-next-run GPU=0,1 TP_SIZE=2          # разово
make v2-build SOURCE=main REFRESH=$(date +%s)  # собрать со свежего main 1CatRT
```

Откат на старый образ — только тегом, без правок:

```bash
make flash-next-run FLASH_IMAGE_TAG=v2.0.1
make muse-run       MUSE_IMAGE_TAG=v2.0.1-vision
```

## Структура

```
Makefile          единые цели (помощь: make help)
Dockerfile.1cat   V2-образ: AOT sm_70 + Rust onecat, hygiene-гейты сборки
.env              секреты + твои overrides (в .gitignore)
.env.example      шаблон (коммитится)
```

## Известные мелочи

- `docker ps` показывает `(unhealthy)` у контейнеров, хотя `/health` отвечает
  `200`: в `HEALTHCHECK` образа URL собирается с неразрешённой переменной
  порта. На работу не влияет; лечится захардкодить 8000 в `Dockerfile.1cat`.
- Старт с холодным экспертным кэшем первые минуты медленнее — прогревается
  на трафике (это же касается первого бенчмарка после рестарта).

## Видео

Подробный рассказ о сборке моего AI-сервера:

- https://www.youtube.com/watch?v=npJOnXrIjVk
- https://www.youtube.com/watch?v=PCodiquNJuI
