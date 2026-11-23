## Установите NVIDIA Container Toolkit

```bash
# Добавить репозиторий NVIDIA
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
```

## Настройте Docker для использования NVIDIA runtime

```bash
sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
sudo systemctl restart docker
```

## Проверьте, что GPU теперь видны внутри контейнера

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```


--------------------------


# 1. Собрать образ (долго — компиляция CUDA-ядер)
make build

# 2. Проверить, что SM70-расширения на месте
make check

# 3. Запустить сервер
make run MODEL=/models/Qwen3.8-27B-QUARTZ-NVFP4 TP_SIZE=4

# 4. Проверить API
curl http://localhost:8000/v1/models

# 5. Смотреть логи
make logs

# 6. Остановить
make stop


-------------------------


## Переопределение параметров

# Другой путь к моделям и другой порт
make run MODELS_DIR=/data/models PORT=8080

# Другая модель и TP
make run MODEL=/models/Qwen3.8-Flash-Next-NVFP4 TP_SIZE=8 MAX_MODEL_LEN=131072

# Передать произвольные аргументы vLLM
make run EXTRA_ARGS="--enable-prefix-caching --max-num-seqs 8"

# Собрать под другим тегом
make build TAG=v1.0-dev

