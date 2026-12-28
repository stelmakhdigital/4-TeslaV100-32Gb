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

# Обычная сборка из main
make build

# Релиз 1.6.0 (TAG и ONECAT_BRANCH = v1.6.0)
make release TAG=v1.6.0

# Релиз без кэша
make release-nocache TAG=v1.6.0

# Сборка из произвольной ветки
make build TAG=dev-latest ONECAT_BRANCH=feat/foo

# Принудительно свежий git clone (сбить кэш)
make release TAG=v1.6.0 REFRESH=$(date +%s)

# Проверка версии внутри образа
docker run --rm 1cat-vllm:v1.6.0 python -c "import vllm; print(vllm.__version__)"

