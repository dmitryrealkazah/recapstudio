# Окружение распознавания речи

Для T31 и T41 на CPython 3.13 (Windows 11 x64 или Linux x64 с glibc 2.28 и новее) подготовить зависимости из корня проекта при доступной сети:

```sh
uv sync --locked --extra speech
```

Это не установка весов: комплекты из `speech_catalog.py` устанавливаются отдельно через «Модели». Обычный `uv sync --locked` возвращает базовое окружение и удаляет дополнение. Для запуска без синхронизации использовать `uv run --no-sync` или интерпретатор этого окружения. Проверить выбор готовых пакетов без установки можно через `uv sync --locked --extra speech --no-build --dry-run --python-platform windows` и аналогично с `x86_64-manylinux_2_28`.

## CUDA и T31

`faster-whisper==1.2.1` передаёт `metadata_errors="ignore"` в `av.open`. PyAV 19.1.0 отвергает этот аргумент при первом декодировании, хотя импорт проходит. Поэтому в `speech` закреплён `av==18.0.0`. После синхронизации проверить `decode_audio` на синтетическом моно WAV без весов и вычислений на GPU:

```sh
uv run --no-sync python -c "import io, wave, av; from faster_whisper.audio import decode_audio; b = io.BytesIO(); w = wave.open(b, 'wb'); w.setparams((1, 2, 16000, 0, 'NONE', '')); w.writeframes(bytes([0, 64]) * 1600); w.close(); b.seek(0); x = decode_audio(b); assert x.shape == (1600,) and (x == 0.5).all(); print(av.__version__, x.shape, x.dtype)"
```

Ожидаемый вывод: `18.0.0 (1600,) float32`.

`torch` и `torchaudio` версии `2.10.0+cu128` берутся только из индекса PyTorch для CUDA 12.8. Нужен драйвер NVIDIA; системные CUDA Toolkit и cuDNN не закладываем. Для `faster-whisper==1.2.1` с `ctranslate2==4.9.4` использовать cuBLAS 12 и cuDNN 9 из окружения Python.

- На Windows в процессе распознавания зарегистрировать `importlib.metadata.distribution("torch").locate_file("torch/lib")` через `os.add_dll_directory` и сохранить возвращённый объект до завершения обработки всех сегментов. Добавить этот каталог в начало `PATH` только процесса распознавания для динамической загрузки DLL. Затем импортировать `ctranslate2` и `faster_whisper`.
- На Linux до старта дочернего Python добавить каталоги `nvidia/cublas/lib` и `nvidia/cudnn/lib` из `site-packages` окружения в начало `LD_LIBRARY_PATH`. Их предоставляют зависимости PyTorch `nvidia-cublas-cu12` и `nvidia-cudnn-cu12`.

Не импортировать эти библиотеки при старте основного приложения. В процессе распознавания до импорта библиотек задать `HF_HUB_OFFLINE=1` и `TRANSFORMERS_OFFLINE=1`. Обоим исполнителям передавать проверенный каталог T38, не имя репозитория, и `local_files_only=True`. Для Whisper заранее проверить в том числе `tokenizer.json`: при его отсутствии библиотека может искать другой токенизатор. Отсутствие файла, зависимости или CUDA завершает запуск с указанием причины, без смены модели или устройства.

## GigaAM-v4 RNNT и T41

Для `ai-sage/GigaAM-v4` ревизии `9fe3ebf50c9e0cce5eed60d546938632238b6a96` версия `transformers==4.57.1` соответствует `config.json`. Загружать `GigaAMModel.from_pretrained` из `modeling_gigaam.py` только для проверенной ревизии после сверки SHA-256 файлов с каталогом. Режим без сети сам по себе не изолирует исполняемый код.

В этой ревизии `torchaudio.transforms.MelSpectrogram` нужен для признаков, `omegaconf` — для конфигурации, `sentencepiece` — для `raw_tokenizer.model` и `e2e_tokenizer.model`. Модуль также импортирует `soundfile`, `numpy`, `tqdm`. Для `transcribe_longform` нужны `vad_config.json` и `vad.safetensors` рядом с `model.safetensors`: встроенный VAD читает веса через `safetensors`, отдельный сервис или загрузка VAD не нужны. Штатный `load_audio` вызывает `ffmpeg` через `PATH`; для уже подготовленного в T30 моно WAV 16 кГц достаточно чтения через `soundfile` вместо повторного декодирования.

## Проверка на Windows

На проверяемом SHA после установки отключить сеть. В PowerShell проверить окружение без исполнения кода весов:

```powershell
nvidia-smi
ffmpeg -version
uv run --no-sync python -c "import os, importlib.metadata; d = importlib.metadata.distribution('torch').locate_file('torch/lib'); dll = os.add_dll_directory(d); os.environ['PATH'] = str(d) + os.pathsep + os.environ['PATH']; import ctranslate2, faster_whisper; print(ctranslate2.get_supported_compute_types('cuda'))"
uv run --no-sync python -c "import torch, torchaudio, soundfile, omegaconf, sentencepiece, safetensors.torch; from transformers import PreTrainedModel; print(torch.__version__, torchaudio.__version__, torch.cuda.get_device_name(0), torch.version.cuda, torch.backends.cudnn.version())"
```

Ожидаются RTX 4070 Ti (драйвер 610.88), CUDA 12.8, cuDNN 9, поддержка `float16` в CTranslate2 и совпадающие версии PyTorch и torchaudio. Импорты не проверяют загрузку всех DLL при вычислении. В S09 на том же SHA выполнить обе расшифровки без сети, включая речь после длинной паузы в конце записи, и проверить освобождение GPU между запусками.
