# Комплекты моделей

## Распознавание речи

`speech_catalog.py` содержит кандидатов D10. Для неизвестной пары ID и ревизии из `ModelVersion` поиск `speech_bundle` вызывает `ValueError`, а загрузчик `models.download` — `ModelError`. Загрузчик проверяет все файлы и публикует их с исходными именами в одном каталоге ревизии. Пример просмотра каталога без сети и весов:

```python
from backend.models.speech_catalog import SPEECH_BUNDLES, speech_bundle

for entry in SPEECH_BUNDLES:
    bundle = speech_bundle(entry.model)
    print(bundle.title, bundle.model, bundle.size_bytes)
    for file in bundle.files:
        print(bundle.url(file), file.size_bytes, file.sha256)
```

Для повторной сверки запросить `https://huggingface.co/api/models/<bundle_id>/revision/<revision>?blobs=true`. Для LFS взять `siblings[].lfs.sha256` и размер, для обычных файлов посчитать SHA-256 исходных байтов по `bundle.url(file)` и сверить размер с `siblings[].size`. `blobId` не является SHA-256. В `tests/fixtures/speech_models/catalog.json` зафиксированы ревизия и общий размер каждого комплекта, а по имени каждого файла — размер в байтах и SHA-256. Тест проверяет эти значения и отсутствие повторяющихся имён в комплекте.

T31: `Systran/faster-whisper-large-v3` — CTranslate2. Передавать `WhisperModel` каталог с локальным `tokenizer.json` и `preprocessor_config.json`, а не имя модели. Для длинной записи обычный `transcribe` обрабатывает последовательные окна без отдельного VAD (`vad_filter=False`).

T41: для `v4_rnnt` из `salute-developers/GigaAM` выбрана официальная публикация `ai-sage/GigaAM-v4` в формате Transformers, ветка `rnnt` закреплена по SHA. Это не SSL и не `.ckpt` для `gigaam.load_model`. В `config.json` указаны `model_name: rnnt` и оба токенизатора. Для `transcribe_longform` нужны также `vad_config.json` и `vad.safetensors`. `modeling_gigaam.py` — исполняемый код из комплекта: не импортировать при установке, перед запуском проверить его SHA-256 вместе с остальными файлами. T41 предстоит проверить локальную загрузку без сети и без ранее заполненного кэша Transformers.

## Загрузка пар GGUF для S06

Обе пары из `qwen-runtime.md` — кандидаты для испытаний. `downloaded` означает, что размеры и SHA-256 обоих файлов проверены при публикации. Это не подтверждает совместимость с `llama-server`, не создаёт `Runtime` и не разрешает сборку. Источник размеров и SHA-256 в `catalog.py` — LFS-метаданные `https://huggingface.co/api/models/<bundle_id>/tree/<revision>`.

```python
from threading import Event
from backend.models import list_models, download, verified_paths

entry = list_models()[0]
model = entry.bundle.model
cancel = Event()
# Только по команде автора, вне потока интерфейса:
result = download(model, cancel, progress=print)
# Отдельно в испытании S06, без сети:
language, mmproj = verified_paths(model)
```

Для IPC передавать `dataclasses.asdict(entry)` и при необходимости `entry.bundle.size_bytes` (сумма, не поле структуры). На вход `download` передавать `ModelVersion(bundle_id, revision)` из `backend.contracts`, а не URL, метаданные или каталог. ID — полное имя репозитория Qwen. Только `download` обращается к сети. Запускать одну загрузку за раз.

`list_models()` читает локальные метаданные: `available` — ещё нет каталога ревизии, `downloaded` — совпадают отметка проверки, состав, размеры, идентификаторы и время изменения файлов, `damaged` — требуется перепроверка или восстановление. Это не защита от подделки метаданных. `verified_paths` заново проверяет оба SHA-256 перед выдачей внутренних путей Python. Отсутствие комплекта — `ModelError`, повреждение — `Damaged`. Пути не отправлять в IPC.

## Установка Qwen, Whisper и GigaAM

`progress(stage, current, total, filename)` получает байты по всему комплекту отдельно для `download` и `verify`, включая границы файлов. При повторной команде сначала выполняется `verify`; если файлы исправны, загрузки нет. `cancel.set()` останавливает операцию между блоками до публикации; ожидание сетевого ввода может задержать отмену (таймаут сокета 30 с). Перехватывать `Cancelled` до общего `ModelError`, пользователю передавать только текст ошибки.

При таймауте, обрыве соединения или HTTP 5xx загрузчик делает до трёх попыток на файл. Паузу в 0,5 с между попытками можно отменить. Уже полученные файлы остаются во временном каталоге этой операции. Текущий файл скачивается заново, поэтому `current` возвращается к числу байтов предшествующих файлов. Ошибки записи, проверки размера и SHA-256 не вызывают автоматического повтора.

Каталог ревизии публикуется переименованием в `%LOCALAPPDATA%/RecapStudio/models` или `$XDG_DATA_HOME/RecapStudio/models` (по умолчанию `~/.local/share/RecapStudio/models`). Для восстановления нужно место под новый комплект целиком. После отмены или ошибки повторная команда скачивает файлы с начала.

Если при закрытии окна Python принудительно завершён во время сетевого чтения, незавершённые файлы могут остаться на диске. Следующая команда `download` для любой пары до проверки свободного места удаляет только распознанные остатки `models/.recap-download-<ревизия>-<uuid>/pair` с меткой владельца в родительском каталоге. Без метки, при посторонних файлах или ссылках автоматического удаления нет. Если публикация оборвалась между переименованиями, сохранённый каталог `damaged` возвращается на место отсутствующей ревизии. Если ревизия уже существует, найденная резервная копия остаётся на диске.

Установка и восстановление используют одну неблокирующую блокировку `RecapStudio/.models.lock` на профиль. Файл остаётся на диске; блокировку снимает ОС при закрытии файла или завершении процесса. Второй процесс может читать каталог, но не устанавливать модель одновременно с первым.
