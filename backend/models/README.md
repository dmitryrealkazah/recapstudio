# Комплекты моделей

## Сравнение лиц и голосов

`models({locations: true})` возвращает независимые комплекты в `comparisonModels`. Каждый устанавливается отдельно по команде `download`. RecapStudio не поставляет веса в составе приложения и не изменяет скачанные файлы.

- `mobilefacenet` — [MobileFaceNet, зеркало Findly](https://huggingface.co/sangwan001/findly-mobilefacenet/tree/bf90e70d097084b45d8fd8337bec3c9d2d9ae2e7), [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). Основа — [реализация foamliu](https://github.com/foamliu/MobileFaceNet) и [выпуск Qualcomm AI Hub 0.68.0](https://huggingface.co/qualcomm/MobileFaceNet/tree/c2347ba8f4c3aefab4021b93d6981fea53105677). Findly встроил внешние данные тензоров в `mobilefacenet.onnx` без изменения весов.
- `wespeaker` — [VoxCeleb ResNet34-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e), автор WeSpeaker, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Файл `voxceleb_resnet34_LM.onnx` используется без изменений.
- `talknet` — [TalkNet-ASD, зеркало taaranath](https://huggingface.co/taaranath/TalkNet_ASD/tree/553ce047dc2421debb30770a18e3251064ec6752), `pretrain_TalkSet.model`, лицензия MIT по карточке весов. Реализация вывода в `talknet.py` адаптирована из [TalkNet-ASD](https://github.com/TaoRuijie/TalkNet-ASD) (Tao Ruijie, MIT). В общей папке комплект устанавливается в `voices`.

Перед запуском `models.verified_comparison_path(key, stop)` заново проверяет размер и SHA-256 по `comparison.py` и возвращает локальный путь к весам. Проверка не требует сети, YuNet или Whisper.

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

## Выравнивание слов

После T119 выбран прямой CTC с `internalhell/wav2vec2-large-ru-5ep@0595511b9ca3621f55f0fd5f8f4ef4c9edd0f07f` (Apache-2.0 по карточке издателя, происхождение и условия — `alignment_research.md`). Веса не входят в приложение. `models({locations: true})` возвращает `alignmentModels` отдельно от `speechModels`. В общей папке комплект лежит в `speech/<ревизия>`. При подключении папки нужны ровно шесть файлов `ALIGNMENT` из `speech_catalog.py`; допустимы также `README.md` и маркер `.verified`.

Для нового выравнивания нужны `uv sync --locked --extra speech`, CUDA и место во временной папке под копию комплекта (1 261 971 570 байт) помимо WAV. После подготовки звука приложение копирует шесть файлов в отдельную временную папку и проверяет SHA-256 копии. Transformers открывает только эту копию в автономном режиме с `use_safetensors=True`. WhisperX и таблицы Punkt не нужны. Для чтения результата не нужны ни веса выравнивания, ни веса распознавания.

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

На вход `download` передавать `ModelVersion(bundle_id, revision)` из `backend.contracts`, а не URL или метаданные. ID — полное имя репозитория Qwen. Необязательные аргументы `destination` (родитель папки ревизии) и `existing` (папка с файлами) принимают абсолютный `Path` и исключают друг друга. Для `existing` и найденного каталога ревизии в `destination` доступна только проверка, без сети и записи к весам. Путь и отметка проверки сохраняются атомарно в профиле `RecapStudio` отдельно для каждой пары ID и ревизии.

`list_models()` читает локальные метаданные: `available` — ещё нет каталога ревизии и привязки, `downloaded` — совпадают отметка проверки, состав, размеры, идентификаторы и время изменения файлов, `damaged` — требуется перепроверка или восстановление. Это не защита от подделки метаданных. `verified_paths` заново проверяет оба SHA-256 перед выдачей внутренних путей Python. Отсутствие комплекта — `ModelError`, повреждение — `Damaged`. Папки передаются в IPC только по запросу `models` с `locations: true` (см. `repository.md`).

## Установка Qwen, Whisper и GigaAM

`progress(stage, current, total, filename)` получает байты по всему комплекту отдельно для `download` и `verify`, включая границы файлов. При повторной команде сначала выполняется `verify`; если файлы исправны, загрузки нет. `cancel.set()` останавливает операцию между блоками до публикации; ожидание сетевого ввода может задержать отмену (таймаут сокета 30 с). Перехватывать `Cancelled` до общего `ModelError`, пользователю передавать только текст ошибки.

При таймауте, обрыве соединения или HTTP 5xx загрузчик делает до трёх попыток на файл. Паузу в 0,5 с между попытками можно отменить. Уже полученные файлы остаются во временном каталоге этой операции. Текущий файл скачивается заново, поэтому `current` возвращается к числу байтов предшествующих файлов. Ошибки записи, проверки размера и SHA-256 не вызывают автоматического повтора.

Каталог ревизии публикуется переименованием в `destination`, а без него — в `%LOCALAPPDATA%/RecapStudio/models` или `$XDG_DATA_HOME/RecapStudio/models` (по умолчанию `~/.local/share/RecapStudio/models`). Для восстановления нужно место под новый комплект целиком. После отмены или ошибки повторная команда скачивает файлы с начала.

Если при закрытии окна Python принудительно завершён во время сетевого чтения, незавершённые файлы могут остаться на диске. В стандартном хранилище следующая команда `download` без указания папки до проверки свободного места удаляет только распознанные остатки `models/.recap-download-<ревизия>-<uuid>/pair` с меткой владельца в родительском каталоге. Без метки, при посторонних файлах или ссылках автоматического удаления нет. Если публикация оборвалась между переименованиями, сохранённый каталог `damaged` возвращается на место отсутствующей ревизии. Если ревизия уже существует, найденная резервная копия остаётся на диске.

Установка и восстановление используют одну неблокирующую блокировку `RecapStudio/.models.lock` на профиль. Файл остаётся на диске; блокировку снимает ОС при закрытии файла или завершении процесса. Второй процесс может читать каталог, но не устанавливать модель одновременно с первым.
