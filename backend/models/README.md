# Загрузка пар GGUF для S06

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

`progress(stage, current, total, filename)` получает байты по всей паре отдельно для `download` и `verify`, включая границы файлов. При повторной команде сначала выполняется `verify`; если файлы исправны, загрузки нет. `cancel.set()` останавливает операцию между блоками до публикации; ожидание сетевого ввода может задержать отмену (таймаут сокета 30 с). Перехватывать `Cancelled` до общего `ModelError`, пользователю передавать только текст ошибки.

Каталог ревизии публикуется переименованием в `%LOCALAPPDATA%/RecapStudio/models` или `$XDG_DATA_HOME/RecapStudio/models` (по умолчанию `~/.local/share/RecapStudio/models`). Для восстановления нужно место под новую пару целиком. После отмены или ошибки повторная команда скачивает файлы с начала.
