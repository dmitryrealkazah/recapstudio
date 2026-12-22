# Кэш одной сборки

```python
from backend.cache import Cache, Transform, cache_size, clear_cache

cache = Cache(opened, video)  # ProjectFile и AdmittedVideo от T02
regions = cache.regions(detector_version, detector_settings)
cache.put_region(completed_region)
transform = Transform(settings.image_long_side_px)
png = cache.png(frame, transform)
if png is None:
    cache.put_png(video.film, image, transform, decoded_png)  # Film декодера T05
result = cache.selection(query)
if result is None:
    cache.put_selection(query, verified_selection)
```

Создавайте сеанс заново для каждой сборки. Он сверяет полный `Film` через `inspect_film` один раз, не проверяет сетку PTS и не заменяет допуск. Передавайте только PNG текущего видео. При изменении способа преобразования меняйте `Transform.version`. T17 передаёт `QwenInput` с актуальными отпечатками изображений и публикует `Selection` только после проверки всех пакетов. `Selection((), ())` — результат, не промах.

Между сборками `cache_size(opened)` и `clear_cache(opened)` возвращают `CacheReport(size_bytes, errors)` без проверки MKV. Размер — сумма длин распознанных файлов, после очистки он измеряется заново. При ошибках подсчёта сумма неполная. Недоступный фильм при создании сеанса, изменённый проект или небезопасный каталог вызывают исключение.

Имя и заголовок записи привязаны к `project_id`. Переносите `project.json` вместе с `cache/`: после переименования каталога проект узнает свои записи. Новый проект на прежнем месте их не унаследует. Для старого формата ID берётся из `revision` и закрепляется при первом сохранении.

В `cache/` нет рекурсивного обхода: файлы без подтверждённого заголовка остаются на месте, включая повреждённые. Контрольная сумма защищает от случайной порчи, не от подделки. Предполагается один процесс записи без одновременной очистки, подмены каталогов или изменения материалов.
