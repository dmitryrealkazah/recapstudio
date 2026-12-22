# Проект и допуск видео

```python
from dataclasses import replace
from backend.project import (
    Draft,
    admit_video,
    create_project,
    inspect_film,
    open_project,
)

create_project(directory, Draft("Серия", radius_seconds=12))
state = open_project(directory)
state = state.save(
    replace(state.draft, film=mkv, csv=csv, voice_dir=voice, analysis=settings)
)
film = inspect_film(mkv)

# Только по команде сборки
project = state.draft.require_project()
video = admit_video(project.film)
```

`directory` — папка проекта, выбранные материалы — абсолютные `Path`, `settings` — `AnalysisSettings` T01. Радиус в примере не является значением по умолчанию. `state.unavailable` перечисляет недоступные выбранные пути; перенесённый файл указывают через `state.save(replace(state.draft, film=new_path))`. Сохраняет один владелец, используя последний возвращённый `state`. При создании `project.json` нужна поддержка жёстких ссылок (NTFS). Открытие не вызывает FFprobe. `require_project()` возвращает `Project` после повторной проверки доступности и настроек, не проверяет CSV, записи и совместимость с конкретной сборкой Qwen.

`inspect_film` вызывает `RECAP_FFPROBE` или `ffprobe` из PATH для первого видеопотока без обложек. Для проверки меток до сборки `film.duration_seconds` — `Fraction` по `duration_ts` или концу дорожки `DURATION` минус начало. Без этих данных длительность не подтверждена: длину контейнера не подставляем. Перед повторным использованием сравнивать **весь `Film`**, не только `film.source`: контракт `Source` не содержит формат пикселей и ряд других параметров. Подмена со всеми теми же признаками не обнаруживается.

`admit_video` при отказе поднимает `ValueError` с причиной и рекомендацией. Как в S01, предполагается один пакет на кадр H.264. `video.pts` — все исходные метки в порядке показа; ноль фильма — `video.pts[0]`. Для поиска использовать `video.film.source.fps`, для границ фильма после допуска — `video.duration_seconds` по числу кадров. Для `EditPlan.fps` использовать `video.timeline_fps` без пересчёта номеров кадров.
