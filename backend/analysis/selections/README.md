# Подбор по репликам

```python
from backend.analysis.selections import RequestSpec, select
from backend.analysis.windows import analyze_windows

search = analyze_windows(opened, video, phrases).search
spec = RequestSpec(batching_version, batching_parameters, instruction, schema_json)
result = select(opened, video, phrases, search, runtime, spec, open_session)
```

Передайте один снимок входов: `ProjectFile`, допущенное видео, реплики T03 в порядке CSV и их текущий `ShotSearch` T16. `result.selections` содержит проверенные оценки по ID реплик, включая `Selection((), ())`. Реплик без кандидатов в словаре нет: их ID перечислены в `skipped`. `reused` и `evaluated` считают реплики, а не пакеты.

Фабрика `open_session()` вызывается один раз при первом промахе. Она возвращает контекстный менеджер, который выдаёт функцию `evaluate(query, png)`, освобождает ресурсы при выходе и не подавляет исключения. `query` — полный `QwenInput`, `png` — байты только его изображений по ID. Адаптер отвечает за фактическое соответствие `Runtime` и настроек, разбиение, проверку ответов отдельных запросов и возврат одного `Selection` после всех пакетов. При сбое он должен выбросить исключение, а не вернуть частичный результат. Для продолжения вызовите `select` заново с актуальными входами.

У T05 один план встречается в окне реплики один раз. В запросе и кэше используются локальные ID планов и кандидатов по порядку передачи: расширение общего участка за пределами окна может изменить ID T05 без изменения входа модели. ID изображений T05 привязаны к абсолютным кадрам и передаются как есть. В `matches` и `sequences` сборщик получает текущие ID кандидатов T05. Применяются ограничения `backend/cache/README.md`; T17 не повторяет поиск, декодирование и допуск видео.
