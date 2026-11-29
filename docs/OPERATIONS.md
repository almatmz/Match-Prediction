# Эксплуатация

## Секреты и доступ

Запустите `python scripts/setup_env.py`. `.env` в git/ZIP не включается. При изменении POSTGRES_PASSWORD в существующем volume пароль роли сам не меняется: нужен `ALTER ROLE` в самой БД либо отдельная миграция секретов. Не удаляйте volume ради изменения пароля.

Порты db/api/frontend по умолчанию привязаны к 127.0.0.1. Для внешнего хостинга нужны собственный TLS reverse proxy, ограничение доступа, резервное копирование и наблюдение. Проект не публикует сервер самостоятельно. ADMIN_TOKEN обязателен для refresh/predict; GET остаются read-only. Пароли с URL-символами корректно кодируются SQLAlchemy URL.create в контейнере; если вручную задаёте DATABASE_URL, используйте корректное URL encoding.

API health: live = процесс доступен; ready = БД отвечает и миграции существуют. `model=false` не ломает DB readiness: это позволяет поднять систему до обучения. Отсутствие модели даёт 503 на /model и /predict, не случайный прогноз.

## Ошибки источников

- Understat `SourceUnavailableError`: откройте `docs/validation/source_contracts.json`; повторите после восстановления источника или загрузите свой ранее проверенный soccerdata export. Не заменяйте xG на FTHG. На 28.11.2026 источник показывал страницу обслуживания.
- GitHub/FPL 404/изменение схемы: проверьте наличие сезона и оригинальный header. 404 не ретраится; network/429/5xx имеют bounded retries. Не используйте `--allow-incomplete` для сокрытия ошибки в полном benchmark.
- Неизвестный клуб: обновите точное mapping JSON и стабильный FPL code, затем `init`; не используйте fuzzy matching.
- Контракт kickoff: naive/неверная timezone отклоняется на inference. Старые date-only данные не являются точными kickoff records.

Refresh сохраняет данные успешных источников, статус `partial` перечисляет error types. Полные stack traces — в server logs; в БД не сохраняется URL подключения/пароль из исключения. После перезапуска CLI serve помечает незавершённые queued/running jobs как interrupted. Идемпотентный refresh можно повторить. BackgroundTasks не является долговечной очередью с exactly-once delivery; для нескольких реплик потребуется внешний worker/очередь.

## Артефакты и откат

`artifacts/models/VERSION/manifest.json` содержит feature_version, обучающие интервалы, версии библиотек, SHA256 bundle, параметры и validation-selection metrics. `bundle.joblib` — доверенный локальный объект. Не загружайте чужие joblib/pickle: формат исполняет Python при десериализации.

`candidate.json` изменяется после train; `active.json` — только после promote. Для отката: `python -m src.cli promote --version PREVIOUS_VERSION`. Pointer заменяется атомарно, SHA проверяется перед загрузкой. Прогнозы сохраняют model_version/as_of, а каждый manifest раскрывает DC daily schedule. Для многопользовательского хранилища потребуется дополнительная подписанная registry/права доступа; checksum не заменяет подпись.

DC cache ключ включает base model version, UTC date и hash завершённой истории голов. Исправление старого результата меняет ключ. Калибратор и ensemble weight от тестовых результатов не меняются.

Raw captures и DC cache с течением времени растут. В этом выпуске автоматического удаления нет; настройте retention после резервного копирования. Исторические immutable snapshots нужны для аудита, поэтому не очищаются незаметно.

## Резервная копия

Не используйте обычный `>` для бинарного pg_dump в старом Windows PowerShell. Создайте файл внутри контейнера, затем docker cp:

```powershell
docker compose exec db pg_dump -U pitchpulse -d pitchpulse -Fc -f /tmp/pitchpulse.dump
docker compose cp db:/tmp/pitchpulse.dump ./pitchpulse.dump
docker compose cp api:/app/artifacts ./model-artifacts-backup
docker compose cp api:/app/data/raw ./raw-data-backup
```

Восстановление делайте сначала в отдельную пустую БД и проверьте counts/manifest hashes. Не запускайте `pg_restore --clean` поверх рабочей базы без проверенного плана восстановления.

## Занятые порты и Windows

В `.env` измените DB_PORT/API_PORT/FRONTEND_PORT, например 55432/18000/13000. Для локального Python скорректируйте DATABASE_URL. Для прямого browser → API доступа CORS_ORIGINS должен содержать действительный origin фронтенда; основной Next proxy работает same-origin.

Внешний код может использовать `datetime.now(UTC)`, поэтому проверки источников/расписаний зависят от корректных часов компьютера. Даты интерфейса отображаются локально браузером, API хранит UTC.

Python 3.12 окружение вызывайте через `.venv/Scripts/python.exe`, если PATH указывает на 3.10. Node — 22.12+. Docker использует Python3.12 и Node22 независимо от локального PATH.

В requirements.lock зафиксированы прямые и наблюдаемые transitive зависимости. Linux-only GUI-зависимости приходят транзитивно от soccerdata/seleniumbase, но browser automation в ETL не запускается. Нативная TLS-библиотека transport скачивается во время Docker build под root, чтобы обычному runtime-пользователю не требовалась запись в site-packages. При недоступности GitHub сборка явно падает на этом шаге; это не повод делать контейнер privileged.
