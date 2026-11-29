# Выполненные проверки — 28 ноября 2026

## Проверено успешно

- Python 3.12.10 Windows: 30 тестов общего набора, затем дополнительный сквозной training/serving тест. Отчёт общего прогона: `validation/pytest-python312.xml`.
- Linux Docker, Python3.12, PostgreSQL16: **31 тест passed** общим финальным прогоном. `validation/pytest-docker.xml`. Включает миграции обеих версий, upsert, ограничения БД, точный маппинг, отсутствие утечек из текущих/будущих матчей, одинаковые kickoff, строгие cutoff, FPL snapshots, модель DC, калибровку, SHAP-additivity и обучение → registry → promotion → forecast.
- Сквозной ML-тест использует явно синтетические данные в pytest и реальные оцениватели. Эти данные и веса не входят в рабочий продукт, не объявлены историей АПЛ и не публикуются как качество прогноза.
- `ruff check src tests scripts`, compileall.
- Оба Docker-образа собираются. Frontend проходит `npm ci`, `npm run typecheck`, `npm run build` в Node22. Production output Next.js App Router создан с Webpack.
- Runtime API работает обычным пользователем uid10001. Предустановленная native TLS library soccerdata загружается без прав root.
- PostgreSQL16 и API/Next.js подняты на выделенных QA-портах. Readiness, расписание, same-origin proxy, root frontend, отсутствие фиктивной модели/бэктеста и защита refresh проверены HTTP. Результаты: `validation/http_stack.json`.
- В реальную тестовую PostgreSQL загружены Football-Data 2014/15 и текущий 2026/27, текущая история FPL, 380 fixtures и availability snapshots 674 игроков. CLI refresh сохраняет доступные источники и статус `partial` с единственной ошибкой Understat maintenance; отсутствие модели явно отражено как `model_missing=true`.
- В браузере: реальные upcoming fixtures, поиск Arsenal, вкладки методологии/бэктеста, честные пустые состояния. Проверены ширины 390 и 1440; на мобильной ширине нет горизонтального переполнения. JavaScript console errors не обнаружены. Экран с полным реальным прогнозом вручную не проверялся: финальная модель с четырьмя источниками пока не обучена.
- Dixon–Coles отдельно сошёлся на **380 реальных матчах, 20 клубах** Football-Data 2014/15, 32 итерации. Probability sum=1, matrix+tail≈1. Это smoke-тест на реальной истории, **не независимый backtest качества**. `validation/dc_real_smoke.json`.
- Live source contracts: FD2014 — 380 матчей; FPL2016 — 23679 player-fixtures; bootstrap/fixtures — 674/380. `validation/source_contracts.json`.

## Что не заявляется как подтверждённое

Understat возвращает maintenance HTML «We will come back soon» вместо JSON. Ошибка воспроизводится с transport soccerdata и прямым HTTP. Обход/подмена данных не применялись. Загрузка полного архива Understat, полное обучение на четырёх источниках и финальный benchmark 2024/25–2025/26 **не выполнены**. Обученных production-весов в ZIP нет. Метрики-цели из задания не заявляются достигнутыми.

Бэктесту и обучению добавлены coverage gates. Исторический FPL не содержит гарантированного injury archive, а четыре источника не дают полный all-competition rest calendar или текущие live market quotes. Это ограничения исходных данных, подробно описанные в DATA_CONTRACTS/ARCHITECTURE; все группы вычислимых признаков реализованы, недоступные значения остаются missing.

Имеются deprecation warnings новых библиотек: pandas2/NumPy2.5 timedelta, поддерживаемый eval_set LightGBM и httpx backend Starlette TestClient. Проверки проходят; warnings не скрыты. Локальный Node20.16 слишком стар для текущего Tailwind4 dependency tree; проверенная среда — Node22 в Docker. Полная сборка контейнеров прошла.

## Повторить

Команды запуска/обучения/тестирования и PostgreSQL integration test без вывода пароля находятся в README. Проверки публичных источников запускать отдельно от unit-тестов: результат зависит от состояния upstream и не должен превращаться в зелёный CI при обслуживании источника.
