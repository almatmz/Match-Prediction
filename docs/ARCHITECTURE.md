# Архитектура и протокол

```mermaid
flowchart LR
  FD[Football-Data CSV] --> Raw[Raw captures + SHA256]
  US[Understat / soccerdata] --> Raw
  FH[FPL historical CSV] --> Raw
  FL[FPL bootstrap + fixtures] --> Raw
  Raw --> ETL[Validated adapters + exact team mapping]
  ETL --> DB[(PostgreSQL 16)]
  DB --> PIT[Point-in-time features]
  PIT --> LGB[Optuna + LightGBM]
  LGB --> CAL[FrozenEstimator + calibration]
  DB --> DC[Dixon-Coles daily fit]
  CAL --> BLEND[Validation-selected blend]
  DC --> BLEND
  BLEND --> Registry[Candidate / active model registry]
  Registry --> API[FastAPI + persisted forecasts]
  DB --> API
  API --> UI[Next.js App Router dashboard]
```

## Границы модулей

`src/config` — настройки Pydantic Settings, точный справочник 35 клубов и приблизительные WGS84 координаты стадионов. FPL `team` — сезонный id, `code/team_code` — стабильный источник идентичности. Исторические переезды стадионов Brentford, Tottenham, West Ham, Everton имеют интервалы действия. Координаты используются как географический proxy расстояния, а не маршрут перелёта или фактическое место нахождения команды.

`src/etl` — контракт каждого источника, retry для transport/429/5xx, immutable raw captures, NULL для отсутствующих полей, exact joins, idempotent PostgreSQL upsert. Один CLI ingest — одна транзакция. Refresh API изолирует отдельные источники savepoint-ами; частичный результат имеет статус `partial`.

`src/db` + `migrations` — SQLAlchemy 2, SQL-миграции с SHA256 и advisory lock. Базовые пять таблиц расширены `stats_available_at`, `kickoff_precision`, provenance коэффициентов, отдельной availability и состояниями pipeline. Без этих полей исходная схема не позволяет отличить честный исторический snapshot от данных, скачанных сегодня.

`src/features` — единая реализация offline/online. На входе матчи, player-fixtures, availability и cutoff; на выходе только числовые признаки. Outcomes, ids, season, текущие удары/xG и odds не попадают в X.

`src/models` — оценки вероятностей, training protocol, model artifacts, backtests, SHAP, inference. Сохранённые joblib — только локальные доверенные файлы; API не принимает загруженные модели. Проверка SHA256 защищает от повреждения, а не от злоумышленника, способного заменить и файл, и manifest.

`src/api` — GET-чтение, защищённые POST, lifespan scheduler. Один Uvicorn worker. Для горизонтального масштабирования scheduler необходимо выделить в один отдельный процесс/сервис; PostgreSQL lock уже сериализует ETL, но сам по себе не является распределённой очередью.

`frontend` — React + TypeScript + Next.js App Router + Tailwind. GET proxy с allowlist, API адрес задаётся на сервере через `API_INTERNAL_URL`. ADMIN_TOKEN не попадает в browser bundle. Статичные фиктивные прогнозы отсутствуют.

## Point-in-time семантика

Для исторического матча cutoff = kickoff. Для live cutoff = min(время расчёта, kickoff). Применяются одновременно `is_finished`, `kickoff_utc < cutoff`, `stats_available_at < cutoff`. Последнее исключает продолжающийся матч, даже если его kickoff уже прошёл.

Backfill не знает настоящего времени публикации. Для точного kickoff выбрана доступность через 3 часа; для date-only FD — начало следующей локальной даты Europe/London. Это консервативная оценка, не гарантия против очень длинной приостановки матча и не реконструкция всех исторических ревизий. Для юридически точного воспроизведения времени публикаций потребуется собственный архив с момента запуска.

EWM: observation events упорядочены по доступности, query events стоят **до** observations при равном времени. После `ewm(span=5/10, adjust=False, ignore_na=True).mean()` обязательный `.shift(1)`. Запрос не является новым сыгранным матчем и не меняет decay. General и home-only/away-only события вычисляются отдельно.

Elo: 1500, K20, HFA65, zero-sum update с log margin multiplier. Обновление только после доступного результата; рейтинги не инициализируются будущими итогами сезона.

Squad: season-scoped player id, rolling mean последних 5 наблюдаемых gameweeks; двойной тур сначала суммируется по раунду. Для доступности нужен сохранённый snapshot не старше 48 часов и строго до cutoff. Правило: `status == a OR chance >=75`. Неизвестный статус не означает здорового игрока. При неполном покрытии availability агрегаты available-strength/loss остаются missing. Базовые rolling xGI/ICT сохраняются отдельно. Игрок с новым сезонным id не получает историю другого игрока.

## Хронологические блоки benchmark

| Назначение              | Данные                             |
| ----------------------- | ---------------------------------- |
| Train LightGBM          | 2014/15–2022/23                    |
| Optuna + early stopping | 2023/24, kickoff до 01.12.2023 UTC |
| Калибровка              | 01.12.2023–29.02.2024 UTC          |
| Выбор веса DC/LGBM      | с 01.03.2024 до конца 2023/24      |
| Финальный Test          | 2024/25–2025/26                    |

Все validation-блоки непересекающиеся. `FrozenEstimator` не позволяет калибратору переобучить base classifier на validation. Sigmoid — default из-за ограниченного размера сезонного блока. Isotonic доступен явно, но по этим же данным нельзя подбирать метод после просмотра Test и называть Test независимым.

LightGBM, калибратор, набор признаков и blend weight фиксируются до Test. Dixon–Coles переоценивается ежедневно в 00:00 UTC на доступных к этому времени результатах, с заранее фиксированным decay. Это **prequential** бэктест: уже сыгранные тестовые матчи разрешены в истории для следующих прогнозов, тестовые метки не используются для выбора гиперпараметров. Serving использует тот же daily schedule.

Live-профиль явно отдельный: последний полностью завершённый сезон — validation, предшествующие — train. Его метрики нельзя выдавать за фиксированный holdout, который он уже видел.

## Вероятности и объяснения

Dixon–Coles: log-linear attack/defence, sum(attack)=0, home intercept, time decay, регуляризация. SciPy L-BFGS-B; failure оптимизатора вызывает ошибку. Параметр rho преобразуется в интервал, который гарантирует положительные low-score corrections для всех пар обученных клубов.

Unseen team: нулевая центрированная атака и средняя защита лиги. Это явный prior для повышения команды, а не скрытая подгонка по её будущим играм.

Полные рынки вычисляются на Poisson support с хвостом < примерно 1e-12. `score_matrix` — **ненормированный** блок 0..5 × 0..5; `matrix_tail_mass` = 1 − sum(block). Ни один гол свыше 5 не исчезает из 1X2/тоталов/BTTS. Итоговые 1X2 ансамбля не обязаны совпадать с суммами матрицы DC.

Для multiclass LightGBM `shap.TreeExplainer` выдаёт raw-score attribution. API сохраняет `tree_raw_contribution` именно в этих единицах. Дополнительный `PermutationExplainer` применяет SHAP к функции calibrated.predict_proba; его вклад умножается на вес LGBM в ансамбле. Dixon–Coles при этом фиксирован. Top-6 + aggregate остальных + baseline восстанавливают финальную вероятность; residual виден в API. Это объяснение LGBM-компонента в ансамбле, а не утверждение о причинности или SHAP полного DC-механизма.

## Метрики

Class order всегда H, D, A = 0,1,2. Brier — сумма квадратов по трём классам, диапазон 0..2, без деления на 3. Reliability bins содержат counts, пустые bins не рисуются. Из no-margin рынка не делается feature: он используется только как benchmark. Сравнение проводится на **одинаковом** subset с валидными и надёжными Pinnacle closing triplets; coverage отражена в JSON.

## Не выполненные источниками предпосылки

Точный отдых во всех официальных турнирах, исторические injury snapshots и доступные на текущий момент bookmaker quotes не восстанавливаются из четырёх заданных feeds. Текущая реализация честно вычисляет EPL-rest proxy, базовую историческую силу состава и реальные forward availability snapshots. Для полного расширенного продукта нужны соответствующие архивы/дополнительные feeds и отдельная проверка их point-in-time качества.
