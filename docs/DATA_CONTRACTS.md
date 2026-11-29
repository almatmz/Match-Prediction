# Контракты источников

Обновление 29.11.2026: текущий счёт FPL хранится отдельно в `fixture_live_states`. Проверенные поля `started`, `finished`, `finished_provisional`, `minutes`, `team_h_score`, `team_a_score` используются только для табло. Предварительное завершение не делает результат обучающим. Сезон входит в ключ соединения: ежегодно переиспользуемые FPL fixture id не связываются с прошлогодними матчами. Подробности — [SEASON_2026.md](SEASON_2026.md).

Проверены 28.11.2026. Неизвестные команды/несовместимые схемы вызывают ошибку, а не fuzzy-join или подстановку значений.

## Football-Data

Шаблон: `https://www.football-data.co.uk/mmz4281/{YY1}{YY2}/E0.csv`.

Обязательны Date/HomeTeam/AwayTeam/FTHG/FTAG/FTR. В 2014/15 **нет Time**. Даты day-first и двух-/четырёхзначные годы поддерживаются. Time в файлах Англии трактуется как Europe/London с DST, затем UTC. Отсутствующий kickoff — техническое начало локальной даты с `kickoff_precision=date`, не выдуманный точный kickoff.

HS/AS/HST/AST опциональны. Остальные исходные колонки, включая карточки/угловые, остаются в raw CSV; они не добавляются в базовую SQL-схему или X без отдельной feature version. Завершённые результаты проверяются на согласованность с FTR.

Коэффициенты берутся **полным триплетом одного источника**: PSCH/PSCD/PSCA → B365CH/B365CD/B365CA → B365H/B365D/B365A. У каждого есть `odds_source`. Последний — pre-closing, не masqueraded closing. Источник предупреждает о систематически устаревших Pinnacle odds с 23.07.2025; такие строки исключены из reliable market benchmark.

Первичные описания: [Football-Data notes](https://football-data.co.uk/notes.txt), [publisher data notes and Pinnacle warning](https://football-data.co.uk/data).

## Understat / soccerdata

Вызывается `sd.Understat(leagues='ENG-Premier League', seasons='2014/2015').read_team_match_stats()`. Результат — широкая таблица, не исходные JSON-объекты `ppda.att/def`.

| soccerdata | PostgreSQL |
|---|---|
| season_id | season из года |
| home_team / away_team | exact normalized team id |
| home_xg / away_xg | home_xg / away_xg |
| home_np_xg / away_np_xg | home_npxg / away_npxg |
| home_ppda / away_ppda | home_ppda / away_ppda |
| home_deep_completions / away_deep_completions | home_deep / away_deep |

`xGA` матча — `xG` соперника; npxGA аналогично. Наивный date Understat используется только для контроля даты при связывании по сезону и паре команд. Его недокументированная timezone не переопределяет точное FD/FPL kickoff.

При подготовке getStatData и league URLs возвращали HTML с «We will come back soon». Адаптер делает предварительную проверку HTTP200/JSON и поднимает SourceUnavailableError. Он не обходит обслуживание, не создаёт синтетические xG и не считает это успешной загрузкой. Для offline backfill есть импорт верифицированного wide CSV экспорта soccerdata. После восстановления upstream повторите contract-check.

Первичные описания: [soccerdata Understat notebook](https://soccerdata.readthedocs.io/en/latest/datasources/Understat.html), [source implementation](https://github.com/probberechts/soccerdata/blob/master/soccerdata/understat.py).

## Исторический FPL

`data/{season}/gws/merged_gw.csv` + `players_raw.csv` репозитория vaastav. `element` — id игрока в match history; `id` в старом merged CSV имеет другое назначение, не используется как player key. `fixture` обязателен: один gameweek может содержать два матча.

Реальный заголовок 2016/17 не имеет expected_goals/expected_assists, status/chance, position/team. Позиция из `players_raw.element_type`; соответствие **сезонного team id → стабильный club code** из `players_raw.team/team_code`. Конечная команда игрока из players_raw **не** переносится на всю историю. Исторический клуб определяется по opponent_team, was_home и реальному матчу на эту дату. Это защищает от трансферов и утечки конечной команды сезона.

Ожидаемые голы и передачи берутся только из expected_goals/expected_assists при наличии, иначе NULL. Goals/assists не служат заменой xG/xA. Статусы из конечного `players_raw` не используются для прошедших матчей. `recorded_at` — фактическое время скачивания, не поддельный предматчевый snapshot. `stats_available_at` — отдельно описанная консервативная ретроспективная доступность сыгранного матча.

Player id всегда хранится вместе с season. Объединение двойного тура — по fixture, а rolling затем по gameweek.

Первичные примеры: [2016/17 merged history](https://github.com/vaastav/Fantasy-Premier-League/blob/master/data/2016-17/gws/merged_gw.csv), [2023/24 GW1](https://github.com/vaastav/Fantasy-Premier-League/blob/master/data/2023-24/gws/gw1.csv), [repository](https://github.com/vaastav/Fantasy-Premier-League).

## Актуальный FPL

[bootstrap-static](https://fantasy.premierleague.com/api/bootstrap-static/) даёт teams/elements/events. Код проверяет стабильный `teams.code`, нормализует `elements.team`, сохраняет только настоящие status/chance snapshots с временем получения. Кумулятивные season totals bootstrap не объявляются rolling per-match xGI. Для rolling нужен historical merged_gw текущего сезона; лаг GitHub остаётся ограничением свежести. Эту задержку нельзя устранить snapshot-ом season totals без корректного разностного учёта.

[fixtures](https://fantasy.premierleague.com/api/fixtures/) даёт id/event/kickoff_time/team_h/team_a/finished и scores. Матчи с `kickoff_time=null` остаются в raw payload, в таблицу с обязательным timestamp пока не входят. FPL finished/result проверяются отдельно. Gameweek не восстанавливается искусственно делением порядкового номера матча на 10.

На дату подготовки в актуальном составе 2026/27 есть Coventry City (stable FPL code9), добавленный в registry. Появление нового клуба требует точной записи в mapping и проверки кодов; неизвестный клуб не связывается с «похожим» названием.

## Общие ограничения

Raw captures содержат URL, observation timestamp, SHA256 и размер. Само наличие raw-файла не означает успешную нормализацию. Ретроспективные выгрузки не дают архив исторических исправлений поставщика. Источники не дают полного календаря кубков/Европы или гарантированного текущего market price; эти возможности явно недоступны без дополнительной записи данных.
