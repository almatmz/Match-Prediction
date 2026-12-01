"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import type { SeasonData, SeasonFixture } from "@/lib/types";
import type { Scope } from "@/lib/use-dashboard";
import { modelNames, outcome, outcomeName, pct, predictionComparison, probabilities, scoreboard, statusLabel, when } from "@/lib/presentation";
import { Icon } from "./icons";
import { ProbabilityBar, ScoreMatrix, ShapPanel } from "./visuals";

function TeamMark({ name }: { name: string }) {
  return <span className="team-mark" aria-hidden="true">{name.split(" ").map(word => word[0]).join("").slice(0, 3).toUpperCase()}</span>;
}

function ResultBadge({ comparison }: { comparison: ReturnType<typeof predictionComparison> }) {
  if (!comparison) return null;
  return <span className={`result-badge ${comparison.correct ? "hit" : "miss"}`} title={comparison.confirmed ? "Сравнение прогноза П1 / X / П2 с подтверждённым результатом" : "Предварительное сравнение: FPL ещё подтверждает итоговый счёт"}>
    {!comparison.confirmed && "Предв. "}{comparison.correct ? "Совпало" : "Не совпало"}
  </span>;
}

function MatchCard({ fixture: f, model, onOpen }: { fixture: SeasonFixture; model: string; onOpen: () => void }) {
  const p = probabilities(f, model);
  const scores = scoreboard(f);
  const winner = outcome(p);
  const comparison = predictionComparison(f, model);
  return <article className={`match-card ${f.match_status === "in_progress" ? "is-live" : ""}`}>
    <button className="card-hitarea" onClick={onOpen} aria-haspopup="dialog" aria-label={`Прогноз: ${f.home_team} — ${f.away_team}`}><span className="sr-only">Открыть прогноз</span></button>
    <div className="match-card-meta"><time dateTime={f.kickoff_utc}>{when(f.kickoff_utc)}</time><span className={`status-badge ${f.match_status === "in_progress" && !f.live_score?.stale ? "live" : ""}`}>{f.match_status === "scheduled" ? "Скоро" : statusLabel(f)}</span></div>
    <div className="team-line"><TeamMark name={f.home_team}/><strong>{f.home_team}</strong><b>{scores[0] ?? "—"}</b></div>
    <div className="team-line"><TeamMark name={f.away_team}/><strong>{f.away_team}</strong><b>{scores[1] ?? "—"}</b></div>
    {p ? <ProbabilityBar values={p}/> : <p className="caption">Прогноз пока не рассчитан.</p>}
    <div className="match-card-footer"><span>{p ? <><span className="muted">Фаворит</span> {outcomeName(winner, f)}</> : "Ожидаем расчёт"}</span>
      {comparison ? <ResultBadge comparison={comparison}/> : <span className="card-detail-hint">Подробнее</span>}
    </div>
  </article>;
}

function MatchDialog({ fixture, model, onClose }: { fixture: SeasonFixture | null; model: string; onClose: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (fixture && !dialog.open) dialog.showModal();
    if (!fixture && dialog.open) dialog.close();
    return () => { if (dialog.open) dialog.close(); };
  }, [fixture?.id]);
  const p = fixture?.prediction;
  const values = fixture ? probabilities(fixture, model) : null;
  const scores = fixture ? scoreboard(fixture) : [null, null];
  return <dialog ref={ref} className="match-dialog" aria-labelledby="match-dialog-title" onCancel={onClose} onClick={event => {
    if (event.target !== event.currentTarget) return;
    const rect = event.currentTarget.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) onClose();
  }}>
    {fixture && <><header className="dialog-header"><div><p className="caption">Тур {fixture.gameweek} · {when(fixture.kickoff_utc)}</p><h2 id="match-dialog-title">{fixture.home_team}<span>vs {fixture.away_team}</span></h2></div><button className="icon-button" onClick={onClose} aria-label="Закрыть подробности"><Icon name="close"/></button></header>
      <div className="dialog-content"><div className="dialog-score"><span className={`status-badge ${fixture.match_status === "in_progress" ? "live" : ""}`}>{statusLabel(fixture)}</span>{scores[0] !== null && scores[1] !== null && <strong>{scores.join(" : ")}</strong>}</div>
        <ResultBadge comparison={predictionComparison(fixture, model)}/>
        {fixture.match_status === "provisional" && <p className="caption">Матч завершён. FPL ещё подтверждает счёт; сравнение предварительное.</p>}
        {values && p ? <><section className="panel prediction-summary"><h3>Вероятности исходов</h3><ProbabilityBar values={values} labels/>
          <div className="insight-grid"><div><span>Наибольшая вероятность</span><strong>{outcomeName(outcome(values), fixture)}</strong><small>{pct(Math.max(...values))}</small></div><div><span>Ожидаемые голы</span><strong>{p.lambda_home.toFixed(2)} : {p.lambda_away.toFixed(2)}</strong><small>Dixon–Coles</small></div></div>
        </section><ScoreMatrix prediction={p}/>{model === "ensemble" ? <ShapPanel prediction={p}/> : <details className="disclosure"><summary>Объяснение ансамбля · SHAP</summary><ShapPanel prediction={p}/></details>}
        <details className="disclosure"><summary>О прогнозе и данных</summary><dl className="metadata-list"><dt>Модель</dt><dd>{modelNames[model] || model}</dd><dt>Данные доступны до</dt><dd>{when(p.as_of)}</dd><dt>Рассчитан</dt><dd>{when(p.created_at)}</dd><dt>Версия</dt><dd><code>{p.model_version}</code></dd></dl>
          <p className="caption">{fixture.prediction_status === "retrospective" ? "Рассчитан после начала матча по данным, доступным до его начала. Прогноз не был сохранён заранее." : "Прогноз сохранён до начала матча. Текущий счёт не меняет его вероятности."}</p>
          {fixture.live_score && <p className="caption">Счёт FPL: наблюдение {when(fixture.live_score.observed_at)}{fixture.live_score.stale ? ", данные устарели" : ""}. Источник может задерживаться.</p>}
          <p className="caption">Матрица счёта — Dixon–Coles; итоговые 1X2 — выбранная модель. Их вероятности могут различаться.</p>
        </details></> : <div className="empty-state"><h3>Прогноз ещё не готов</h3><p>Он появится после следующего расчёта модели.</p></div>}
      </div></>}
  </dialog>;
}

export function Matches({ data, loading, scope, setScope, season }: {
  data: SeasonData | null; loading: boolean; scope: Scope; setScope: (scope: Scope) => void; season: string;
}) {
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("all");
  const [week, setWeek] = useState("all");
  const [choice, setChoice] = useState("selected");
  const [selected, setSelected] = useState<number | null>(null);
  const [page, setPage] = useState(0);
  const model = choice === "selected" ? data?.champion || "ensemble" : choice;
  useEffect(() => { setPage(0); setWeek("all"); setStatus("all"); setSelected(null); }, [scope, season]);
  useEffect(() => { setPage(0); }, [query, status, week]);
  useEffect(() => { if (data && week !== "all" && !data.fixtures.some(f => String(f.gameweek) === week)) setWeek("all"); }, [data, week]);
  const filtered = useMemo(() => (data?.fixtures || []).filter(f => {
    const correct = predictionComparison(f, model)?.correct ?? null;
    return `${f.home_team} ${f.away_team}`.toLowerCase().includes(query.toLowerCase()) &&
      (week === "all" || String(f.gameweek) === week) &&
      (status === "all" || status === "live" && f.match_status === "in_progress" || status === "scheduled" && f.match_status === "scheduled" || status === "correct" && correct === true || status === "wrong" && correct === false);
  }), [data, query, status, week, model]);
  const pageSize = scope === "upcoming" ? Math.max(1, filtered.length) : 12;
  const pages = Math.max(1, Math.ceil(filtered.length / pageSize));
  useEffect(() => { setPage(p => Math.min(p, pages - 1)); }, [pages]);
  const visible = filtered.slice(page * pageSize, (page + 1) * pageSize);
  const groups = [...new Set(visible.map(f => f.gameweek))];
  const weeks = [...new Set((data?.fixtures || []).map(f => f.gameweek).filter(w => w !== null))];
  const current = data?.fixtures.find(f => f.id === selected) ?? null;
  const live = data?.fixtures.filter(f => f.match_status === "in_progress").length || 0;
  return <>
    <div className="match-toolbar"><div className="segmented" role="group" aria-label="Список матчей"><button aria-pressed={scope === "upcoming"} onClick={() => setScope("upcoming")}>Ближайшие 2 тура</button><button aria-pressed={scope === "results"} onClick={() => setScope("results")}>Результаты</button></div>
      <label className="search"><Icon name="search" size={18}/><input type="search" aria-label="Поиск команды" placeholder="Найти команду" value={query} onChange={event => setQuery(event.target.value)}/></label>
    </div>
    <div className="list-meta"><span>{filtered.length} матчей{live > 0 && <> · <b className="live-text">{live} LIVE</b></>}</span><details className="filter-disclosure"><summary>Фильтры</summary><div className="filter-popover">
      <label>Статус<select value={status} onChange={e => setStatus(e.target.value)}><option value="all">Все матчи</option><option value="live">LIVE</option><option value="scheduled">Будущие</option><option value="correct">Совпавшие прогнозы</option><option value="wrong">Ошибки</option></select></label>
      <label>Тур<select value={week} onChange={e => setWeek(e.target.value)}><option value="all">Все в списке</option>{weeks.map(w => <option key={w} value={String(w)}>Тур {w}</option>)}</select></label>
      <label>Модель<select value={choice} onChange={e => setChoice(e.target.value)}><option value="selected">Выбранная модель</option>{Object.entries(modelNames).map(([key, label]) => <option value={key} key={key}>{label}</option>)}</select></label>
    </div></details></div>
    {loading && !data ? <div className="match-grid" aria-label="Загрузка матчей">{[0, 1, 2, 3].map(i => <div className="skeleton-card" key={i}><span/><span/><span/></div>)}</div> : !filtered.length ? <div className="empty-state"><Icon name="ball" size={36}/><h3>{query || status !== "all" || week !== "all" ? "Матчи не найдены" : scope === "upcoming" ? "Ближайших матчей пока нет" : "Результаты ещё не появились"}</h3><p>{query || status !== "all" || week !== "all" ? "Попробуйте другую команду или сбросьте фильтры." : "Список обновится автоматически."}</p>{(query || status !== "all" || week !== "all") && <button className="button" onClick={() => { setQuery(""); setStatus("all"); setWeek("all"); }}>Сбросить фильтры</button>}</div> : groups.map(group => <section className="round-section" key={group ?? "unknown"}><div className="round-heading"><h2>{group ? `Тур ${group}` : "Матчи"}</h2><span>{visible.filter(f => f.gameweek === group).length} матчей</span></div><div className="match-grid">{visible.filter(f => f.gameweek === group).map(f => <MatchCard key={f.id} fixture={f} model={model} onOpen={() => setSelected(f.id)}/>)}</div></section>)}
    {pages > 1 && <div className="pagination"><span>Страница {page + 1} из {pages}</span><div><button className="button" disabled={page === 0} onClick={() => setPage(p => p - 1)}>Назад</button><button className="button" disabled={page >= pages - 1} onClick={() => setPage(p => p + 1)}>Далее</button></div></div>}
    <div className="match-footnote"><span>П1 — хозяева · X — ничья · П2 — гости</span><a href={`/api/analytics/predictions.csv?season=${season}`}><Icon name="download" size={16}/> CSV сезона</a></div>
    <MatchDialog fixture={current} model={model} onClose={() => setSelected(null)}/>
  </>;
}
