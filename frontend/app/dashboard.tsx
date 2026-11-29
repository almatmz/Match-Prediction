"use client";

import { useState } from "react";
import { clock } from "@/lib/presentation";
import { useDashboard, type Scope, type View } from "@/lib/use-dashboard";
import { DataView, ModelView, Quality } from "./analytics";
import { Icon } from "./icons";
import { Matches } from "./matches";
import { Pulse } from "./visuals";

const navigation: { id: View; icon: string; label: string; description: string }[] = [
  { id: "fixtures", icon: "ball", label: "Матчи", description: "Прогнозы на два ближайших тура" },
  { id: "evaluation", icon: "chart", label: "Качество модели", description: "Как прогнозы совпадают с результатами" },
  { id: "eda", icon: "data", label: "Данные", description: "Что происходит в Премьер-лиге" },
  { id: "method", icon: "info", label: "О модели", description: "Источники, обучение и эксперименты" },
];

export default function Dashboard() {
  const [season, setSeason] = useState("2026-27");
  const [view, setView] = useState<View>("fixtures");
  const [scope, setScope] = useState<Scope>("upcoming");
  const state = useDashboard(season, scope, view);
  const current = navigation.find(item => item.id === view)!;
  const error = view === "fixtures" ? state.error : state.analyticsError;
  return <div className="app-shell"><a className="skip-link" href="#main-content">Перейти к содержимому</a><aside className="sidebar">
    <a className="brand" href="/" aria-label="PitchPulse, главная"><Pulse/><span>PitchPulse<small>Футбол в вероятностях</small></span></a>
    <nav aria-label="Основная навигация">{navigation.map(item => <button key={item.id} className={`nav-item ${view === item.id ? "active" : ""}`} aria-current={view === item.id ? "page" : undefined} onClick={() => setView(item.id)}><Icon name={item.icon}/><span>{item.id === "evaluation" ? "Качество" : item.label}</span></button>)}</nav>
    <div className="sidebar-bottom"><span className="league-mark">PL</span><div>Premier League<small>Сезон {season.replace("-", "/")}</small></div></div>
  </aside><div className="main-shell"><header className="topbar"><span className="league-label">Англия <span>/</span> Премьер-лига</span><div className="topbar-actions"><span className={`sync-status ${error ? "has-error" : ""}`}><span/>{error ? "Нет обновлений" : "Автообновление"}</span><button className="icon-button" onClick={state.refresh} disabled={state.loading} aria-label="Обновить данные" title="Обновить данные"><Icon name="refresh"/></button></div></header>
    <main id="main-content" className="content"><div className="page-heading"><div><h1>{current.label}</h1><p>{view === "fixtures" && scope === "results" ? "Сохранённые прогнозы и фактические результаты" : current.description}</p></div><label className="season-control"><span className="sr-only">Сезон</span><select value={season} onChange={event => { setSeason(event.target.value); setScope(event.target.value === "2025-26" ? "results" : "upcoming"); }}><option value="2026-27">2026/27</option><option value="2025-26">2025/26 · Test</option></select></label></div>
      {error && <div className="error-banner" role="alert"><span>{error}{state.data && view === "fixtures" ? " Показаны последние полученные данные." : ""}</span><button onClick={state.refresh}>Повторить</button></div>}
      {view === "fixtures" ? <Matches data={state.data} loading={state.loading} scope={scope} setScope={setScope} season={season}/> : state.analyticsLoading && !state.evaluation && !state.eda ? <div className="empty-state"><div className="loading-ring"/><h3>Загружаем аналитику</h3></div> : view === "evaluation" ? state.evaluation ? <Quality report={state.evaluation} test={state.test} model={state.model} audit={state.audit} archive={state.archive}/> : <div className="empty-state"><h3>Отчёт пока не готов</h3><p>Он появится после расчёта оценки активной модели.</p><button className="button" onClick={state.refresh}>Проверить ещё раз</button></div> : view === "eda" ? state.eda ? <DataView data={state.eda}/> : <div className="empty-state"><h3>Статистика пока недоступна</h3><button className="button" onClick={state.refresh}>Повторить</button></div> : <ModelView model={state.model}/>}
      <footer><span>PitchPulse · Premier League</span><span>{state.updated ? `Обновлено ${clock(state.updated)}` : "Ожидаем данные"}{view === "fixtures" && " · каждые 30 с"}</span></footer>
    </main></div></div>;
}
