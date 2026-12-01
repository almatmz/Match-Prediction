"use client";

import type { CalibrationPoint, SeasonPrediction } from "@/lib/types";
import { featureLabel, pct } from "@/lib/presentation";
export { pct, modelNames } from "@/lib/presentation";

export const palette = ["#2563eb", "#64748b", "#0d9488", "#d97706"];

export function Pulse() {
  return <svg width="36" height="36" viewBox="0 0 36 36" aria-hidden="true"><rect width="36" height="36" rx="11" fill="#2563eb"/><path d="M6 19h7l3-9 4 17 3-8h7" fill="none" stroke="white" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round"/></svg>;
}

export function ProbabilityBar({ values, labels = false }: { values: number[]; labels?: boolean }) {
  return <div className="probabilities">
    <div className="probability-track" role="img" aria-label={`Победа хозяев ${pct(values[0])}, ничья ${pct(values[1])}, победа гостей ${pct(values[2])}`}>
      {values.map((value, i) => <span key={i} style={{ width: `${value * 100}%`, background: palette[i] }}/>)}</div>
    <div className="probability-labels">{values.map((value, i) => <div key={i}><span><i style={{ background: palette[i] }}/>{labels ? ["Хозяева", "Ничья", "Гости"][i] : ["П1", "X", "П2"][i]}</span><strong>{pct(value)}</strong></div>)}</div>
  </div>;
}

export function Plot({ labels, series, percent = false }: {
  labels: string[]; series: { name: string; values: number[]; color?: string }[]; percent?: boolean;
}) {
  const all = series.flatMap(item => item.values).filter(Number.isFinite);
  const maximum = percent ? 1 : Math.max(0.1, ...all) * 1.08;
  const x = (i: number) => 48 + i / Math.max(1, labels.length - 1) * 480;
  const y = (value: number) => 216 - value / maximum * 180;
  if (!all.length) return <p className="muted">Пока нет наблюдений.</p>;
  return <div className="plot"><svg viewBox="0 0 560 260" role="img" aria-label={series.map(item => item.name).join(", ")}>
    {[0, .25, .5, .75, 1].map(t => <g key={t}><line x1="48" x2="528" y1={y(t * maximum)} y2={y(t * maximum)} stroke="#e5eaf1"/><text x="39" y={y(t * maximum) + 4} textAnchor="end">{percent ? `${Math.round(t * 100)}%` : (t * maximum).toFixed(1)}</text></g>)}
    {series.map((item, k) => <g key={item.name}><polyline fill="none" stroke={item.color || palette[k % palette.length]} strokeWidth="2.5" strokeLinejoin="round" points={item.values.map((v, i) => `${x(i)},${y(v)}`).join(" ")}/>{item.values.map((value, i) => <circle key={i} cx={x(i)} cy={y(value)} r={labels.length > 70 ? 1.7 : 3.5} fill={item.color || palette[k % palette.length]}><title>{labels[i]} · {item.name}: {percent ? pct(value) : value.toFixed(3)}</title></circle>)}</g>)}
    {labels.map((label, i) => i % Math.max(1, Math.ceil(labels.length / 6)) === 0 ? <text key={i} x={x(i)} y="245" textAnchor="middle">{label}</text> : null)}
  </svg><div className="chart-legend">{series.map((item, i) => <span key={item.name}><i style={{ background: item.color || palette[i % palette.length] }}/>{item.name}</span>)}</div></div>;
}

export function Bars({ rows, percent = false }: { rows: { label: string; value: number; secondary?: number }[]; percent?: boolean }) {
  const maximum = percent ? 1 : Math.max(1, ...rows.flatMap(row => [row.value, row.secondary || 0]));
  return <div className="bars">{rows.map(row => <div className="bar-row" key={row.label}>
    <div><span>{row.label}</span><strong>{percent ? pct(row.value) : row.value.toFixed(Number.isInteger(row.value) ? 0 : 1)}{row.secondary !== undefined && ` / ${row.secondary.toFixed(1)}`}</strong></div>
    <div className="bar-track"><span style={{ width: `${row.value / maximum * 100}%`, background: palette[0] }}/>{row.secondary !== undefined && <span style={{ width: `${row.secondary / maximum * 100}%`, background: palette[2] }}/>}</div>
  </div>)}</div>;
}

export function Reliability({ points }: { points: Record<string, CalibrationPoint[]> }) {
  return <div className="plot"><svg viewBox="0 0 560 260" role="img" aria-label="Калибровка: прогноз и фактическая частота">
    {[0, .25, .5, .75, 1].map(value => <g key={value}><line x1="48" x2="528" y1={216 - value * 180} y2={216 - value * 180} stroke="#e5eaf1"/><text x="39" y={220 - value * 180} textAnchor="end">{Math.round(value * 100)}%</text><text x={48 + value * 480} y="245" textAnchor="middle">{Math.round(value * 100)}%</text></g>)}
    <line x1="48" y1="216" x2="528" y2="36" stroke="#94a3b8" strokeDasharray="5 5"/>
    {Object.entries(points).map(([name, bins], i) => <g key={name}><polyline fill="none" stroke={palette[i]} strokeWidth="2.5" points={bins.map(bin => `${48 + bin.mean_prediction * 480},${216 - bin.observed_frequency * 180}`).join(" ")}/>{bins.map((bin, k) => <circle key={k} cx={48 + bin.mean_prediction * 480} cy={216 - bin.observed_frequency * 180} r="4" fill={palette[i]}><title>{name}: прогноз {pct(bin.mean_prediction)}, факт {pct(bin.observed_frequency)}, матчей {bin.count}</title></circle>)}</g>)}
  </svg><div className="chart-legend">{["Хозяева", "Ничья", "Гости"].map((name, i) => <span key={name}><i style={{ background: palette[i] }}/>{name}</span>)}</div></div>;
}

export function Confusion({ values }: { values: number[][] }) {
  const maximum = Math.max(1, ...values.flat());
  return <div><p className="caption">Строки — факт, столбцы — прогноз.</p><div className="confusion-grid"><span/>{["П1", "X", "П2"].map(label => <strong key={label}>{label}</strong>)}
    {values.map((row, i) => <div className="matrix-row" key={i}><strong>{["П1", "X", "П2"][i]}</strong>{row.map((value, j) => <div className="confusion-cell" key={j} style={{ background: `rgba(37,99,235,${.05 + .83 * value / maximum})`, color: value / maximum > .55 ? "white" : "#172b4d" }}>{value}</div>)}</div>)}
  </div></div>;
}

export function ScoreMatrix({ prediction: p }: { prediction: SeasonPrediction }) {
  const maximum = Math.max(...p.score_matrix.flat());
  return <section className="panel"><div className="section-heading"><h3>Точный счёт</h3><span className="tag">Dixon–Coles</span></div>
    <p className="caption">Строки — голы хозяев, столбцы — гостей.</p>
    <div className="score-grid"><span/>{[0, 1, 2, 3, 4, 5].map(n => <span className="axis-label" key={n}>{n}</span>)}
      {p.score_matrix.map((row, home) => <div className="matrix-row" key={home}><span className="axis-label">{home}</span>{row.map((value, away) => <span className="score-cell" key={away} style={{ background: `rgba(37,99,235,${.05 + .83 * value / maximum})`, color: value / maximum > .55 ? "white" : "#172b4d" }} title={`${home}:${away} — ${pct(value)}`}>{pct(value)}</span>)}</div>)}
    </div><p className="caption">За пределами сетки: {pct(p.matrix_tail_mass)}.</p>
    <div className="market-mini"><div><span>Больше 2,5 голов</span><strong>{pct(p.markets.over_2_5)}</strong></div><div><span>Обе забьют</span><strong>{pct(p.markets.btts_yes)}</strong></div></div>
  </section>;
}

export function ShapPanel({ prediction: p }: { prediction: SeasonPrediction }) {
  const factors = p.shap_top_factors.factors;
  const maximum = Math.max(.00001, ...factors.map(item => Math.abs(item.probability_contribution)));
  return <section className="panel"><div className="section-heading"><h3>Что повлияло на прогноз</h3><span className="tag">SHAP · {({H:"П1",D:"X",A:"П2"} as Record<string,string>)[p.shap_top_factors.outcome || ""] || "—"}</span></div>
    {!factors.length && <p className="muted">Объяснение для этого архивного прогноза не сохранено.</p>}
    {factors.map(item => <div className="shap-row" key={item.feature}><div><span title={item.feature}>{featureLabel(item.feature)}</span><strong className={item.probability_contribution < 0 ? "negative" : "positive"}>{item.probability_contribution > 0 ? "+" : ""}{(item.probability_contribution * 100).toFixed(2)} п.п.</strong></div><div className="shap-track"><span style={{ width: `${Math.abs(item.probability_contribution) / maximum * 100}%`, background: item.probability_contribution >= 0 ? palette[0] : "#dc6b59" }}/></div></div>)}
    <p className="caption">Вклад части LightGBM в ансамбль. Оценка Dixon–Coles зафиксирована.</p>
    <details className="disclosure"><summary>Как читать факторы</summary><p className="caption">Плюс повышает вероятность указанного исхода, минус снижает. Это вклад в конкретный прогноз, поэтому факторы и значения различаются между матчами.</p><p className="caption">Быстрый тренд сильнее реагирует на последние игры. Плавный тренд отражает более устойчивую форму. Это разные признаки.</p></details>
  </section>;
}
