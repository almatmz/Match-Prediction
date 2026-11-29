import type { DrawAudit, Evaluation } from "@/lib/types";
import { pct } from "./charts";

export function DrawPanel({ evaluation, audit }: { evaluation: Evaluation; audit: DrawAudit | null }) {
  const draws = evaluation.selected.draw;
  if (!draws) return null;
  return <section className="panel draw-panel">
    <div className="section-heading"><h3>Ничьи: вероятность и выбор исхода</h3><span className="subtle-tag">Класс X</span></div>
    <div className="insight-grid">
      <div><span>Реальные ничьи</span><strong>{draws.actual} / {evaluation.n}</strong><p>Частота {pct(draws.observed_rate)}</p></div>
      <div><span>Средняя вероятность X</span><strong>{pct(draws.mean_probability)}</strong><p>Вероятность учитывается во всех матчах</p></div>
      <div><span>X выбран первым</span><strong>{draws.predicted}</strong><p>Угадано ничьих: {draws.true_positive} · Recall {pct(draws.recall)}</p></div>
    </div>
    <p className="note">Подпись в таблице выбирает максимум из 1 / X / 2. Вероятность ничьей 28% может быть существенной, даже когда 1 = 40% и 2 = 32%. Близкая средняя частота не доказывает точность отдельных прогнозов.</p>
    {audit && <details><summary>Проверка отдельной коррекции вероятности X</summary>
      <p className="note">Коэффициент оценён на декабре–феврале 2024/25, проверен на марте–мае 2024/25. Тестовые сезоны не использовались для выбора.</p>
      <div className="table-wrap"><table><thead><tr><th>Validation</th><th>Log Loss</th><th>Brier</th></tr></thead><tbody>
        <tr><td>Исходная модель</td><td>{audit.baseline.log_loss.toFixed(4)}</td><td>{audit.baseline.brier_score.toFixed(4)}</td></tr>
        <tr><td>Коррекция X</td><td>{audit.candidate.log_loss.toFixed(4)}</td><td>{audit.candidate.brier_score.toFixed(4)}</td></tr>
      </tbody></table></div>
      <p className="note">{audit.accepted ? "Коррекция прошла критерий сравнения и требует отдельной версии модели." : "Коррекция отклонена: качество вероятностей ухудшилось. Рабочая модель сохранена; искусственного повышения X нет."}</p>
    </details>}
  </section>;
}
