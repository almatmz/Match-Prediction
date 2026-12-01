import type { SeasonFixture } from "./types";

export const modelNames: Record<string, string> = {
  prior: "Частоты лиги", elo: "Elo", dixon_coles: "Dixon–Coles",
  lightgbm_raw: "LightGBM", lightgbm_calibrated: "LightGBM + калибровка", ensemble: "Ансамбль",
};
export const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
export const when = (value: string) => new Intl.DateTimeFormat("ru-RU", {
  day: "numeric", month: "short", hour: "2-digit", minute: "2-digit",
}).format(new Date(value));
export const clock = (value: string) => new Intl.DateTimeFormat("ru-RU", {
  hour: "2-digit", minute: "2-digit",
}).format(new Date(value));

export function probabilities(fixture: SeasonFixture, model: string): number[] | null {
  const p = fixture.prediction;
  return p ? p.component_probabilities?.[model] ?? [p.prob_home, p.prob_draw, p.prob_away] : null;
}

export function outcome(values: number[] | null): string | null {
  return values ? ["H", "D", "A"][values.indexOf(Math.max(...values))] : null;
}

export function outcomeName(key: string | null, fixture: SeasonFixture): string {
  return key === "H" ? fixture.home_team : key === "A" ? fixture.away_team : key === "D" ? "Ничья" : "Нет прогноза";
}

export function scoreboard(fixture: SeasonFixture): [number | null, number | null] {
  if (fixture.is_finished) return [fixture.fthg, fixture.ftag];
  if (fixture.match_status !== "scheduled" && fixture.live_score) return [fixture.live_score.home, fixture.live_score.away];
  return [null, null];
}

export function predictionComparison(fixture: SeasonFixture, model: string): { correct: boolean; confirmed: boolean } | null {
  const predicted = outcome(probabilities(fixture, model));
  if (!predicted) return null;
  if (fixture.is_finished && fixture.ftr) return { correct: predicted === fixture.ftr, confirmed: true };
  if (fixture.match_status !== "provisional") return null;
  const [home, away] = scoreboard(fixture);
  if (home === null || away === null) return null;
  return { correct: predicted === (home > away ? "H" : away > home ? "A" : "D"), confirmed: false };
}

export function statusLabel(fixture: SeasonFixture): string {
  if (fixture.match_status === "in_progress") {
    if (fixture.live_score?.stale) return "Счёт задерживается";
    return fixture.live_score?.minutes ? `LIVE · ${fixture.live_score.minutes}′` : "LIVE";
  }
  if (fixture.match_status === "provisional") return "Счёт подтверждается";
  if (fixture.match_status === "finished") return "Завершён";
  return clock(fixture.kickoff_utc);
}

export function featureLabel(feature: string): string {
  const side = feature.includes("_home") ? "хозяев" : feature.includes("_away") ? "гостей" : "";
  const name = feature.replace(/_home|_away|_venue/g, "").replace(/^ewma\d+_/, "");
  const labels: Record<string, string> = {
    elo: "Рейтинг", elo_diff: "Разница рейтингов", rest_days: "Отдых", rest_diff: "Разница в отдыхе",
    travel_distance_km: "Дистанция выезда", goals_for: "Атака", goals_against: "Оборона",
    fpl_xg: "Качество моментов", fpl_xa: "Создание моментов", fpl_ict: "Форма игроков",
    fpl_ict_goalkeeper: "Форма вратарей", fpl_ict_defence: "Форма защиты",
    fpl_ict_midfield: "Форма полузащиты", fpl_ict_attack: "Форма нападения",
    fpl_xgi_goalkeeper: "Участие вратарей в атаке", fpl_xgi_defence: "Атакующий вклад защиты",
    fpl_xgi_midfield: "Атакующий вклад полузащиты", fpl_xgi_attack: "Атакующий вклад нападения",
    history_count: "История матчей",
  };
  const label = labels[name] ?? (name.startsWith("goal_balance") ? "Баланс голов" :
    name.startsWith("goal_matchup") ? "Атака против обороны" : feature.replaceAll("_", " "));
  const venue = feature.includes("_venue") ? feature.includes("_home") ? " дома" : " в гостях" : "";
  const span = feature.match(/^ewma(5|10)_/)?.[1] ?? feature.match(/^goal_(?:balance|matchup)(5|10)_/)?.[1];
  const trend = span ? span === "5" ? " · быстрый тренд" : " · плавный тренд" : "";
  return `${label}${side ? ` ${side}` : ""}${venue}${trend}`;
}
