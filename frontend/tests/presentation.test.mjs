import assert from "node:assert/strict";
import test from "node:test";
import { featureLabel, predictionComparison, scoreboard, statusLabel } from "../lib/presentation.ts";

function fixture(overrides = {}) {
  return {
    is_finished: false, match_status: "scheduled", fthg: null, ftag: null, ftr: null,
    live_score: null,
    prediction: { prob_home: .6, prob_draw: .25, prob_away: .15,
      component_probabilities: { dixon_coles: [.2, .5, .3] } },
    ...overrides,
  };
}

test("a live lead is never displayed as a correct final forecast", () => {
  const game = fixture({ match_status: "in_progress", live_score: { home: 2, away: 0 } });
  assert.deepEqual(scoreboard(game), [2, 0]);
  assert.equal(predictionComparison(game, "ensemble"), null);
});

test("full-time observations have a clearly preliminary comparison", () => {
  const game = fixture({ match_status: "provisional", live_score: { home: 2, away: 0 } });
  assert.deepEqual(predictionComparison(game, "ensemble"), { correct: true, confirmed: false });
  game.live_score.away = 2;
  assert.deepEqual(predictionComparison(game, "ensemble"), { correct: false, confirmed: false });
  assert.deepEqual(predictionComparison(game, "dixon_coles"), { correct: true, confirmed: false });
  assert.equal(statusLabel(game), "Счёт подтверждается");
  game.live_score.home = null;
  assert.equal(predictionComparison(game, "ensemble"), null);
});

test("confirmed results take priority over an outdated live observation", () => {
  const game = fixture({ is_finished: true, match_status: "finished", fthg: 2, ftag: 2, ftr: "D",
    live_score: { home: 2, away: 0 } });
  assert.deepEqual(scoreboard(game), [2, 2]);
  assert.deepEqual(predictionComparison(game, "ensemble"), { correct: false, confirmed: true });
  assert.deepEqual(predictionComparison(game, "dixon_coles"), { correct: true, confirmed: true });
  game.prediction = null;
  assert.equal(predictionComparison(game, "ensemble"), null);
});

test("SHAP labels distinguish smoothing periods and home/away contexts", () => {
  assert.notEqual(featureLabel("ewma5_goals_for_home_venue"), featureLabel("ewma10_goals_for_home_venue"));
  assert.match(featureLabel("ewma5_goals_for_home_venue"), /дома/);
  assert.match(featureLabel("ewma5_goals_for_away_venue"), /в гостях/);
  assert.notEqual(featureLabel("goal_balance5_home"), featureLabel("goal_balance10_home"));
});
