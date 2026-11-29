"""Independent Poisson goal rates with Dixon–Coles low-score dependence.

This is the original Dixon–Coles construction, not the separate shared-latent
component bivariate Poisson model. The distinction matters for score tails.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import poisson


def tau(hg: np.ndarray, ag: np.ndarray, home: np.ndarray, away: np.ndarray, rho: float) -> np.ndarray:
    """Dixon–Coles adjustment for 0:0, 0:1, 1:0 and 1:1 only."""
    return np.select(
        [(hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)],
        [1 - home * away * rho, 1 + home * rho, 1 + away * rho, np.full_like(home, 1 - rho)],
        default=1.0,
    )


@dataclass
class GoalForecast:
    """6x6 is the unconditioned 0..5 block; remaining mass is explicitly exposed."""

    lambda_home: float
    lambda_away: float
    probabilities: list[float]
    score_matrix: list[list[float]]
    matrix_tail_mass: float
    markets: dict[str, float]


class DixonColes:
    """Time-decayed maximum likelihood, identified attacks and bounded valid rho."""

    def __init__(self, decay: float = 0.0019, regularization: float = 0.1) -> None:
        self.decay = decay
        self.regularization = regularization
        self.teams: dict[int, int] = {}

    def _unpack(self, parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        n = len(self.teams)
        attack = np.r_[parameters[: n - 1], -parameters[: n - 1].sum()]
        defence = parameters[n - 1 : 2 * n - 1]
        home_advantage = parameters[-2]
        # Guarantee positivity for every possible fitted-team pair, not just observed score cells.
        max_h = np.exp(attack.max() + defence.max() + home_advantage)
        max_a = np.exp(attack.max() + defence.max())
        raw = np.tanh(parameters[-1])
        bound = min(1.0, 1 / (max_h * max_a)) if raw >= 0 else min(1 / max_h, 1 / max_a)
        rho = float(raw * 0.99 * bound)
        return attack, defence, float(home_advantage), rho

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp) -> "DixonColes":
        """Fit strictly to completed matches available before the supplied time."""
        eligible = matches[
            matches.is_finished & (matches.kickoff_utc < as_of) & (matches.stats_available_at < as_of)
        ].copy()
        if len(eligible) < 20:
            raise ValueError("Dixon-Coles needs at least 20 prior completed matches")
        previous_teams = self.teams.copy()
        self.teams = {
            int(team): i
            for i, team in enumerate(sorted(set(eligible.home_team_id) | set(eligible.away_team_id)))
        }
        n = len(self.teams)
        h = eligible.home_team_id.map(self.teams).to_numpy(int)
        a = eligible.away_team_id.map(self.teams).to_numpy(int)
        hg, ag = eligible.fthg.to_numpy(float), eligible.ftag.to_numpy(float)
        age = (as_of - eligible.kickoff_utc).dt.total_seconds().to_numpy() / 86400
        weights = np.exp(-self.decay * age)
        initial = np.zeros(2 * n + 1)
        initial[n - 1 : 2 * n - 1] = np.log(max(0.2, np.average(ag, weights=weights)))
        initial[-2] = np.log(
            max(0.3, np.average(hg, weights=weights)) / max(0.3, np.average(ag, weights=weights))
        )
        initial[-1] = -0.1
        if previous_teams == self.teams and hasattr(self, "parameters_"):
            initial = self.parameters_.copy()

        def objective(p: np.ndarray) -> float:
            attack, defence, gamma, rho = self._unpack(p)
            lh, la = np.exp(attack[h] + defence[a] + gamma), np.exp(attack[a] + defence[h])
            adjustment = tau(hg, ag, lh, la, rho)
            if np.any(adjustment <= 0) or not np.isfinite(lh + la).all():
                return 1e20
            logp = (
                hg * np.log(lh)
                - lh
                - gammaln(hg + 1)
                + ag * np.log(la)
                - la
                - gammaln(ag + 1)
                + np.log(adjustment)
            )
            penalty = self.regularization * (
                np.square(attack).sum() + np.square(defence - defence.mean()).sum()
            )
            return float(-np.dot(weights, logp) + penalty)

        solution = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=[(-1.5, 1.5)] * (n - 1) + [(-1.7, 1.7)] * n + [(-0.8, 0.8), (-3, 3)],
            options={"maxiter": 1200, "maxfun": 150000, "ftol": 1e-9},
        )
        if not solution.success or not np.isfinite(solution.fun):
            raise RuntimeError(f"Dixon-Coles optimizer failed: {solution.message}")
        self.attack, self.defence, self.gamma, self.rho = self._unpack(solution.x)
        self.parameters_ = solution.x.copy()
        self.fitted_as_of = as_of.isoformat()
        self.n_matches = len(eligible)
        self.optimizer = {
            "success": bool(solution.success),
            "iterations": int(solution.nit),
            "objective": float(solution.fun),
        }
        return self

    def rates(self, home: int, away: int) -> tuple[float, float]:
        """Unseen clubs receive league-centred attack and mean defence priors."""

        def strength(team: int) -> tuple[float, float]:
            index = self.teams.get(int(team))
            return (
                (0.0, float(self.defence.mean()))
                if index is None
                else (self.attack[index], self.defence[index])
            )

        ha, hd = strength(home)
        aa, ad = strength(away)
        return float(np.exp(ha + ad + self.gamma)), float(np.exp(aa + hd))

    def predict(self, home: int, away: int) -> GoalForecast:
        """Compute markets from a near-complete support, retain honest 6x6 tail mass."""
        lh, la = self.rates(home, away)
        bound = int(max(10, poisson.ppf(1 - 1e-12, max(lh, la))))
        goals = np.arange(bound + 1)
        matrix = poisson.pmf(goals, lh)[:, None] * poisson.pmf(goals, la)[None, :]
        for hg in (0, 1):
            for ag in (0, 1):
                correction = tau(np.array([hg]), np.array([ag]), np.array([lh]), np.array([la]), self.rho)[0]
                if correction <= 0:
                    raise RuntimeError("Invalid Dixon-Coles correction for unseen team prior")
                matrix[hg, ag] *= correction
        probabilities = np.array([np.tril(matrix, -1).sum(), np.trace(matrix), np.triu(matrix, 1).sum()])
        probabilities /= probabilities.sum()
        total = goals[:, None] + goals[None, :]
        over = float(matrix[total > 2].sum())
        btts = float(matrix[1:, 1:].sum())
        block = matrix[:6, :6]
        return GoalForecast(
            lh,
            la,
            probabilities.tolist(),
            block.tolist(),
            float(1 - block.sum()),
            {"over_2_5": over, "under_2_5": 1 - over, "btts_yes": btts, "btts_no": 1 - btts},
        )
