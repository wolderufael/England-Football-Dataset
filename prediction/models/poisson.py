"""Dixon-Coles style Poisson goal model with time decay."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from ..config import (
    POISSON_FTOL,
    POISSON_GTOL,
    POISSON_HOME_ADV_INIT,
    POISSON_MAXFUN,
    POISSON_MAX_GOALS,
    POISSON_TIME_DECAY_XI,
)


def _tau(home_goals: int, away_goals: int, lambda_home: float, lambda_away: float, rho: float) -> float:
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lambda_home * lambda_away * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lambda_home * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + lambda_away * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


@dataclass
class PoissonGoalModel:
    teams: list[str] = field(default_factory=list)
    attack: dict[str, float] = field(default_factory=dict)
    defense: dict[str, float] = field(default_factory=dict)
    home_adv: float = POISSON_HOME_ADV_INIT
    rho: float = 0.0
    xi: float = POISSON_TIME_DECAY_XI
    verbose: bool = False
    _fit_home_idx: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_away_idx: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_home_goals: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_away_goals: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_neutral: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_weights: np.ndarray | None = field(default=None, init=False, repr=False)
    _fit_eval_counter: int = field(default=0, init=False, repr=False)
    _fit_start_time: float = field(default=0.0, init=False, repr=False)

    def _index(self) -> dict[str, int]:
        return {team: i for i, team in enumerate(self.teams)}

    def _unpack(self, params: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        home_adv = params[0]
        rho = params[1]
        n = len(self.teams)
        attack = params[2 : 2 + n]
        defense = params[2 + n : 2 + 2 * n]
        return home_adv, rho, attack, defense

    def _match_weight(self, days_ago: np.ndarray) -> np.ndarray:
        return np.exp(-self.xi * np.maximum(days_ago, 0.0))

    def _prepare_fit_arrays(self, df: pd.DataFrame) -> None:
        idx = self._index()
        reference_date = df["date"].max()
        days_ago = (reference_date - df["date"]).dt.days.to_numpy(dtype=float)
        self._fit_weights = self._match_weight(days_ago)
        self._fit_home_idx = df["home_team"].map(idx).to_numpy(dtype=int)
        self._fit_away_idx = df["away_team"].map(idx).to_numpy(dtype=int)
        self._fit_home_goals = df["home_score"].to_numpy(dtype=int)
        self._fit_away_goals = df["away_score"].to_numpy(dtype=int)
        self._fit_neutral = df["neutral"].to_numpy(dtype=bool)

    def _tau_vector(
        self,
        home_goals: np.ndarray,
        away_goals: np.ndarray,
        lambda_home: np.ndarray,
        lambda_away: np.ndarray,
        rho: float,
    ) -> np.ndarray:
        tau = np.ones_like(lambda_home, dtype=float)
        mask_00 = (home_goals == 0) & (away_goals == 0)
        mask_01 = (home_goals == 0) & (away_goals == 1)
        mask_10 = (home_goals == 1) & (away_goals == 0)
        mask_11 = (home_goals == 1) & (away_goals == 1)
        tau[mask_00] = 1.0 - lambda_home[mask_00] * lambda_away[mask_00] * rho
        tau[mask_01] = 1.0 + lambda_home[mask_01] * rho
        tau[mask_10] = 1.0 + lambda_away[mask_10] * rho
        tau[mask_11] = 1.0 - rho
        return tau

    def _neg_log_likelihood(self, params: np.ndarray) -> float:
        home_adv, rho, attack, defense = self._unpack(params)

        assert self._fit_home_idx is not None
        assert self._fit_away_idx is not None
        assert self._fit_home_goals is not None
        assert self._fit_away_goals is not None
        assert self._fit_neutral is not None
        assert self._fit_weights is not None

        adv = np.where(self._fit_neutral, 0.0, home_adv)
        lambda_home = np.exp(adv + attack[self._fit_home_idx] - defense[self._fit_away_idx])
        lambda_away = np.exp(attack[self._fit_away_idx] - defense[self._fit_home_idx])
        tau = self._tau_vector(self._fit_home_goals, self._fit_away_goals, lambda_home, lambda_away, rho)
        if np.any(tau <= 0):
            return 1e12

        log_p_home = (
            self._fit_home_goals * np.log(lambda_home)
            - lambda_home
            - gammaln(self._fit_home_goals + 1.0)
        )
        log_p_away = (
            self._fit_away_goals * np.log(lambda_away)
            - lambda_away
            - gammaln(self._fit_away_goals + 1.0)
        )
        ll = np.sum(self._fit_weights * (np.log(tau) + log_p_home + log_p_away))
        ident_penalty = 1e3 * (attack.sum() ** 2 + defense.sum() ** 2)
        nll = float(-ll + ident_penalty)
        self._fit_eval_counter += 1
        if self.verbose and (self._fit_eval_counter == 1 or self._fit_eval_counter % 200 == 0):
            elapsed = time.perf_counter() - self._fit_start_time
            print(
                f"[poisson] objective eval {self._fit_eval_counter} "
                f"elapsed={elapsed:.1f}s current_nll={nll:.4f}"
            )
        return nll

    def _neg_log_likelihood_grad(self, params: np.ndarray) -> np.ndarray:
        home_adv, rho, attack, defense = self._unpack(params)

        assert self._fit_home_idx is not None
        assert self._fit_away_idx is not None
        assert self._fit_home_goals is not None
        assert self._fit_away_goals is not None
        assert self._fit_neutral is not None
        assert self._fit_weights is not None

        n = len(attack)
        grad = np.zeros_like(params, dtype=float)
        grad_home_adv = 0.0
        grad_rho = 0.0
        grad_attack = np.zeros(n, dtype=float)
        grad_defense = np.zeros(n, dtype=float)

        adv = np.where(self._fit_neutral, 0.0, home_adv)
        lambda_home = np.exp(adv + attack[self._fit_home_idx] - defense[self._fit_away_idx])
        lambda_away = np.exp(attack[self._fit_away_idx] - defense[self._fit_home_idx])
        tau = self._tau_vector(self._fit_home_goals, self._fit_away_goals, lambda_home, lambda_away, rho)
        safe_tau = np.maximum(tau, 1e-12)

        hs = self._fit_home_goals.astype(float)
        aws = self._fit_away_goals.astype(float)
        dlog_tau_d_lh = np.zeros_like(lambda_home)
        dlog_tau_d_la = np.zeros_like(lambda_away)
        dlog_tau_d_rho = np.zeros_like(lambda_home)

        mask_00 = (hs == 0) & (aws == 0)
        mask_01 = (hs == 0) & (aws == 1)
        mask_10 = (hs == 1) & (aws == 0)
        mask_11 = (hs == 1) & (aws == 1)

        dlog_tau_d_lh[mask_00] = (-lambda_away[mask_00] * rho) / safe_tau[mask_00]
        dlog_tau_d_la[mask_00] = (-lambda_home[mask_00] * rho) / safe_tau[mask_00]
        dlog_tau_d_rho[mask_00] = (-lambda_home[mask_00] * lambda_away[mask_00]) / safe_tau[mask_00]

        dlog_tau_d_lh[mask_01] = rho / safe_tau[mask_01]
        dlog_tau_d_rho[mask_01] = lambda_home[mask_01] / safe_tau[mask_01]

        dlog_tau_d_la[mask_10] = rho / safe_tau[mask_10]
        dlog_tau_d_rho[mask_10] = lambda_away[mask_10] / safe_tau[mask_10]

        dlog_tau_d_rho[mask_11] = -1.0 / safe_tau[mask_11]

        d_ll_d_lh = self._fit_weights * (dlog_tau_d_lh + (hs / lambda_home) - 1.0)
        d_ll_d_la = self._fit_weights * (dlog_tau_d_la + (aws / lambda_away) - 1.0)
        d_ll_d_rho = self._fit_weights * dlog_tau_d_rho

        hi = self._fit_home_idx
        ai = self._fit_away_idx
        np.add.at(grad_attack, hi, d_ll_d_lh * lambda_home)
        np.add.at(grad_defense, ai, d_ll_d_lh * (-lambda_home))
        np.add.at(grad_attack, ai, d_ll_d_la * lambda_away)
        np.add.at(grad_defense, hi, d_ll_d_la * (-lambda_away))
        grad_rho += float(d_ll_d_rho.sum())

        non_neutral = ~self._fit_neutral
        if np.any(non_neutral):
            grad_home_adv += float(np.sum(d_ll_d_lh[non_neutral] * lambda_home[non_neutral]))

        ident_scale = 2e3
        grad_attack -= ident_scale * attack.sum()
        grad_defense -= ident_scale * defense.sum()

        grad[0] = -grad_home_adv
        grad[1] = -grad_rho
        grad[2 : 2 + n] = -grad_attack
        grad[2 + n :] = -grad_defense
        return grad

    def fit(
        self,
        df: pd.DataFrame,
        maxiter: int = 250,
        maxfun: int = POISSON_MAXFUN,
    ) -> "PoissonGoalModel":
        teams = sorted(set(df["home_team"]).union(df["away_team"]))
        self.teams = teams
        self._prepare_fit_arrays(df)
        self._fit_eval_counter = 0
        self._fit_start_time = time.perf_counter()
        n = len(teams)
        x0 = np.zeros(2 + 2 * n)
        x0[0] = self.home_adv
        x0[1] = self.rho

        if self.verbose:
            print(
                f"[poisson] fitting Dixon-Coles model on {len(df):,} matches, "
                f"{n} teams, {len(x0)} parameters, maxiter={maxiter}, maxfun={maxfun}"
            )

        result = minimize(
            self._neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            jac=self._neg_log_likelihood_grad,
            options={
                "maxiter": maxiter,
                "maxfun": maxfun,
                "ftol": POISSON_FTOL,
                "gtol": POISSON_GTOL,
            },
        )
        home_adv, rho, attack, defense = self._unpack(result.x)
        self.home_adv = float(home_adv)
        self.rho = float(rho)
        self.attack = {team: float(attack[i]) for i, team in enumerate(teams)}
        self.defense = {team: float(defense[i]) for i, team in enumerate(teams)}
        if self.verbose:
            elapsed = time.perf_counter() - self._fit_start_time
            status_note = "converged" if result.success else "stopped early"
            print(
                f"[poisson] fit finished {status_note} success={result.success} status={result.status} "
                f"message={result.message} iterations={result.nit} evals={self._fit_eval_counter} "
                f"final_nll={result.fun:.4f} elapsed={elapsed:.1f}s"
            )
        return self

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        adv = 0.0 if neutral else self.home_adv
        lh = math.exp(adv + self.attack.get(home, 0.0) - self.defense.get(away, 0.0))
        la = math.exp(self.attack.get(away, 0.0) - self.defense.get(home, 0.0))
        return lh, la

    def score_matrix(self, home: str, away: str, neutral: bool = False, max_goals: int = POISSON_MAX_GOALS) -> np.ndarray:
        lh, la = self.expected_goals(home, away, neutral=neutral)
        goals = np.arange(max_goals + 1)
        home_pmf = np.exp(goals * np.log(lh) - lh - gammaln(goals + 1.0))
        away_pmf = np.exp(goals * np.log(la) - la - gammaln(goals + 1.0))
        mat = np.outer(home_pmf, away_pmf)
        mat[0, 0] *= 1.0 - lh * la * self.rho
        mat[0, 1] *= 1.0 + lh * self.rho
        mat[1, 0] *= 1.0 + la * self.rho
        mat[1, 1] *= 1.0 - self.rho
        mat = np.clip(mat, 0.0, None)
        total = mat.sum()
        if total > 0:
            mat /= total
        return mat

    def result_probabilities(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        mat = self.score_matrix(home, away, neutral=neutral)
        home_win = float(np.tril(mat, k=-1).sum())
        draw = float(np.trace(mat))
        away_win = float(np.triu(mat, k=1).sum())
        probs = np.array([away_win, draw, home_win], dtype=float)
        probs /= probs.sum()
        return probs

    def predict_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        probs = [
            self.result_probabilities(row.home_team, row.away_team, neutral=bool(row.neutral))
            for row in df.itertuples(index=False)
        ]
        return np.vstack(probs)
