"""PDHM: Personalized Dynamic Habituation Model.

Репараметризация аудита: eta фиксирован (=1), оцениваются амплитуда gamma и скорость kappa.
Состояние z обновляется: сначала затухание на Delta t, затем tau(z), затем + eta*A.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class PDHMParams:
    alpha: np.ndarray
    beta: np.ndarray
    gamma: np.ndarray  # амплитуда привыкания (бывшее gamma*eta при eta=1)
    eta: np.ndarray  # фиксированная единица нагрузки (обычно 1)
    kappa: np.ndarray
    sigma: float
    user_index: Dict[Any, int]
    mu_beta: float = 0.0
    mu_log_gamma: float = 0.0
    mu_log_kappa: float = 0.0
    sigma_beta: float = 1.0
    sigma_log_gamma: float = 1.0
    sigma_log_kappa: float = 1.0
    # совместимость со старым кодом, читающим mu_log_eta
    mu_log_eta: float = 0.0
    sigma_log_eta: float = 0.05


class PDHM:
    """Personalized Dynamic Habituation Model.

    Modes:
      full: two-stage EB; individual beta,gamma,kappa; eta=1
      pooled: shared params
      beta_only: individual beta; shared gamma,kappa (общая динамика)
      gamma_only: individual beta,gamma; shared kappa
      kappa_only: individual beta,kappa; shared gamma
      no_recovery / no_accumulation / no_shrink / no_context / static
    """

    def __init__(
        self,
        mode: str = "full",
        maxiter: int = 200,
        shrink_strength: float = 1.0,
        sigma_floor: float = 0.05,
        fixed_eta: float = 1.0,
        n_starts: int = 3,
    ):
        self.mode = mode
        self.maxiter = int(maxiter)
        self.shrink_strength = float(shrink_strength)
        self.sigma_floor = float(sigma_floor)
        self.fixed_eta = float(fixed_eta)
        self.n_starts = int(max(1, n_starts))
        self.params_: Optional[PDHMParams] = None
        self.history_: Dict[str, Any] = {}
        self.x_cols_: List[str] = []

    @staticmethod
    def _design_X(df: pd.DataFrame, x_cols: List[str]) -> np.ndarray:
        if not x_cols:
            return np.ones((len(df), 1))
        X = df[x_cols].astype(float).fillna(0.0).to_numpy()
        return np.column_stack([np.ones(len(df)), X])

    def _fit_core(self, df, user_col, a_col, y_col, dt_col, x_cols, mode, fixed_hier=None):
        use_x = [] if mode == "no_context" else list(x_cols)
        self.x_cols_ = use_x
        users = list(pd.unique(df[user_col]))
        u2i = {u: i for i, u in enumerate(users)}
        n_u = len(users)
        X = self._design_X(df, use_x)
        p = X.shape[1]
        y = df[y_col].to_numpy(float)
        a = df[a_col].to_numpy(float)
        dt = df[dt_col].to_numpy(float)
        uid = df[user_col].map(u2i).to_numpy(int)

        pooled = mode == "pooled"
        beta_only = mode == "beta_only"
        gamma_only = mode == "gamma_only"
        kappa_only = mode == "kappa_only"
        n_beta = 1 if pooled else n_u

        free_gamma = mode not in ("static",)
        free_kappa = mode not in ("static", "no_recovery", "no_accumulation")
        # eta фиксирован: 1.0 или 0 для no_accumulation
        eta_value = 0.0 if mode in ("static", "no_accumulation") else self.fixed_eta
        use_penalty = mode in ("full",) and fixed_hier is not None
        light_shrink = mode not in (
            "pooled", "static", "no_shrink", "full", "gamma_only", "kappa_only",
        ) and self.shrink_strength > 0

        if pooled:
            n_lg = n_lk = 1
        elif beta_only or kappa_only:
            n_lg = 1
            n_lk = 1 if beta_only else n_u
        elif gamma_only:
            n_lg = n_u
            n_lk = 1
        elif mode in ("full", "no_shrink", "no_context", "no_recovery", "no_accumulation"):
            n_lg = n_u
            n_lk = n_u
        else:
            n_lg = 1
            n_lk = 1

        n_theta = p + n_beta
        if free_gamma:
            n_theta += n_lg
        if free_kappa:
            n_theta += n_lk
        n_theta += 1

        def unpack(theta):
            o = 0
            alpha = theta[o : o + p]
            o += p
            beta_raw = theta[o : o + n_beta]
            o += n_beta
            if free_gamma:
                lg = theta[o : o + n_lg]
                o += n_lg
                gamma_raw = np.exp(np.clip(lg, -20, 5))
            else:
                lg = np.zeros(n_lg)
                gamma_raw = np.zeros(n_lg)
            if free_kappa:
                lk = theta[o : o + n_lk]
                o += n_lk
                kappa_raw = np.exp(np.clip(lk, -20, 5))
            else:
                lk = np.full(n_lk, -20.0)
                kappa_raw = np.full(n_lk, 1e-9) if mode == "no_recovery" else np.zeros(n_lk)
            sigma = float(np.clip(np.exp(np.clip(theta[o], -20, 5)), 1e-3, 50.0))
            eta_raw = np.full(max(n_lg, n_lk, 1), eta_value)

            if pooled:
                beta = np.full(n_u, beta_raw[0])
                gamma = np.full(n_u, gamma_raw[0])
                eta = np.full(n_u, eta_raw[0])
                kappa = np.full(n_u, kappa_raw[0])
                lg = np.full(n_u, lg[0])
                lk = np.full(n_u, lk[0])
            elif beta_only:
                beta = beta_raw
                gamma = np.full(n_u, gamma_raw[0])
                eta = np.full(n_u, eta_raw[0])
                kappa = np.full(n_u, kappa_raw[0])
                lg = np.full(n_u, lg[0])
                lk = np.full(n_u, lk[0])
            elif gamma_only:
                beta = beta_raw
                gamma = gamma_raw if len(gamma_raw) == n_u else np.full(n_u, float(gamma_raw[0]))
                eta = np.full(n_u, eta_value)
                kappa = np.full(n_u, float(kappa_raw[0]))
                lg = lg if len(lg) == n_u else np.full(n_u, float(lg[0]))
                lk = np.full(n_u, float(lk[0]))
            elif kappa_only:
                beta = beta_raw
                gamma = np.full(n_u, float(gamma_raw[0]))
                eta = np.full(n_u, eta_value)
                kappa = kappa_raw if len(kappa_raw) == n_u else np.full(n_u, float(kappa_raw[0]))
                lg = np.full(n_u, float(lg[0]))
                lk = lk if len(lk) == n_u else np.full(n_u, float(lk[0]))
            else:
                beta = beta_raw if len(beta_raw) == n_u else np.full(n_u, float(beta_raw[0]))
                gamma = gamma_raw if len(gamma_raw) == n_u else np.full(n_u, float(gamma_raw[0]))
                kappa = kappa_raw if len(kappa_raw) == n_u else np.full(n_u, float(kappa_raw[0]))
                eta = np.full(n_u, eta_value)
                if lg.shape[0] != n_u:
                    lg = np.full(n_u, float(lg[0]))
                if lk.shape[0] != n_u:
                    lk = np.full(n_u, float(lk[0]))
            return alpha, beta, gamma, eta, kappa, sigma, lg, lk

        def simulate_z(eta, kappa):
            # z[i] = нагрузка ДО текущего A: decay от прошлого, затем после шага += eta*A
            z = np.zeros(len(df))
            z_cur = np.zeros(n_u)
            prev = np.zeros(n_u, dtype=bool)
            for i in range(len(df)):
                ui = uid[i]
                if prev[ui]:
                    z_cur[ui] = np.exp(-kappa[ui] * dt[i]) * z_cur[ui]
                z[i] = z_cur[ui]
                z_cur[ui] = z_cur[ui] + eta[ui] * a[i]
                prev[ui] = True
            return z

        # Y может быть NaN (пропуск исхода): z обновляю по всем A, NLL только по наблюдаемым Y
        obs = np.isfinite(y)
        n_obs = int(obs.sum())
        if n_obs < max(2, p):
            raise ValueError(f"too few observed Y for PDHM fit: n_obs={n_obs}")

        def nll(theta):
            alpha, beta, gamma, eta, kappa, sigma, lg, lk = unpack(theta)
            tau = beta[uid] if mode == "static" else beta[uid] - gamma[uid] * simulate_z(eta, kappa)
            mu = X @ alpha + a * tau
            resid = y[obs] - mu[obs]
            ll = -0.5 * np.sum((resid / sigma) ** 2) - n_obs * (
                math.log(max(sigma, 1e-6)) + 0.5 * math.log(2 * math.pi)
            )
            if not np.isfinite(ll):
                return 1e12
            pen = 0.0
            if use_penalty:
                sb, sg, sk, mb, mg, mk = fixed_hier
                pen = 0.5 * np.sum(((beta - mb) / sb) ** 2)
                if free_gamma:
                    lg_u = lg if lg.shape[0] == n_u else np.full(n_u, float(lg[0]))
                    pen += 0.5 * np.sum(((lg_u - mg) / sg) ** 2)
                if free_kappa:
                    lk_u = lk if lk.shape[0] == n_u else np.full(n_u, float(lk[0]))
                    pen += 0.5 * np.sum(((lk_u - mk) / sk) ** 2)
            elif light_shrink:
                pen += self.shrink_strength * np.sum((beta - np.mean(beta)) ** 2)
            val = -(ll - pen)
            return float(val) if np.isfinite(val) else 1e12

        def init_theta(rng=None):
            theta0 = np.zeros(n_theta)
            try:
                theta0[:p] = np.linalg.lstsq(X[obs], y[obs], rcond=None)[0]
            except Exception:
                pass
            o = p
            theta0[o : o + n_beta] = 0.2
            o += n_beta
            if free_gamma:
                theta0[o : o + n_lg] = math.log(0.1)
                o += n_lg
            if free_kappa:
                theta0[o : o + n_lk] = math.log(0.05)
                o += n_lk
            theta0[o] = math.log(max(0.3, float(np.nanstd(y))))
            if rng is not None:
                theta0 = theta0 + rng.normal(0.0, 0.15, size=theta0.shape)
            return theta0

        best = None
        starts = []
        rng = np.random.default_rng(0)
        methods = ["L-BFGS-B"] + (["Nelder-Mead"] if self.n_starts > 1 else [])
        for s_i in range(self.n_starts):
            th0 = init_theta(None if s_i == 0 else rng)
            method = methods[s_i % len(methods)]
            opts = {"maxiter": self.maxiter, "ftol": 1e-8, "gtol": 1e-6} if method == "L-BFGS-B" else {"maxiter": self.maxiter}
            res = minimize(nll, th0, method=method, options=opts)
            usable = bool(np.isfinite(res.fun)) and np.all(np.isfinite(res.x))
            starts.append({
                "success": bool(res.success),
                "usable": usable,
                "nll": float(res.fun),
                "nit": int(getattr(res, "nit", 0) or 0),
                "message": str(res.message),
                "method": method,
            })
            if best is None or float(res.fun) < best["nll"]:
                alpha, beta, gamma, eta, kappa, sigma, lg, lk = unpack(res.x)
                best = {
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "eta": eta,
                    "kappa": kappa,
                    "sigma": sigma,
                    "lg": lg if np.asarray(lg).shape[0] == n_u else np.full(n_u, float(np.asarray(lg).ravel()[0])),
                    "lk": lk if np.asarray(lk).shape[0] == n_u else np.full(n_u, float(np.asarray(lk).ravel()[0])),
                    "u2i": u2i,
                    "success": bool(res.success),
                    "usable": usable,
                    "nll": float(res.fun),
                    "nit": int(getattr(res, "nit", 0) or 0),
                    "message": str(res.message),
                    "n_u": n_u,
                    "starts": starts,
                    "any_start_success": any(st["success"] for st in starts),
                    "any_start_usable": any(st["usable"] for st in starts),
                }
        return best

    def fit(self, df: pd.DataFrame, user_col: str, t_col: str, a_col: str, y_col: str, dt_col: str, x_cols: List[str]):
        mode = self.mode
        if mode == "full":
            raw = self._fit_core(df, user_col, a_col, y_col, dt_col, x_cols, mode="no_shrink", fixed_hier=None)
            sb = max(float(np.std(raw["beta"])), self.sigma_floor)
            sg = max(float(np.std(raw["lg"])), self.sigma_floor)
            sk = max(float(np.std(raw["lk"])), self.sigma_floor)
            mb, mg, mk = map(float, [np.mean(raw["beta"]), np.mean(raw["lg"]), np.mean(raw["lk"])])
            fixed = (sb, sg, sk, mb, mg, mk)
            fit = self._fit_core(df, user_col, a_col, y_col, dt_col, x_cols, mode="full", fixed_hier=fixed)
            self.history_ = {
                "success": bool(fit.get("usable") or fit["success"] or fit.get("any_start_usable")),
                "optimizer_success": bool(fit["success"] or fit.get("any_start_success")),
                "nll": fit["nll"],
                "nit": fit["nit"],
                "message": fit["message"],
                "mode": "full_two_stage_EB_fixed_eta",
                "stage1_success": bool(raw.get("usable") or raw["success"] or raw.get("any_start_usable")),
                "stage2_success": bool(fit.get("usable") or fit["success"] or fit.get("any_start_usable")),
                "stage1_optimizer_success": bool(raw.get("any_start_success")),
                "stage2_optimizer_success": bool(fit.get("any_start_success")),
                "n_starts": self.n_starts,
                "fixed_eta": self.fixed_eta,
                "emp_sigma": {"beta": sb, "log_gamma": sg, "log_kappa": sk, "log_eta": self.sigma_floor},
                "starts_stage1": raw.get("starts"),
                "starts_stage2": fit.get("starts"),
            }
            hier = fixed
        else:
            fit = self._fit_core(df, user_col, a_col, y_col, dt_col, x_cols, mode=mode, fixed_hier=None)
            hier = (
                1.0,
                1.0,
                1.0,
                float(np.mean(fit["beta"])),
                float(np.mean(fit["lg"])),
                float(np.mean(fit["lk"])),
            )
            self.history_ = {
                "success": bool(fit.get("usable") or fit["success"] or fit.get("any_start_usable")),
                "optimizer_success": bool(fit["success"] or fit.get("any_start_success")),
                "nll": fit["nll"],
                "nit": fit["nit"],
                "message": fit["message"],
                "mode": mode,
                "fixed_eta": self.fixed_eta,
                "any_start_success": bool(fit.get("any_start_success")),
                "any_start_usable": bool(fit.get("any_start_usable")),
                "n_starts": self.n_starts,
                "starts": fit.get("starts"),
            }

        sb, sg, sk, mb, mg, mk = hier
        self.params_ = PDHMParams(
            alpha=fit["alpha"],
            beta=fit["beta"],
            gamma=fit["gamma"],
            eta=fit["eta"],
            kappa=fit["kappa"],
            sigma=fit["sigma"],
            user_index=fit["u2i"],
            mu_beta=mb,
            mu_log_gamma=mg,
            mu_log_kappa=mk,
            sigma_beta=sb,
            sigma_log_gamma=sg,
            sigma_log_kappa=sk,
            mu_log_eta=math.log(max(self.fixed_eta, 1e-12)),
            sigma_log_eta=self.sigma_floor,
        )
        return self

    def _z_and_tau(self, df, user_col, dt_col, a_col, z0: Optional[Dict[Any, float]] = None):
        assert self.params_ is not None
        P = self.params_
        u2i = P.user_index
        dt = df[dt_col].to_numpy(float)
        a = df[a_col].to_numpy(float)
        z = np.zeros(len(df))
        beta = np.zeros(len(df))
        gamma = np.zeros(len(df))
        eta = np.zeros(len(df))
        kappa = np.zeros(len(df))
        z_map: Dict[Any, float] = dict(z0 or {})
        prev: Dict[Any, bool] = {u: True for u in z_map}
        for i, u in enumerate(df[user_col].to_numpy()):
            ui = u2i.get(u, None)
            if ui is None:
                b = P.mu_beta
                g = math.exp(P.mu_log_gamma)
                e = self.fixed_eta
                k = math.exp(P.mu_log_kappa)
            else:
                b, g, e, k = float(P.beta[ui]), float(P.gamma[ui]), float(P.eta[ui]), float(P.kappa[ui])
            beta[i], gamma[i], eta[i], kappa[i] = b, g, e, k
            if prev.get(u, False):
                z_map[u] = math.exp(-k * float(dt[i])) * z_map.get(u, 0.0)
            else:
                z_map[u] = z_map.get(u, 0.0)
            z[i] = z_map[u]
            z_map[u] = z_map[u] + e * float(a[i])
            prev[u] = True
        tau = beta if self.mode == "static" else beta - gamma * z
        return z, tau, beta, gamma, eta, kappa, z_map

    def predict_tau(self, df, user_col, dt_col, a_col, z0=None):
        _, tau, *_rest = self._z_and_tau(df, user_col, dt_col, a_col, z0=z0)
        return tau

    def predict_outcome(self, df, user_col, a_col, dt_col, z0=None):
        X = self._design_X(df, self.x_cols_)
        _, tau, *_rest = self._z_and_tau(df, user_col, dt_col, a_col, z0=z0)
        a = df[a_col].to_numpy(float)
        return X @ self.params_.alpha + a * tau

    def predict_mu01(self, df, user_col, a_col="A", dt_col="dt_hours"):
        """mu0/mu1 при фактической истории: состояние один раз, затем mu1=mu0+tau."""
        X = self._design_X(df, self.x_cols_)
        tau = self.predict_tau(df, user_col, dt_col, a_col)
        mu0 = X @ self.params_.alpha
        mu1 = mu0 + tau
        return np.asarray(mu0, float), np.asarray(mu1, float)

    def state_at_end(self, df, user_col, dt_col, a_col) -> Dict[Any, float]:
        *_, z_map = self._z_and_tau(df, user_col, dt_col, a_col)
        return z_map

    def forecast_tau_scenario(self, user_id, z0: float, future_A: List[float], future_dt: List[float]) -> np.ndarray:
        """Будущий tau при заданном расписании; z0 - состояние ПОСЛЕ последней обучающей точки."""
        assert self.params_ is not None
        P = self.params_
        ui = P.user_index.get(user_id, None)
        if ui is None:
            b, g, e, k = P.mu_beta, math.exp(P.mu_log_gamma), self.fixed_eta, math.exp(P.mu_log_kappa)
        else:
            b, g, e, k = float(P.beta[ui]), float(P.gamma[ui]), float(P.eta[ui]), float(P.kappa[ui])
        z = float(z0)
        out = []
        for j, A in enumerate(future_A):
            dt = float(future_dt[j]) if j < len(future_dt) else 2.0
            # всегда затухание на интервале до решения (в т.ч. первый шаг после train)
            z = math.exp(-k * dt) * z
            tau = b if self.mode == "static" else b - g * z
            out.append(tau)
            z = z + e * float(A)
        return np.asarray(out, float)

    def get_params(self) -> Dict[str, Any]:
        P = self.params_
        return {
            "beta": P.beta.copy(),
            "gamma": P.gamma.copy(),
            "eta": P.eta.copy(),
            "kappa": P.kappa.copy(),
            "sigma_beta": P.sigma_beta,
            "sigma_log_gamma": P.sigma_log_gamma,
            "sigma_log_eta": P.sigma_log_eta,
            "sigma_log_kappa": P.sigma_log_kappa,
            "fixed_eta": self.fixed_eta,
        }

    def residual_bootstrap_tau(self, df, user_col, a_col, y_col, dt_col, n_boot=30, seed=0, block="user"):
        if self.params_ is None:
            return None
        rng = np.random.default_rng(seed)
        yhat = self.predict_outcome(df, user_col, a_col, dt_col)
        resid = df[y_col].to_numpy() - yhat
        users = df[user_col].to_numpy()
        taus = []
        for _ in range(n_boot):
            df_b = df.copy()
            new_y = yhat.copy()
            if block == "user":
                for u in np.unique(users):
                    m = users == u
                    r_u = resid[m]
                    if len(r_u) == 0:
                        continue
                    new_y[m] = yhat[m] + rng.choice(r_u, size=int(m.sum()), replace=True)
            else:
                new_y = yhat + rng.choice(resid, size=len(df), replace=True)
            df_b[y_col] = new_y
            m = PDHM(
                mode=self.mode,
                maxiter=max(20, min(40, self.maxiter // 3)),
                sigma_floor=self.sigma_floor,
                fixed_eta=self.fixed_eta,
                n_starts=1,
            )
            try:
                m.fit(df_b, user_col, "t", a_col, y_col, dt_col, self.x_cols_)
                taus.append(m.predict_tau(df, user_col, dt_col, a_col))
            except Exception:
                continue
        if not taus:
            return None
        arr = np.vstack(taus)
        return {
            "mean": arr.mean(0),
            "std": arr.std(0),
            "q05": np.quantile(arr, 0.05, 0),
            "q95": np.quantile(arr, 0.95, 0),
            "n_boot": len(taus),
            "block": block,
        }

    def parametric_bootstrap_tau(self, *args, **kwargs):
        return self.residual_bootstrap_tau(*args, **kwargs)


def cluster_boot_gain_delta(
    tau_a,
    tau_b,
    a,
    y,
    users,
    pi,
    mask,
    n_boot: int = 400,
    seed: int = 0,
) -> Dict[str, Any]:
    """Разница targeting_gain: повторный отбор целых участников с возвращением."""
    tau_a = np.asarray(tau_a, float)
    tau_b = np.asarray(tau_b, float)
    a = np.asarray(a, float)
    y = np.asarray(y, float)
    users = np.asarray(users)
    mask = np.asarray(mask, bool)
    uniq = np.unique(users[mask])
    if len(uniq) < 8:
        return {
            "mean_delta": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "n_boot": 0,
            "n_users": int(len(uniq)),
            "method": "cluster_bootstrap_users",
        }
    idx_by_u = {u: np.where(mask & (users == u))[0] for u in uniq}

    def _gain_on_idx(tau, idxs):
        if len(idxs) < 25:
            return float("nan")
        tt, aa, yy = tau[idxs], a[idxs], y[idxs]
        ok = np.isfinite(tt) & np.isfinite(aa) & np.isfinite(yy)
        tt, aa, yy = tt[ok], aa[ok], yy[ok]
        if len(tt) < 25 or float(np.std(tt)) < 1e-8:
            return 0.0
        q_lo, q_hi = np.quantile(tt, [1.0 / 3.0, 2.0 / 3.0])
        high, low = tt >= q_hi, tt <= q_lo
        if int(high.sum()) < 8 or int(low.sum()) < 8:
            return float("nan")

        def _ate(m):
            return float(np.mean(yy[m] * aa[m] / pi) - np.mean(yy[m] * (1.0 - aa[m]) / (1.0 - pi)))

        return _ate(high) - _ate(low)

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(int(n_boot)):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idxs = np.concatenate([idx_by_u[u] for u in take])
        g1 = _gain_on_idx(tau_a, idxs)
        g2 = _gain_on_idx(tau_b, idxs)
        if np.isfinite(g1) and np.isfinite(g2):
            deltas.append(float(g1 - g2))
    if not deltas:
        return {
            "mean_delta": float("nan"),
            "ci95": (float("nan"), float("nan")),
            "n_boot": 0,
            "n_users": int(len(uniq)),
            "method": "cluster_bootstrap_users",
        }
    return {
        "mean_delta": float(np.mean(deltas)),
        "ci95": (float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975))),
        "n_boot": int(len(deltas)),
        "n_users": int(len(uniq)),
        "p_pos": float(np.mean(np.asarray(deltas) > 0)),
        "method": "cluster_bootstrap_users",
    }
