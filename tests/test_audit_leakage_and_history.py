"""Контроли аудита: история A при пропуске Y; нулевое пересечение cold/warm."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pdhm_model import PDHM


def test_missing_y_keeps_send_in_state():
    # 3 решения: A=[1,1,0], Y на 2-м пропущен; к 3-му шагу z должен учесть обе отправки
    # 6 шагов, одна пропущенная Y после отправки - истории A хватает для fit
    df = pd.DataFrame({
        "user_id": [0] * 6,
        "t": list(range(6)),
        "A": [1, 1, 0, 1, 0, 0],
        "Y": [1.0, np.nan, 0.5, 0.4, 0.3, 0.2],
        "dt_hours": [2.0] * 6,
        "x1": [0.0] * 6,
    })
    m = PDHM(mode="full", maxiter=30, fixed_eta=1.0, n_starts=1, sigma_floor=0.05)
    m.fit(df, "user_id", "t", "A", "Y", "dt_hours", x_cols=["x1"])
    # вручную: после 2 отправок с kappa>0 z перед 3-м шагом > 0
    # predict_tau на полном ряду
    tau = m.predict_tau(df, "user_id", "dt_hours", "A")
    assert len(tau) == 6
    df0 = df.copy()
    df0.loc[1, "A"] = 0
    m0 = PDHM(mode="full", maxiter=30, fixed_eta=1.0, n_starts=1, sigma_floor=0.05)
    m0.fit(df0, "user_id", "t", "A", "Y", "dt_hours", x_cols=["x1"])
    tau0 = m0.predict_tau(df0, "user_id", "dt_hours", "A")
    assert np.isfinite(m.history_.get("nll", np.nan))
    assert np.isfinite(tau[-1]) and np.isfinite(tau0[-1])
    # история с отправкой на пропущенном шаге меняет последующий tau
    assert abs(float(tau[2]) - float(tau0[2])) > 1e-8 or abs(float(tau[-1]) - float(tau0[-1])) > 1e-8


def test_mybp_style_history_before_drop():
    # имитация загрузчика: строим cum_A до drop missing Y
    raw = pd.DataFrame({
        "user_id": ["u", "u", "u"],
        "A": [1, 1, 0],
        "steps": [10.0, np.nan, 5.0],
        "_abs_hours": [0.0, 6.0, 12.0],
    })
    raw = raw.sort_values(["user_id", "_abs_hours"]).copy()
    raw["t"] = raw.groupby("user_id").cumcount()
    raw["cum_A_prev"] = raw.groupby("user_id")["A"].cumsum().shift(1, fill_value=0)
    raw["Y"] = np.where(raw["steps"].notna(), np.log(raw["steps"].clip(lower=0) + 0.5), np.nan)
    # не удаляем строки с NA до подсчета истории
    assert raw.loc[raw["t"] == 2, "cum_A_prev"].iloc[0] == 2
    # если бы дропнули заранее - ошибочно было бы 1
    dropped = raw.dropna(subset=["Y"]).copy()
    dropped["cum_wrong"] = dropped.groupby("user_id")["A"].cumsum().shift(1, fill_value=0)
    assert dropped.loc[dropped["t"] == 2, "cum_wrong"].iloc[0] == 1


def test_y_lag1_ignores_future_rows():
    df = pd.DataFrame({
        "user_id": [0, 0, 0],
        "t": [0, 1, 2],
        "A": [0, 0, 0],
        "Y": [2.0, 2.5, 404.0],
        "dt_hours": [2.0, 2.0, 2.0],
    })
    g = df.groupby("user_id", sort=False)
    y_lag = g["Y"].shift(1)
    filled = df.groupby("user_id", sort=False)["Y"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )
    assert abs(float(filled.iloc[1]) - 2.0) < 1e-9
    assert abs(float(filled.iloc[2]) - 2.25) < 1e-9
    assert float(y_lag.iloc[2]) == 2.5


def test_cold_warm_no_overlap():
    rng = np.random.default_rng(0)
    rows = []
    for u in range(10):
        for t in range(40):
            rows.append({"user_id": u, "t": t, "A": int(rng.random() < 0.5), "Y": rng.normal(), "dt_hours": 2.0, "true_tau": 0.1})
    df = pd.DataFrame(rows)
    cut = 28
    heldout = set(rng.choice(df["user_id"].unique(), size=3, replace=False))
    train_users = [u for u in df["user_id"].unique() if u not in heldout]

    warm_train = df[(df["user_id"].isin(train_users)) & (df["t"] < cut)]
    warm_test = df[(df["user_id"].isin(train_users)) & (df["t"] >= cut)]
    cold_train = df[df["user_id"].isin(train_users)]
    cold_test = df[df["user_id"].isin(heldout)]

    # пересечение user_id cold
    assert set(cold_train["user_id"]) & set(cold_test["user_id"]) == set()
    # warm: нет общих (user,t)
    tr_keys = set(zip(warm_train["user_id"], warm_train["t"]))
    te_keys = set(zip(warm_test["user_id"], warm_test["t"]))
    assert tr_keys.isdisjoint(te_keys)
    # для каждого warm-user max train t < min test t
    for u in train_users:
        assert warm_train.loc[warm_train["user_id"] == u, "t"].max() < warm_test.loc[warm_test["user_id"] == u, "t"].min()


if __name__ == "__main__":
    test_missing_y_keeps_send_in_state()
    test_mybp_style_history_before_drop()
    test_cold_warm_no_overlap()
    print("audit leakage/history controls OK")
