"""IPL 2027 auction advisor — player forecast model.

Stage 1 (this file, `build_player_forecasts`):
  * builds per-season batting / bowling "runs above phase-average" from ball_by_ball.csv
    (IPL + T20I scope, same as analyze_pressure.py)
  * trains ML models that predict a player's NEXT-season rate from earlier seasons,
    validates them on held-out 2025 and 2026 seasons, keeps the best one
  * outputs a 2027 forecast for every player with data.

Run:  python auction_model.py        (needs pandas, numpy, scikit-learn)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import analyze_pressure as ap

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "auction_out"
OUT.mkdir(exist_ok=True)

T20I_WEIGHT = 0.6        # T20I balls count less than IPL balls (weaker/uneven opposition)
LAST_YEAR = 2026
DECAY = 0.7              # how fast older seasons fade
MIN_BAT, MIN_BOWL = 40, 48   # minimum balls in a target season to be used for training
MIN_PRIOR = {"bat": 60, "bowl": 48}   # minimum balls of earlier history before we trust a forecast
CONF_K = {"bat": 150.0, "bowl": 120.0}  # forecast is scaled by n/(n+K): thin samples are pulled to league average


# ---------------------------------------------------------------- data prep
def prepare() -> pd.DataFrame:
    balls = ap.load_and_prepare()
    m = pd.read_csv(ROOT / "matches.csv", usecols=["match_id", "match_date"])
    balls = balls.merge(m, on="match_id", how="left")
    balls["year"] = pd.to_datetime(balls["match_date"]).dt.year
    balls["w"] = np.where(balls["match_format"].eq("T20"), 1.0, T20I_WEIGHT)
    balls["boundary"] = balls["is_four"].astype(bool) | balls["is_six"].astype(bool)
    return balls


def batting_seasons(balls: pd.DataFrame) -> pd.DataFrame:
    b = balls[balls["batter_faced"]].copy()
    b["exp"] = b.groupby(["match_format", "year", "phase"])["bat_value"].transform("mean")
    b["above"] = b["bat_value"] - b["exp"]
    b["dot"] = (b["runs"] == 0).astype(int)
    b["out"] = b["batter_out"].astype(int)
    for p in ("powerplay", "middle", "death"):
        b[p] = (b["phase"] == p).astype(int)
    b["ipl"] = b["match_format"].eq("T20").astype(int)
    agg = {}
    g = b.assign(
        n=b["w"], above_w=b["w"] * b["above"], runs_w=b["w"] * b["runs"], out_w=b["w"] * b["out"],
        bnd_w=b["w"] * b["boundary"], dot_w=b["w"] * b["dot"], pp_w=b["w"] * b["powerplay"],
        mid_w=b["w"] * b["middle"], dth_w=b["w"] * b["death"], ord_w=b["w"] * b["batting_order"],
        ipl_w=b["w"] * b["ipl"],
    ).groupby(["striker_id", "year"]).agg(
        n=("n", "sum"), above=("above_w", "sum"), runs=("runs_w", "sum"), outs=("out_w", "sum"),
        bnd=("bnd_w", "sum"), dots=("dot_w", "sum"), pp=("pp_w", "sum"), mid=("mid_w", "sum"),
        dth=("dth_w", "sum"), ordsum=("ord_w", "sum"), ipl=("ipl_w", "sum"),
        matches=("match_id", "nunique"), raw_balls=("w", "size"),
    ).reset_index().rename(columns={"striker_id": "pid"})
    return g


def bowling_seasons(balls: pd.DataFrame) -> pd.DataFrame:
    b = balls.copy()
    b["legal_i"] = b["legal"].astype(int)
    rate = (b.groupby(["match_format", "year", "phase"])["bowl_value"].transform("sum")
            / b.groupby(["match_format", "year", "phase"])["legal_i"].transform("sum"))
    b["above"] = b["bowl_value"] - rate * b["legal_i"]
    b["dot"] = ((b["runs"] == 0) & b["legal"]).astype(int)
    b["wkt"] = b["bowler_wicket"].astype(int)
    b["bndc"] = (b["boundary"] & b["legal"]).astype(int)
    b["pace"] = b["pace_or_spin"].eq("Pace").astype(int) * b["legal_i"]
    for p in ("powerplay", "middle", "death"):
        b[p] = ((b["phase"] == p) & b["legal"]).astype(int)
    b["ipl"] = b["match_format"].eq("T20").astype(int) * b["legal_i"]
    g = b.assign(
        n=b["w"] * b["legal_i"], above_w=b["w"] * b["above"], runs_w=b["w"] * b["bowler_runs"],
        wkt_w=b["w"] * b["wkt"], dot_w=b["w"] * b["dot"], bnd_w=b["w"] * b["bndc"],
        pp_w=b["w"] * b["powerplay"], mid_w=b["w"] * b["middle"], dth_w=b["w"] * b["death"],
        pace_w=b["w"] * b["pace"], ipl_w=b["w"] * b["ipl"],
    ).groupby(["bowler_id", "year"]).agg(
        n=("n", "sum"), above=("above_w", "sum"), runs=("runs_w", "sum"), wkts=("wkt_w", "sum"),
        dots=("dot_w", "sum"), bnd=("bnd_w", "sum"), pp=("pp_w", "sum"), mid=("mid_w", "sum"),
        dth=("dth_w", "sum"), pace=("pace_w", "sum"), ipl=("ipl_w", "sum"),
        matches=("match_id", "nunique"), raw_balls=("legal_i", "sum"),
    ).reset_index().rename(columns={"bowler_id": "pid"})
    return g


# ---------------------------------------------------------------- features
def _features(hist: pd.DataFrame, upto_year: int, kind: str, shrink_k: float) -> pd.DataFrame:
    """Features for every player using seasons strictly BEFORE `upto_year`."""
    h = hist[hist["year"] < upto_year].copy()
    if h.empty:
        return pd.DataFrame()
    h["d"] = DECAY ** (upto_year - 1 - h["year"])
    h["dn"] = h["d"] * h["n"]
    rows = []
    for pid, g in h.groupby("pid"):
        dn = g["dn"].sum()
        if g["n"].sum() < MIN_PRIOR[kind] or dn <= 0:
            continue
        last = g[g["year"] == upto_year - 1]
        n_last = float(last["n"].sum())
        f = {
            "pid": pid,
            "eb_rate": 100 * (g["d"] * g["above"]).sum() / (dn + shrink_k),     # shrunk recency-weighted
            "raw_rate": 100 * (g["d"] * g["above"]).sum() / dn,
            "last_rate": 100 * float(last["above"].sum()) / (n_last + shrink_k / 2) if n_last else 0.0,
            "has_last": float(n_last > 0),
            "log_n_total": np.log1p(g["n"].sum()),
            "log_n_last": np.log1p(n_last),
            "years": g["year"].nunique(),
            "ipl_share": (g["d"] * g["ipl"]).sum() / dn,
            "pp_share": (g["d"] * g["pp"]).sum() / dn,
            "dth_share": (g["d"] * g["dth"]).sum() / dn,
            "balls_per_match": (g["d"] * g["n"]).sum() / max((g["d"] * g["matches"]).sum(), 1e-9),
        }
        if kind == "bat":
            f.update({
                "sr": 100 * (g["d"] * g["runs"]).sum() / dn,
                "bnd_pct": 100 * (g["d"] * g["bnd"]).sum() / dn,
                "dot_pct": 100 * (g["d"] * g["dots"]).sum() / dn,
                "out_pct": 100 * (g["d"] * g["outs"]).sum() / dn,
                "avg_order": (g["d"] * g["ordsum"]).sum() / dn,
            })
        else:
            f.update({
                "econ": 6 * (g["d"] * g["runs"]).sum() / dn,
                "wkt_per_over": 6 * (g["d"] * g["wkts"]).sum() / dn,
                "dot_pct": 100 * (g["d"] * g["dots"]).sum() / dn,
                "bnd_pct": 100 * (g["d"] * g["bnd"]).sum() / dn,
                "pace_share": (g["d"] * g["pace"]).sum() / dn,
            })
        rows.append(f)
    return pd.DataFrame(rows)


def make_dataset(hist: pd.DataFrame, kind: str, shrink_k: float, min_n: int) -> pd.DataFrame:
    parts = []
    for y in range(2023, LAST_YEAR + 1):
        f = _features(hist, y, kind, shrink_k)
        if f.empty:
            continue
        t = hist[(hist["year"] == y) & (hist["n"] >= min_n)][["pid", "n", "above"]]
        t = t.assign(target=100 * t["above"] / t["n"]).rename(columns={"n": "n_target"})
        d = f.merge(t[["pid", "n_target", "target"]], on="pid", how="inner")
        d["year"] = y
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def wrmse(y, p, w):
    return float(np.sqrt(np.average((y - p) ** 2, weights=w)))


def wcorr(y, p, w):
    my, mp = np.average(y, weights=w), np.average(p, weights=w)
    cov = np.average((y - my) * (p - mp), weights=w)
    return float(cov / np.sqrt(np.average((y - my) ** 2, weights=w) * np.average((p - mp) ** 2, weights=w)))


def model_zoo():
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=30.0)),
        "GradientBoosting": lambda: GradientBoostingRegressor(
            n_estimators=120, max_depth=2, learning_rate=0.04, subsample=0.8,
            min_samples_leaf=12, random_state=7),
    }


def evaluate(ds: pd.DataFrame, feats: list[str], kind: str) -> tuple[dict, str]:
    """Rolling-origin test: train on all earlier target years, test on 2025 and 2026."""
    res = {}
    w_of = lambda d: np.minimum(d["n_target"], 300.0)
    tests = {}
    for test_year in (2025, 2026):
        tr, te = ds[ds["year"] < test_year], ds[ds["year"] == test_year]
        y, w = te["target"].to_numpy(), w_of(te).to_numpy()
        row = {
            "league average (predict 0)": wrmse(y, np.zeros(len(te)), w),
            "last season only": wrmse(y, te["last_rate"].to_numpy(), w),
            "recency-weighted average (shrunk)": wrmse(y, te["eb_rate"].to_numpy(), w),
        }
        corr = {"recency-weighted average (shrunk)": wcorr(y, te["eb_rate"].to_numpy(), w)}
        preds = {}
        for name, mk in model_zoo().items():
            m = mk()
            kw = {("ridge__sample_weight" if name == "Ridge" else "sample_weight"): w_of(tr).to_numpy()}
            m.fit(tr[feats], tr["target"], **kw)
            p = m.predict(te[feats])
            preds[name] = p
            row[name] = wrmse(y, p, w)
            corr[name] = wcorr(y, p, w)
        pe = (preds["Ridge"] + preds["GradientBoosting"]) / 2
        row["Ridge + GradientBoosting blend"] = wrmse(y, pe, w)
        corr["Ridge + GradientBoosting blend"] = wcorr(y, pe, w)
        nt = np.expm1(te["log_n_total"].to_numpy())
        ps = pe * nt / (nt + CONF_K[kind])
        row["Blend + confidence shrink"] = wrmse(y, ps, w)
        corr["Blend + confidence shrink"] = wcorr(y, ps, w)
        tests[test_year] = {"n_players": int(len(te)), "rmse": row, "corr": corr}
    # pick the method with best average RMSE over both test years (among real models + blend + EB baseline)
    cands = ["recency-weighted average (shrunk)", "Ridge", "GradientBoosting", "Ridge + GradientBoosting blend",
             "Blend + confidence shrink"]
    avg = {c: np.mean([tests[y]["rmse"][c] for y in tests]) for c in cands}
    best = min(avg, key=avg.get)
    return {"tests": tests, "avg_rmse": avg}, best


def fit_final(ds, feats, best):
    w = np.minimum(ds["n_target"], 300.0).to_numpy()
    models = {}
    for name, mk in model_zoo().items():
        m = mk()
        kw = {("ridge__sample_weight" if name == "Ridge" else "sample_weight"): w}
        m.fit(ds[feats], ds["target"], **kw)
        models[name] = m
    return models


def predict(models, feat_df, feats, best, kind):
    if best == "recency-weighted average (shrunk)":
        return feat_df["eb_rate"].to_numpy()
    pr = {k: m.predict(feat_df[feats]) for k, m in models.items()}
    if best == "Ridge":
        return pr["Ridge"]
    if best == "GradientBoosting":
        return pr["GradientBoosting"]
    blend = (pr["Ridge"] + pr["GradientBoosting"]) / 2
    if best == "Blend + confidence shrink":
        nt = np.expm1(feat_df["log_n_total"].to_numpy())
        return blend * nt / (nt + CONF_K[kind])
    return blend


def build_player_forecasts():
    balls = prepare()
    names = (pd.concat([balls[["striker_id", "striker_name", "year"]].rename(columns={"striker_id": "pid", "striker_name": "name"}),
                        balls[["bowler_id", "bowler_name", "year"]].rename(columns={"bowler_id": "pid", "bowler_name": "name"})])
             .sort_values("year").drop_duplicates("pid", keep="last").set_index("pid")["name"])
    report, forecasts = {}, {}
    for kind, hist, k, min_n in (("bat", batting_seasons(balls), 200.0, MIN_BAT),
                                 ("bowl", bowling_seasons(balls), 150.0, MIN_BOWL)):
        ds = make_dataset(hist, kind, k, min_n)
        feats = [c for c in ds.columns if c not in ("pid", "n_target", "target", "year")]
        rep, best = evaluate(ds, feats, kind)
        rep.update({"best": best, "train_rows": int(len(ds)), "features": feats})
        models = fit_final(ds, feats, best)
        f27 = _features(hist, LAST_YEAR + 1, kind, k)
        f27["pred_per100"] = predict(models, f27, feats, best, kind)
        f27["name"] = f27["pid"].map(names)
        last = hist[hist["year"] == LAST_YEAR].set_index("pid")["n"]
        f27["balls_2026"] = f27["pid"].map(last).fillna(0)
        f27["balls_total"] = f27["pid"].map(hist.groupby("pid")["n"].sum())
        forecasts[kind] = f27
        report[kind] = rep
    return forecasts, report, names, balls


if __name__ == "__main__":
    fc, rep, names, _ = build_player_forecasts()
    for kind in ("bat", "bowl"):
        r = rep[kind]
        print(f"\n=== {kind.upper()}  training rows {r['train_rows']}  -> best: {r['best']}")
        for y, t in r["tests"].items():
            print(f" test {y} ({t['n_players']} players)  weighted RMSE (lower better) / correlation")
            for name, v in t["rmse"].items():
                c = t["corr"].get(name)
                print(f"   {name:36s} {v:7.2f}" + (f"   r={c:.3f}" if c is not None else ""))
        fc[kind].sort_values("pred_per100", ascending=False).head(8)[["name", "pred_per100", "balls_total"]].pipe(print)
    (OUT / "model_report.json").write_text(json.dumps(rep, indent=1, default=float))
