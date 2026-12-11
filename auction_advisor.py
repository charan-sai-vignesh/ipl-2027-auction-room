"""IPL 2027 auction advisor — team needs, targets and bid ceilings.

Pipeline
  1. auction_model.build_player_forecasts()  -> ML forecast (runs above phase-average per 100 balls)
  2. iplt20.com feeds (saved in auction_data/): squads, purses, auction pool with base prices
  3. each player is turned into a "season impact" in runs  = forecast rate x balls per match x 14
  4. for every team an optimiser picks the best XI under IPL rules (<=4 overseas, wicketkeeper, 5-6
     bowling options, batting-slot limits). A target's value = how much he raises that XI
     (+ a small share for injury cover). The weakest incumbents he displaces become backups.
  5. bid ceiling = what the market would charge for the *same improvement*, capped by what the team can
     actually afford after reserving base price for its remaining mandatory slots.

Run:  python auction_advisor.py
"""
from __future__ import annotations

import collections
import difflib
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

import auction_model as am

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "auction_data"
OUT = ROOT / "auction_out"

MAX_SQUAD, MAX_OVERSEAS, MIN_SQUAD = 25, 8, 18
MATCHES = 14
INJURY_SHARE = 0.15          # weight of the "a starter is unavailable" scenario in a target's value
RESERVE_PER_SLOT = 0.30      # Cr kept aside per slot still needed to reach MIN_SQUAD (cheapest base price)

# Names on iplt20.com that differ from the stats data (verified by hand). value = stats-data player id
ALIASES = {
    "KL Rahul": 953, "Nishant Sindhu": 26830, "Varun Chakaravarthy": 6256, "Digvesh Singh Rathi": 58134,
    "Tilak Varma": 7897, "Vijaykumar Vyshak": 4487, "Rasikh Dar": 7327, "Mohammad Shami": 1566,
    "Pat Cummins": 1758, "Nitish Kumar Reddy": 8221, "Thangarasu Natarajan": 4265, "Lhuan-dré Pretorius": 43798,
    "Jake Fraser-McGurk": 7341, "Matthew Potts": 6926, "Matthew Fisher": 6566, "Allah Mohammad Ghazanfar": 32862,
    "Zak Foulkes": 29066, "Wiaan Mulder": 4779,
}
# automatic fuzzy matches that are DIFFERENT people (rejected)
REJECT = {"Adarsh Singh", "Ajay Yadav", "Rajandeep Singh", "Amit Kumar", "Navpreet Singh", "Jassinder Singh",
          "Eathan Bosch", "Tom Curran"}


def _norm(n: str) -> str:
    return re.sub(r"[^a-z ]", "", re.sub(r"\s+\d+$", "", n.lower())).strip()


# ---------------------------------------------------------------- tables
def load_feeds():
    pool = json.loads((DATA / "tba.json").read_text())["data"]["players"]
    teams = json.loads((DATA / "teams.json").read_text())["data"]["teams"]
    squad = []
    for f in sorted(glob.glob(str(DATA / "squad_*.json"))):
        squad += json.loads(Path(f).read_text())["data"]["players"]
    return pool, teams, squad


def match_ids(display_names, stats_names: pd.Series) -> dict[str, tuple[int | None, str]]:
    by = collections.defaultdict(list)
    for pid, n in stats_names.items():
        by[_norm(n)].append(pid)
    keys = list(by)
    out = {}
    for dn in display_names:
        if dn in REJECT:
            out[dn] = (None, "rejected"); continue
        if dn in ALIASES:
            out[dn] = (ALIASES[dn], "alias"); continue
        k = _norm(dn)
        if k in by:
            out[dn] = (by[k][0], "exact"); continue
        c = difflib.get_close_matches(k, keys, n=1, cutoff=0.85)
        if c and c[0].split()[-1] == k.split()[-1]:
            out[dn] = (by[c[0]][0], "fuzzy")
        else:
            out[dn] = (None, "none")
    return out


def build_players(forecasts, stats_names):
    pool, teams, squad = load_feeds()
    bat = forecasts["bat"].set_index("pid")
    bowl = forecasts["bowl"].set_index("pid")
    rows = []
    for src, lst in (("squad", squad), ("pool", pool)):
        for p in lst:
            rows.append({
                "key": f"{src}:{p['id']}", "src": src, "name": p["displayName"], "nat": p["nationality"],
                "overseas": bool(p["isOverseas"]), "role": p["role"], "capped": bool(p["capped"]),
                "age": p.get("age"), "team": p["team"]["shortName"] if src == "squad" else None,
                "price": p.get("winningBid") if src == "squad" else None,
                "squad_status": p.get("squadStatus"), "base": p.get("basePrice"),
                "set_no": p.get("setNo"), "lot_no": p.get("lotNo"),
            })
    df = pd.DataFrame(rows)
    mm = match_ids(df["name"].unique(), stats_names)
    df["pid"] = df["name"].map(lambda n: mm[n][0])
    df["match_kind"] = df["name"].map(lambda n: mm[n][1])

    def lookup(tbl, pid, col, default=np.nan):
        return tbl.at[pid, col] if pid in tbl.index else default

    # batting / bowling forecasts
    bat_roles, bowl_roles = {"Batter", "Wicketkeeper", "All-Rounder"}, {"Bowler", "All-Rounder"}
    df["bat_rate"] = [lookup(bat, p, "pred_per100") if r in bat_roles else np.nan for p, r in zip(df.pid, df.role)]
    df["bat_bpm"] = [lookup(bat, p, "balls_per_match") for p in df.pid]
    df["bat_order"] = [lookup(bat, p, "avg_order") for p in df.pid]
    df["bat_n"] = [lookup(bat, p, "balls_total", 0) for p in df.pid]
    df["bowl_rate"] = [lookup(bowl, p, "pred_per100") if r in bowl_roles else np.nan for p, r in zip(df.pid, df.role)]
    df["bowl_bpm"] = [lookup(bowl, p, "balls_per_match") for p in df.pid]
    df["pace_share"] = [lookup(bowl, p, "pace_share") for p in df.pid]
    df["bowl_n"] = [lookup(bowl, p, "balls_total", 0) for p in df.pid]
    df["bat_econ"] = [lookup(bowl, p, "econ") for p in df.pid]

    # season impact in runs; players with no history count as league-average (0) and are flagged
    df["bat_imp"] = (df.bat_rate.fillna(0) / 100 * df.bat_bpm.fillna(0) * MATCHES)
    df["bowl_imp"] = (df.bowl_rate.fillna(0) / 100 * df.bowl_bpm.fillna(0) * MATCHES)
    has_bat = df.role.isin(bat_roles) & df.bat_rate.notna()
    has_bowl = df.role.isin(bowl_roles) & df.bowl_rate.notna()
    df["rated"] = has_bat | has_bowl
    # Players with no IPL/T20I history are NOT recommended, but the optimiser still needs a number for the
    # ones already in a squad: use replacement level (30th percentile of rated players of that kind).
    rep_bat = float(df.loc[has_bat, "bat_imp"].quantile(0.30))
    rep_bowl = float(df.loc[has_bowl, "bowl_imp"].quantile(0.30))
    bat_cap, bowl_cap = df.role.isin(bat_roles), df.role.isin(bowl_roles)
    df["bat_imp"] = np.where(bat_cap & ~has_bat & ~df.rated, rep_bat, df.bat_imp)
    df["bowl_imp"] = np.where(bowl_cap & ~has_bowl & ~df.rated, rep_bowl, df.bowl_imp)
    df["impact"] = df.bat_imp + df.bowl_imp
    for col, src, tbl in (("bat_sr", "sr", bat), ("bat_bnd", "bnd_pct", bat), ("bowl_econ", "econ", bowl),
                          ("bowl_wpo", "wkt_per_over", bowl), ("bowl_dot", "dot_pct", bowl)):
        df[col] = [lookup(tbl, p, src) for p in df.pid]
    df["bat_2026"] = [lookup(bat, p, "balls_2026", 0) for p in df.pid]
    df["bowl_2026"] = [lookup(bowl, p, "balls_2026", 0) for p in df.pid]
    df["data_balls"] = df.bat_n.fillna(0) + df.bowl_n.fillna(0)
    df["confidence"] = np.select([~df.rated, df.data_balls >= 600, df.data_balls >= 200],
                                 ["none", "high", "medium"], default="low")

    # unit (what part of the team does he fill)
    def unit(r):
        if r.role == "Wicketkeeper":
            return "Wicketkeeper-batter"
        if r.role == "Batter":
            o = r.bat_order if pd.notna(r.bat_order) else 4.5
            return "Opener / top order" if o <= 3.4 else ("Middle order" if o <= 5.4 else "Finisher")
        if r.role == "Bowler":
            if pd.notna(r.pace_share):
                return "Pace bowler" if r.pace_share >= 0.5 else "Spin bowler"
            return "Bowler"
        return "All-rounder"
    df["unit"] = df.apply(unit, axis=1)
    # batting slot class used by the XI optimiser (only for players who bat for a living)
    def slot(r):
        if r.role == "Bowler":
            return "tail"
        o = r.bat_order if pd.notna(r.bat_order) else (4.5 if r.role != "All-Rounder" else 6.0)
        return "top" if o <= 3.4 else ("mid" if o <= 5.4 else "low")
    df["slot"] = df.apply(slot, axis=1)
    return df, teams


# ---------------------------------------------------------------- XI optimiser
def best_xi(sq: pd.DataFrame):
    """Best XI (max total impact) under IPL-style rules. Returns (value, list of row labels)."""
    n = len(sq)
    if n < 11:
        return -1e9, []
    v = sq["impact"].to_numpy(float)
    ov = sq["overseas"].to_numpy(float)
    role = sq["role"].to_numpy()
    wk = (role == "Wicketkeeper").astype(float)
    bowler = (role == "Bowler").astype(float)
    ar = (role == "All-Rounder").astype(float)
    batcap = np.isin(role, ["Batter", "Wicketkeeper", "All-Rounder"]).astype(float)
    slot = sq["slot"].to_numpy()
    top = (slot == "top").astype(float) * batcap
    mid = (slot == "mid").astype(float) * batcap

    def relaxed(level):
        rows, lo, hi = [], [], []
        def add(a, l, h):
            rows.append(a); lo.append(l); hi.append(h)
        add(np.ones(n), 11, 11)
        add(ov, 0, MAX_OVERSEAS_XI)
        if level < 2:
            add(wk, 1, 11)
            add(bowler + ar, 5, 6)
            add(bowler, 3, 11)
            add(batcap, 6, 8)
            add(top, 0, 3)
            add(top + mid, 0, 5)
        elif level == 2:
            add(wk, 1, 11); add(bowler + ar, 4, 7); add(batcap, 5, 9)
        return rows, lo, hi

    for level in (0, 2, 3):
        rows, lo, hi = relaxed(level)
        res = milp(c=-v, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(n),
                   bounds=Bounds(0, 1))
        if res.success:
            x = res.x > 0.5
            return float(v[x].sum()), list(sq.index[x])
    return -1e9, []


MAX_OVERSEAS_XI = 4


def team_table(players: pd.DataFrame, tshort: str) -> pd.DataFrame:
    return players[(players.src == "squad") & (players.team == tshort)]


# ---------------------------------------------------------------- price model
def fit_price_model(players: pd.DataFrame):
    """Indicative market price from what teams currently pay squad players (log-price on impact + capped)."""
    r = players[(players.src == "squad") & players.rated & players.price.notna()]
    X = np.c_[np.ones(len(r)), r.impact.clip(-10, 60), r.capped.astype(float)]
    y = np.log(r.price.clip(lower=0.3))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()

    def price(impact, capped, base):
        est = np.exp(b[0] + b[1] * np.clip(impact, -10, 60) + b[2] * float(capped))
        return float(max(base, est))
    return price, {"intercept": float(b[0]), "per_run": float(b[1]), "capped": float(b[2]), "r2": float(r2)}


def round_q(x, q=0.25):
    return round(round(x / q) * q, 2)


# ---------------------------------------------------------------- team analysis
def analyse_team(t, players, pool, price_fn):
    squad = team_table(players, t["shortName"])
    purse = float(t["purseRemaining"])
    n, os_n = len(squad), int(squad.overseas.sum())
    slots, os_slots = MAX_SQUAD - n, MAX_OVERSEAS - os_n
    base_v, base_xi = best_xi(squad)
    xi = squad.loc[base_xi]

    # cover scenarios: each XI player unavailable in turn
    scen = []
    for k in base_xi:
        sk = squad.drop(index=k)
        scen.append((k, sk, best_xi(sk)[0]))

    def reserve_after(buying_now: int) -> float:
        return RESERVE_PER_SLOT * max(0, MIN_SQUAD - n - buying_now)

    max_bid_now = max(0.0, purse - reserve_after(1))
    targets = []
    if slots > 0:
        for idx, c in pool.iterrows():
            if not c.rated:
                continue
            if c.overseas and os_slots <= 0:
                continue
            s2 = pd.concat([squad, pool.loc[[idx]]])
            v2, xi2 = best_xi(s2)
            gain = v2 - base_v
            cover = np.mean([best_xi(pd.concat([sk, s2.loc[[idx]]]))[0] - vk for _, sk, vk in scen]) if gain > -1 else 0.0
            value = (1 - INJURY_SHARE) * gain + INJURY_SHARE * cover
            if value < 1.0:
                continue
            mkt = price_fn(c.impact, c.capped, c.base)
            ceiling = min(max_bid_now, max(c.base, price_fn(max(value, 0.0), c.capped, c.base)))
            displaced = [squad.at[i, "name"] for i in base_xi if i not in xi2]
            targets.append({
                "key": c.key, "name": c["name"], "unit": c.unit, "role": c.role, "overseas": bool(c.overseas),
                "nat": c.nat, "capped": bool(c.capped), "base": float(c.base), "age": c.age,
                "impact": round(float(c.impact), 1), "gain": round(float(gain), 1), "cover": round(float(cover), 1),
                "value": round(float(value), 1), "makes_xi": bool(idx in xi2), "displaces": displaced,
                "market": round_q(mkt), "ceiling": round_q(ceiling),
                "affordable": bool(c.base <= max_bid_now),
            })
    targets.sort(key=lambda d: -d["value"])
    return {
        "short": t["shortName"], "name": t["name"], "purse": round(purse, 2), "squad": n, "overseas": os_n,
        "slots_free": slots, "overseas_free": os_slots, "min_to_buy": max(0, MIN_SQUAD - n),
        "reserve": round(reserve_after(1), 2), "max_bid": round(max_bid_now, 2),
        "xi_value": round(base_v, 1),
        "xi": [{"name": xi.at[i, "name"], "unit": xi.at[i, "unit"], "impact": round(float(xi.at[i, "impact"]), 1),
                "overseas": bool(xi.at[i, "overseas"]), "rated": bool(xi.at[i, "rated"])} for i in xi.sort_values("impact").index],
        "targets": targets,
    }


def allocate(teams, players, pool, price_fn, max_rounds=80):
    """Conflict-free projection: every player can go to ONE team. Repeatedly award the (team, player) pair with
    the best gain-per-price among affordable pairs (price = indicative market price), then re-solve that team."""
    state = {}
    for t in teams:
        sq = team_table(players, t["shortName"])
        state[t["shortName"]] = {"squad": sq, "purse": float(t["purseRemaining"]), "plan": [], "spent": 0.0,
                                 "xi": best_xi(sq)}
    taken = set()
    cache = {}   # (team, idx) -> (gain, displaced) valid while that team's squad is unchanged

    def cand_gain(tn, idx):
        key = (tn, idx)
        if key not in cache:
            st = state[tn]
            v2, xi2 = best_xi(pd.concat([st["squad"], pool.loc[[idx]]]))
            base_v, base_xi = st["xi"]
            cache[key] = (v2 - base_v, [st["squad"].at[i, "name"] for i in base_xi if i not in xi2])
        return cache[key]

    for _ in range(max_rounds):
        best = None
        for tn, st in state.items():
            n = len(st["squad"])
            if n >= MAX_SQUAD:
                continue
            os_left = MAX_OVERSEAS - int(st["squad"].overseas.sum())
            for idx, c in pool.iterrows():
                if not c.rated or idx in taken or (c.overseas and os_left <= 0):
                    continue
                cost = round_q(price_fn(c.impact, c.capped, c.base))
                if st["purse"] - st["spent"] - cost < RESERVE_PER_SLOT * max(0, MIN_SQUAD - n - 1):
                    continue
                gain, disp = cand_gain(tn, idx)
                if gain < 3:
                    continue
                score = gain / max(cost, 0.3) ** 0.5
                if best is None or score > best[0]:
                    best = (score, tn, idx, cost, gain, disp)
        if best is None:
            break
        _, tn, idx, cost, gain, disp = best
        st = state[tn]
        c = pool.loc[idx]
        st["plan"].append({"key": c.key, "name": c["name"], "unit": c.unit, "cost": cost, "gain": round(float(gain), 1),
                           "overseas": bool(c.overseas), "displaces": disp})
        st["spent"] += cost
        st["squad"] = pd.concat([st["squad"], pool.loc[[idx]]])
        st["xi"] = best_xi(st["squad"])
        taken.add(idx)
        for k in [k for k in cache if k[0] == tn]:
            del cache[k]
    return {tn: (st["plan"], round(st["spent"], 2), round(st["xi"][0], 1)) for tn, st in state.items()}


def player_records(players: pd.DataFrame, price_fn):
    recs = []
    for _, r in players.iterrows():
        d = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in {
            "key": r.key, "name": r["name"], "team": r.team, "nat": r.nat, "overseas": bool(r.overseas),
            "role": r.role, "unit": r.unit, "capped": bool(r.capped), "age": r.age, "base": r.base,
            "price": r.price, "set": r.set_no, "lot": r.lot_no, "rated": bool(r.rated), "conf": r.confidence,
            "impact": round(float(r.impact), 1), "bat_imp": round(float(r.bat_imp), 1), "bowl_imp": round(float(r.bowl_imp), 1),
            "bat_rate": None if pd.isna(r.bat_rate) else round(float(r.bat_rate), 1),
            "bowl_rate": None if pd.isna(r.bowl_rate) else round(float(r.bowl_rate), 1),
            "sr": None if pd.isna(r.bat_sr) else round(float(r.bat_sr), 1),
            "bnd": None if pd.isna(r.bat_bnd) else round(float(r.bat_bnd), 1),
            "econ": None if pd.isna(r.bowl_econ) else round(float(r.bowl_econ), 2),
            "wpo": None if pd.isna(r.bowl_wpo) else round(float(r.bowl_wpo), 2),
            "dot": None if pd.isna(r.bowl_dot) else round(float(r.bowl_dot), 1),
            "balls": int(r.data_balls),
        }.items()}
        d["market"] = round_q(price_fn(r.impact, r.capped, r.base)) if r.rated and r.src == "pool" else None
        recs.append(d)
    return recs


def main():
    import time
    t0 = time.time()
    forecasts, report, names, _ = am.build_player_forecasts()
    players, teams = build_players(forecasts, names)
    price_fn, price_info = fit_price_model(players)
    pool = players[players.src == "pool"]
    out_teams = []
    for t in teams:
        res = analyse_team(t, players, pool, price_fn)
        out_teams.append(res)
        print(f"{t['shortName']}: XI {res['xi_value']:6.1f}  targets {len(res['targets']):3d}  ({time.time()-t0:.0f}s)")
    alloc = allocate(teams, players, pool, price_fn)
    for res in out_teams:
        plan, spent, xi_after = alloc[res["short"]]
        res["plan"], res["plan_cost"], res["xi_after"] = plan, spent, xi_after
        print(res["short"], f"XI {res['xi_value']} -> {xi_after}  spend {spent}/{res['purse']}", [p["name"] for p in plan])
    payload = {
        "generated": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "rules": {"max_squad": MAX_SQUAD, "max_overseas": MAX_OVERSEAS, "min_squad": MIN_SQUAD,
                  "reserve_per_slot": RESERVE_PER_SLOT, "injury_share": INJURY_SHARE, "matches": MATCHES},
        "model": {k: {"best": v["best"], "train_rows": v["train_rows"], "tests": v["tests"]} for k, v in report.items()},
        "price_model": price_info,
        "teams": out_teams,
        "players": player_records(players, price_fn),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "advisor.json").write_text(json.dumps(payload, default=float))
    print("saved", OUT / "advisor.json", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
