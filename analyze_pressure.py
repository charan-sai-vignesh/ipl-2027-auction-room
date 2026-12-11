from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
BALLS_PATH = ROOT / "ball_by_ball.csv"
MATCHES_PATH = ROOT / "matches.csv"
COMPETITIONS_PATH = ROOT / "competitions.csv"

# Cricket run-equivalent penalty for a dismissal: a transparent fixed value used
# consistently for batting and bowler-credit contributions.
WICKET_VALUE = 8.0


def load_and_prepare() -> pd.DataFrame:
    balls = pd.read_csv(BALLS_PATH)
    matches = pd.read_csv(MATCHES_PATH)
    comps = pd.read_csv(COMPETITIONS_PATH)
    comps["season"] = comps["season"].astype(str)
    balls = balls.merge(matches[["match_id", "comp_id", "first_inn_revised_overs",
                                 "second_inn_revised_overs", "revised_target"]],
                        on="match_id", how="left", validate="many_to_one")
    balls = balls.merge(comps[["comp_id", "comp_name", "match_format", "season"]],
                        on="comp_id", how="left", validate="many_to_one")
    # The challenge covers IPL and T20I only. Some non-IPL tournaments are also
    # tagged T20 in the supplied competition file, so keep only IPL among T20s.
    in_scope = balls["match_format"].eq("T20I") | balls["comp_name"].str.match(r"^IPL\s", na=False)
    balls = balls[in_scope & balls["innings"].isin([1, 2])].copy()
    balls["extras_type_norm"] = balls["extras_type"].fillna("").str.lower()
    balls["legal"] = ~balls["extras_type_norm"].isin(["wide", "overstep"])
    balls["batter_faced"] = balls["extras_type_norm"].ne("wide")
    # Runs to the bowling side: batter runs plus extras, with byes/leg-byes included
    # as team runs in the chase state but not charged to the bowler below.
    balls["team_runs"] = balls["runs"] + balls["extras1_runs"] + balls["extras_2_runs"]
    balls["bowler_runs"] = balls["runs"] + np.where(
        balls["extras_type_norm"].isin(["wide", "overstep"]),
        balls["extras1_runs"] + balls["extras_2_runs"], 0)
    balls["batter_out"] = balls["is_wicket"] & balls["dismissed_player_id"].eq(balls["striker_id"])
    credited_types = {"caught", "bowled", "lbw", "stump", "hit wicket"}
    balls["bowler_wicket"] = balls["is_wicket"] & balls["dismissal_type"].fillna("").str.lower().isin(credited_types)
    balls["bat_value"] = balls["runs"] - WICKET_VALUE * balls["batter_out"].astype(int)
    balls["bowl_value"] = -balls["bowler_runs"] + WICKET_VALUE * balls["bowler_wicket"].astype(int)

    balls = balls.sort_values(["match_id", "innings", "overid", "over_ball_num"], kind="stable").copy()
    group = balls.groupby(["match_id", "innings"], sort=False)
    balls["legal_before"] = group["legal"].transform(lambda s: s.cumsum().shift(fill_value=0))
    balls["runs_before"] = group["team_runs"].transform(lambda s: s.cumsum().shift(fill_value=0))
    balls["wickets_before"] = group["is_wicket"].transform(lambda s: s.astype(int).cumsum().shift(fill_value=0))

    def overs_for(row: pd.Series) -> float:
        field = "first_inn_revised_overs" if row["innings"] == 1 else "second_inn_revised_overs"
        value = row[field]
        return float(value) if pd.notna(value) and value > 0 else 20.0

    balls["scheduled_balls"] = balls.apply(overs_for, axis=1).mul(6).round().astype(int)
    balls["balls_remaining"] = (balls["scheduled_balls"] - balls["legal_before"]).clip(lower=0)
    balls["phase"] = np.select(
        [balls["legal_before"] < balls["scheduled_balls"] * 0.30,
         balls["legal_before"] < balls["scheduled_balls"] * 0.75],
        ["powerplay", "middle"], default="death")
    balls["wicket_band"] = pd.cut(balls["wickets_before"], [-1, 2, 5, 10], labels=["0-2", "3-5", "6-10"]).astype(str)

    first_totals = (balls[balls["innings"] == 1].groupby("match_id")["team_runs"].sum() + 1).rename("target")
    balls = balls.merge(first_totals, on="match_id", how="left")
    revised = balls["revised_target"].where(balls["revised_target"].gt(0))
    balls["target"] = np.where(balls["innings"].eq(2) & revised.notna(), revised, balls["target"])
    balls["runs_needed"] = (balls["target"] - balls["runs_before"]).clip(lower=0)
    balls["rrr"] = balls["runs_needed"] / (balls["balls_remaining"].clip(lower=1) / 6)

    # Before each delivery: chase squeeze uses asking rate and wickets; first-innings
    # squeeze uses a late-innings/wickets-lost combination. Both are state-only.
    chase_pressure = balls["innings"].eq(2) & balls["runs_needed"].gt(0) & (
        balls["rrr"].ge(9.0) |
        (balls["rrr"].ge(7.5) & balls["wickets_before"].ge(5)) |
        ((balls["balls_remaining"] <= 12) & (balls["runs_needed"] >= 18))
    )
    first_innings_pressure = balls["innings"].eq(1) & (
        ((balls["balls_remaining"] <= 30) & (balls["wickets_before"] >= 4)) |
        ((balls["balls_remaining"] <= 12) & (balls["wickets_before"] >= 2))
    )
    balls["pressure"] = chase_pressure | first_innings_pressure
    return balls


def add_player_baseline(frame: pd.DataFrame, player_col: str, exposure_col: str, value_col: str,
                        prefix: str) -> pd.DataFrame:
    keys = ["match_format", "season", "innings", "phase", "wicket_band"]
    # Keep illegal bowling deliveries in the run-concession numerator while
    # weighting their exposure as zero legal balls. Batter wides carry no batter
    # value and are excluded from faced-ball denominators.
    include_event = pd.Series(True, index=frame.index) if player_col == "bowler_id" else frame[exposure_col].gt(0)
    nonpressure = frame[~frame["pressure"] & include_event].copy()
    pressure = frame[frame["pressure"] & include_event].copy()

    # Player's usual level in the same format, season, innings type, phase and
    # wickets-in-hand band; shrink small cells toward their format-season baseline.
    overall = (nonpressure.groupby(["match_format", "season", player_col])
               .agg(own_all=(value_col, "sum"), own_all_n=(exposure_col, "sum")))
    overall["own_all_rate"] = overall["own_all"] / overall["own_all_n"].replace(0, np.nan)
    cells = (nonpressure.groupby(keys + [player_col])
             .agg(own_cell=(value_col, "sum"), own_cell_n=(exposure_col, "sum")))
    cohort = nonpressure.groupby(keys).agg(cohort_sum=(value_col, "sum"), cohort_n=(exposure_col, "sum"))
    cells = cells.join(overall[["own_all_rate"]], on=["match_format", "season", player_col])
    cells = cells.join(cohort, on=keys)
    fallback = cells["own_all_rate"].fillna(cells["cohort_sum"] / cells["cohort_n"].replace(0, np.nan))
    cells["baseline"] = ((cells["own_cell"] + 30 * fallback) / (cells["own_cell_n"] + 30)).where(
        cells["own_cell_n"].notna(), fallback)
    # If no player/context cell exists, use the cohort context mean.
    cells = cells.reset_index()[keys + [player_col, "baseline"]]
    pressure = pressure.merge(cells, on=keys + [player_col], how="left", validate="many_to_one")
    if pressure["baseline"].isna().any():
        cohort_rate = (cohort["cohort_sum"] / cohort["cohort_n"].replace(0, np.nan)).rename("cohort_rate").reset_index()
        pressure = pressure.merge(cohort_rate, on=keys, how="left", validate="many_to_one")
        pressure["baseline"] = pressure["baseline"].fillna(pressure["cohort_rate"])
    pressure["delta"] = pressure[value_col] - pressure["baseline"] * pressure[exposure_col]
    pressure["weighted_exposure"] = pressure[exposure_col]

    group_cols = [player_col, "striker_name" if player_col == "striker_id" else "bowler_name"]
    summary = (pressure.groupby(group_cols)
               .agg(pressure_exposure=("weighted_exposure", "sum"),
                    pressure_value=(value_col, "sum"),
                    expected_usual=("baseline", lambda x: 0.0),
                    delta_sum=("delta", "sum"),
                    formats=("match_format", lambda x: ", ".join(sorted(x.unique()))))
               .drop(columns="expected_usual"))
    # Weighted expected contribution and observed values for interpretable tables.
    expected = pressure.assign(expected=pressure["baseline"] * pressure["weighted_exposure"]).groupby(player_col).expected.sum()
    summary["expected_usual"] = expected
    summary["pressure_performance_per_100"] = summary["pressure_value"] / summary["pressure_exposure"] * 100
    summary["usual_per_100"] = summary["expected_usual"] / summary["pressure_exposure"] * 100
    summary["lift_per_100"] = summary["delta_sum"] / summary["pressure_exposure"] * 100
    summary["shrinkage"] = summary["pressure_exposure"] / (summary["pressure_exposure"] + 80)
    match_deltas = (pressure.groupby([player_col, "match_id"])
                    .agg(match_delta=("delta", "sum"), match_exp=("weighted_exposure", "sum")))
    match_deltas = match_deltas[match_deltas["match_exp"] > 0]
    match_deltas["match_lift"] = match_deltas["match_delta"] / match_deltas["match_exp"] * 100
    consistency = match_deltas.groupby(level=0).match_lift.apply(lambda x: (x > 0).mean())
    appearances = match_deltas.groupby(level=0).size().rename("pressure_matches")
    summary = summary.join(appearances)
    summary["positive_match_share"] = consistency
    summary["rating"] = summary["lift_per_100"] * summary["shrinkage"] * (0.75 + 0.25 * summary["positive_match_share"])
    summary["rating"] = summary["rating"].round(2)
    summary = summary.reset_index().rename(columns={player_col: "player_id", group_cols[1]: "player_name"})

    extra = pressure.groupby(player_col).agg(
        pressure_runs=("runs", "sum"),
        pressure_outs=("batter_out", "sum") if player_col == "striker_id" else ("bowler_wicket", "sum"),
        pressure_conceded=("bowler_runs", "sum") if player_col == "bowler_id" else ("runs", "sum"),
        pressure_legal_balls=("legal", "sum"),
    ).reset_index().rename(columns={player_col: "player_id"})
    summary = summary.merge(extra, on="player_id", how="left")
    summary["positive_match_share"] = (summary["positive_match_share"] * 100).round(1)
    summary["lift_per_100"] = summary["lift_per_100"].round(2)
    summary["pressure_performance_per_100"] = summary["pressure_performance_per_100"].round(2)
    summary["usual_per_100"] = summary["usual_per_100"].round(2)
    return summary


def main() -> None:
    balls = load_and_prepare()
    bat = add_player_baseline(balls, "striker_id", "batter_faced", "bat_value", "bat")
    bowl = add_player_baseline(balls, "bowler_id", "legal", "bowl_value", "bowl")
    bat = bat[(bat.pressure_exposure >= 50) & (bat.pressure_matches >= 3)].sort_values("rating", ascending=False).copy()
    bowl = bowl[(bowl.pressure_exposure >= 60) & (bowl.pressure_matches >= 3)].sort_values("rating", ascending=False).copy()
    bat.insert(0, "rank", range(1, len(bat) + 1))
    bowl.insert(0, "rank", range(1, len(bowl) + 1))
    bat.to_csv(ROOT / "batter_pressure_rankings.csv", index=False)
    bowl.to_csv(ROOT / "bowler_pressure_rankings.csv", index=False)
    summary = {
        "delivery_rows_selected": len(balls),
        "matches_selected": balls.match_id.nunique(),
        "pressure_deliveries": int(balls.pressure.sum()),
        "pressure_matches": int(balls.loc[balls.pressure, "match_id"].nunique()),
        "formats": balls.match_format.value_counts().to_dict(),
        "batters_eligible": len(bat),
        "bowlers_eligible": len(bowl),
    }
    print(summary)
    print("\nTOP BATTERS")
    print(bat.head(10)[["rank", "player_name", "pressure_exposure", "pressure_matches", "pressure_performance_per_100", "usual_per_100", "lift_per_100", "positive_match_share", "rating"]].to_string(index=False))
    print("\nTOP BOWLERS")
    print(bowl.head(10)[["rank", "player_name", "pressure_exposure", "pressure_matches", "pressure_performance_per_100", "usual_per_100", "lift_per_100", "positive_match_share", "rating"]].to_string(index=False))

if __name__ == "__main__":
    main()
