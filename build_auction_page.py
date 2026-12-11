"""Turn auction_out/advisor.json into assets/data.js (loaded by index/team/pool/how pages).

Adds, per team: role-by-role strength vs the league (so the pages can say what is strong / thin / missing),
team colours and logo path, and for every pool player the teams that benefit most from him.
"""
from pathlib import Path
import json
import math

root = Path(__file__).resolve().parent
d = json.loads((root / "auction_out" / "advisor.json").read_text())

# (primary, text-on-primary, accent)
COLOURS = {
    "CSK": ("#F9CD05", "#16305A", "#17488A"), "DC": ("#1F3C88", "#FFFFFF", "#EF3B3B"),
    "GT": ("#0B1D34", "#FFFFFF", "#BD9E5E"), "KKR": ("#3A225D", "#FFFFFF", "#F2C028"),
    "LSG": ("#AA003B", "#FFFFFF", "#F1A348"), "MI": ("#004B8D", "#FFFFFF", "#D1AB3E"),
    "PBKS": ("#D52027", "#FFFFFF", "#FFDEAD"), "RR": ("#ED1164", "#FFFFFF", "#26235E"),
    "RCB": ("#121212", "#FFFFFF", "#D6272E"), "SRH": ("#F26522", "#141414", "#141414"),
}
# how many players of each kind a side really leans on
SLOTS = {"Opener / top order": 2, "Middle order": 2, "Finisher": 1, "Wicketkeeper-batter": 1,
         "Pace bowler": 3, "Spin bowler": 2, "All-rounder": 2}
FILL = -3.0   # a missing player is counted as slightly below an average player

players = d["players"]
squad = [p for p in players if p["key"].startswith("squad:")]
pool = [p for p in players if p["key"].startswith("pool:")]
for p in squad + pool:
    if p["unit"] == "Bowler":
        p["unit"] = "Pace bowler"

teams = d["teams"]
role = {t["short"]: {} for t in teams}
for t in teams:
    mine = [p for p in squad if p["team"] == t["short"]]
    for unit, n in SLOTS.items():
        ps = sorted([p for p in mine if p["unit"] == unit], key=lambda p: -p["impact"])
        top = ps[:n]
        score = sum(p["impact"] for p in top) + FILL * (n - len(top))
        role[t["short"]][unit] = {
            "n": len(ps), "need": n, "score": round(score, 1),
            "names": [{"name": p["name"], "impact": p["impact"], "rated": p["rated"]} for p in top],
        }
for unit in SLOTS:
    order = sorted(teams, key=lambda t: -role[t["short"]][unit]["score"])
    scores = [role[t["short"]][unit]["score"] for t in teams]
    med = sorted(scores)[len(scores) // 2]
    for i, t in enumerate(order, 1):
        r = role[t["short"]][unit]
        r["rank"], r["league_median"] = i, med
        if r["n"] < math.ceil(r["need"] / 2):
            r["label"] = "Missing"
        else:
            r["label"] = "Strong" if i <= 3 else ("Okay" if i <= 7 else "Thin")

by_strength = sorted(teams, key=lambda t: -t["xi_value"])
top_xi = by_strength[0]["xi_value"]
for i, t in enumerate(by_strength, 1):
    t["strength_rank"] = i
    t["strength_pct"] = round(100 * t["xi_value"] / top_xi)
    c = COLOURS[t["short"]]
    t["colour"], t["ink"], t["accent"] = c
    t["logo"] = f"assets/logos/{t['short']}.svg"
    t["roles"] = role[t["short"]]
    # roles to flag: missing/thin where the auction actually offers a fix
    best = {}
    for x in t["targets"]:
        u = "Pace bowler" if x["unit"] == "Bowler" else x["unit"]
        best[u] = max(best.get(u, 0), x["value"])
    t["best_fix"] = best
    flagged = [(u, r) for u, r in t["roles"].items() if r["label"] in ("Missing", "Thin")]
    flagged.sort(key=lambda ur: (ur[1]["label"] != "Missing", -best.get(ur[0], 0)))
    t["short_on"] = [u for u, r in flagged if best.get(u, 0) >= 3][:3]
    t["strong_at"] = [u for u, r in sorted(t["roles"].items(), key=lambda ur: ur[1]["rank"]) if r["label"] == "Strong"][:2]
    for x in t["targets"]:
        if x["unit"] == "Bowler":
            x["unit"] = "Pace bowler"

# which teams gain most from each pool player
fit = {}
for t in teams:
    for x in t["targets"]:
        fit.setdefault(x["key"], []).append((t["short"], x["value"]))
for p in pool:
    p["best_for"] = [[s, round(v, 1)] for s, v in sorted(fit.get(p["key"], []), key=lambda a: -a[1])[:3]]

d["role_units"] = list(SLOTS)
(root / "assets").mkdir(exist_ok=True)
(root / "assets" / "data.js").write_text("window.ADV=" + json.dumps(d, separators=(",", ":")) + ";")
print("wrote assets/data.js")
for t in by_strength:
    print(t["strength_rank"], t["short"], t["xi_value"], "short on:", t["short_on"], "| strong:", t["strong_at"])
