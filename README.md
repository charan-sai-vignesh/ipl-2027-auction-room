# Charan's IPL 2027 Auction Room

Unofficial fan project: what each IPL team is short on before the 2027 auction (16 Dec 2026, Goa), who they could bid for, and how much to pay. Not affiliated with the IPL or BCCI; team names and logos belong to their owners.

**Live site:** https://charan-sai-vignesh.github.io/ipl-2027-auction-room/

## Data sources
- Ball-by-ball IPL and T20I results 2022–2026 from the SupeRR Selector Season 2 data pack (not included in this repo).
- Auction pool, base prices, purses and current squads from iplt20.com (public auction pages), snapshot 11 Dec 2026.

## Rebuild
Needs the data-pack CSVs (`ball_by_ball.csv`, `matches.csv`, `competitions.csv`) and the iplt20.com JSON snapshots in `auction_data/`.

```
pip install -r requirements.txt
python auction_advisor.py        # forecast model + XI optimiser -> auction_out/advisor.json
python build_auction_page.py     # -> assets/data.js (read by the pages)
python3 -m http.server 8000      # open http://localhost:8000
```

Forecasts are estimates (correlation with next season about 0.2–0.3), not guarantees. See the "How it works" page.
