# Monthly shares: research and paper trading

Data lives outside the repo (default `~/mcpx-data`) and must never be committed.

1. `git clone --depth 1 --branch data https://github.com/ancap97/NSEDATA4ME nse-daily` and
   `git clone --depth 1 https://github.com/marketcalls/india-index-pit-universe index-members` in that folder.
2. `build_panel.py`, `check_panel.py`, `build_features.py` (each takes the data folder as its argument).
3. Research: `simple_rules.py`, `learning_model.py`, `stress.py`, `final_checks.py`, `no_delivery.py`,
   `delivery_seeds.py`, `start_months.py` (every starting month, held 1 to 3 years),
   `crash_protection.py` (cash below the 200-day average, or two portfolios mixed: no version passed). `replay_paper.py` runs the paper engine over past months and compares it with the backtest.

## Paper trading

    python -m trading_bot shares-paper run      # any evening after 15:45; does whatever is due
    python -m trading_bot shares-paper status
    python -m trading_bot shares-paper trial    # picks now, in a separate throwaway book

- After a month's last session it refreshes about 700 shares from Angel One (about 20 minutes), scores last month's
  forecasts, retrains, and writes the orders. They are filled at the close of the first session after that.
- Two portfolios of 30 shares: `learning` (retrained model) and `strong_steady` (12-month rise / volatility).
- Exchange holidays go in `config/events.yaml`; without them the month end is noticed one session late, which is harmless.
- Results: `reports/shares/report.md` (git-ignored). State: `<data>/share-paper/`.
