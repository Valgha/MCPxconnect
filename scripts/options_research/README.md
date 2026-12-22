# Options tests on real 1-minute prices

Data (not in this repo, licence CC BY-NC 4.0): huggingface.co/datasets/thetrademarkk/india-index-options-1m, `options/NIFTY/*.parquet`.
Needs `pyarrow==21.0.0` (newer builds are blocked by Smart App Control on this PC).

1. `check_data.py <parquet dir> <index csv dir>`: compares with Angel One index prices (put-call parity, expiry value)
2. `build_grid.py <parquet dir> <grid dir>`: removes duplicate rows, makes one small file per expiry
3. `real_price_test.py <index csv dir> <grid dir> sell|buy`: option selling, or signal-based buying with coin-flip controls

Run with `PYTHONPATH=.` from the project root. The index csv dir holds NIFTY_1m.csv and INDIAVIX_1m.csv.
