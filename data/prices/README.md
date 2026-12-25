# Observed price data

The two price files are not stored in this repository, because the prices belong to AEMO and Elexon. Only the observed-price test needs them. Its saved results are in `results/markets.json`, so the tables, the figure, the tests and `make verify` all work without the files.

| File | Content | Period | Time |
|---|---|---|---|
| `nem_halfhourly_rrp.csv.gz` | Regional reference price, five NEM regions, A$/MWh, mean of six 5-minute prices | Oct 2021 to Jun 2026 | Interval start, AEST (UTC+10) |
| `gb_halfhourly_mid.csv.gz` | Market Index price, APX provider, GBP/MWh | Oct 2021 to Dec 2025 | Interval start, UTC |

## Rebuilding the files

```bash
git clone https://github.com/yasminshawani/DATA6000
git clone https://github.com/Vidthya/uk-battery-storage
python -m pip install pandas
python src/build_price_data.py DATA6000 uk-battery-storage
make markets
```

The files behind the published results have these SHA-256 checksums. A rebuilt file should match; if it does not, a source has changed.

```
89dda65c47499295d6d4aa650114a47d4c7ab5b46b741c03b9ef38dbc96ed342  nem_halfhourly_rrp.csv.gz
860c199f4282cb31dd35b22b768df861cba31810a7e33d24c2a47499fc8ed5e7  gb_halfhourly_mid.csv.gz
```

## Sources and terms

- **Australia.** © Australian Energy Market Operator (AEMO), aggregated price and demand data, used under AEMO's copyright permissions with attribution. Obtained from the public copy at https://github.com/yasminshawani/DATA6000 (commit `efb48187`).
- **Great Britain.** Contains BMRS data © Elexon Limited copyright and database right 2026. Obtained from the cached Insights API responses at https://github.com/Vidthya/uk-battery-storage (commit `a5276c60`).

The MIT licence of this repository covers the code, not these data.

## Checks made

- **Australia:** no missing or duplicate 5-minute intervals. Monthly means match https://github.com/ZC-ANZ/aemo-historical-prices to the cent in all 265 region-months that are complete there. Monthly counts of negative daytime prices match https://github.com/cutout-z/aemo-negative-prices exactly in all 285 region-months.
- **Great Britain:** identical to https://github.com/alexrodierl/BatteryStorageOptimisation in all 52,576 shared half-hours and to https://github.com/blakenimmo/uk-power-price-model in all 17,509. 61 of 74,544 half-hours had no trade. Gaps of up to one hour are interpolated; longer ones use the price 24 hours earlier.
