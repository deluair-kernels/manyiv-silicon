# Empirical inputs

Verified on 2026-12-31. SHA-256 values identify the exact snapshots. The repository MIT license covers the code. Upstream terms apply to the data.

## SIPP 1991

[Public SIPP extract](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) used for the [401(k) example](https://docs.doubleml.org/stable/api/generated/doubleml.datasets.fetch_401K.html). The staged `sipp1991_401k.csv` is copied verbatim. All 9,915 rows and 14 columns match the Stata file in order and numeric value, checked with pandas read_stata and NumPy array equality.

| File | SHA-256 |
|---|---|
| sipp1991_401k.csv | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| upstream sipp1991.dta | `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2` |

## Kenneth R. French Data Library

[49 Industry Portfolios](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), [daily ZIP](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip), October 2026 CRSP vintage. The staged CSV contains 6,748 rows from 2000-01-03 through 2026-10-30 and 50 columns including the date. All dates and trimmed names match the daily value-weighted section. The maximum absolute difference from ZIP percentages multiplied by 0.01 is 2.78e-17. No missing returns. Compressed with gzip -n.

| File | SHA-256 |
|---|---|
| ff49_daily_2000_2026.csv.gz | `4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33` |
| ff49_daily_2000_2026.csv | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| upstream 49_Industry_Portfolios_daily_CSV.zip | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
