# BBCA OHLCV Data

**Generated:** 2026-01-06 18:56:32
**Source:** Yahoo Finance
**Date Range:** 2015-01-02 to 2025-12-30
**Total Rows:** 2,712

---

## Data Quality Summary

**Validation Status:** PASS

| Check | Status | Details |
|-------|--------|---------|
| Missing Data | ✓ PASS | Max: 0.04% |
| Date Gaps | ✓ PASS | Max gap: 12 days |
| Row Count | ✓ PASS | 2,712 rows |

## Corporate Actions

**Stock Splits Found:** 2
**Dividend Payments Found:** 44

### Stock Splits

| Date | Split Ratio |
|------|-------------|
| 2008-01-28 | 2.0:1 |
| 2021-10-13 | 5.0:1 |

### Dividends (last 10)

| Date | Amount (IDR) |
|------|--------------|
| 2021-04-08 | 86 |
| 2021-11-17 | 25 |
| 2022-03-28 | 120 |
| 2022-12-02 | 35 |
| 2023-03-29 | 170 |
| 2023-12-04 | 42 |
| 2024-03-25 | 228 |
| 2024-11-21 | 50 |
| 2025-03-21 | 250 |
| 2025-12-03 | 55 |

## Column Descriptions

| Column | Description |
|--------|-------------|
| Date | Trading date |
| Open | Opening price (IDR) |
| High | Highest price during session (IDR) |
| Low | Lowest price during session (IDR) |
| Close | Closing price (IDR) |
| Adj_Close | Adjusted close (factors in splits/dividends) |
| Volume | Number of shares traded |
| Stock_Split_Ratio | Split ratio on this date (0 if none) |
| Dividend_Amount | Dividend paid on this date (0 if none) |
| Has_Corporate_Action | True if split or dividend occurred |
| Large_Price_Jump | True if >50% price change |
| Price_Change_Pct | Day-over-day price change % |

## Sample Data

### First 3 rows
```
        Date  Close_BBCA.JK  Dividends_BBCA.JK  High_BBCA.JK  Low_BBCA.JK  Open_BBCA.JK  Stock_Splits_BBCA.JK  Volume_BBCA.JK  Stock_Split_Ratio  Dividend_Amount  Has_Corporate_Action  Price_Change_Pct  Large_Price_Jump
0 2015-01-02    2156.951416                0.0   2165.106242  2144.719177   2165.106242                   0.0        29302500                0.0              0.0                 False               NaN             False
1 2015-01-05    2152.873291                0.0   2152.873291  2140.641056   2144.718468                   0.0        25434500                0.0              0.0                 False         -0.189069             False
2 2015-01-06    2136.562988                0.0   2152.872629  2120.253347   2120.253347                   0.0        48681500                0.0              0.0                 False         -0.757606             False
```

### Last 3 rows
```
           Date  Close_BBCA.JK  Dividends_BBCA.JK  High_BBCA.JK  Low_BBCA.JK  Open_BBCA.JK  Stock_Splits_BBCA.JK  Volume_BBCA.JK  Stock_Split_Ratio  Dividend_Amount  Has_Corporate_Action  Price_Change_Pct  Large_Price_Jump
2709 2025-12-26         8025.0                0.0        8025.0       8025.0        8025.0                   0.0               0                0.0              0.0                 False          0.000000             False
2710 2025-12-29         8025.0                0.0        8025.0       7950.0        8025.0                   0.0        78399400                0.0              0.0                 False          0.000000             False
2711 2025-12-30         8075.0                0.0        8175.0       7950.0        7950.0                   0.0       101995600                0.0              0.0                 False          0.623053             False
```

---


Note: Indonesian market has additional holidays not in standard calendars:
- Eid al-Fitr (Idul Fitri) - typically 1 week closure
- Eid al-Adha (Idul Adha)
- Nyepi (Balinese New Year)
- Independence Day (Aug 17)
- Collective leave days around major holidays
Gaps around these dates are expected and not data quality issues.
