# IHSG OHLCV Data

**Generated:** 2026-01-06 18:56:40
**Source:** Yahoo Finance
**Date Range:** 2015-01-02 to 2025-12-30
**Total Rows:** 2,661

---

## Data Quality Summary

**Validation Status:** PASS

| Check | Status | Details |
|-------|--------|---------|
| Missing Data | ✓ PASS | Max: 0.04% |
| Date Gaps | ✓ PASS | Max gap: 12 days |
| Row Count | ✓ PASS | 2,661 rows |

## Corporate Actions

**Stock Splits Found:** 0
**Dividend Payments Found:** 0

*No stock splits recorded. Note: Pre-2018 data may be incomplete.*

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
        Date  Close_^JKSE  Dividends_^JKSE   High_^JKSE    Low_^JKSE   Open_^JKSE  Stock_Splits_^JKSE  Volume_^JKSE  Stock_Split_Ratio  Dividend_Amount  Has_Corporate_Action  Price_Change_Pct  Large_Price_Jump
0 2015-01-02  5242.564941              0.0  5247.733685  5230.546366  5233.592146                 0.0      38133000                0.0              0.0                 False               NaN             False
1 2015-01-05  5219.791992              0.0  5233.456500  5206.082565  5229.480580                 0.0      44846100                0.0              0.0                 False         -0.434386             False
2 2015-01-06  5168.858398              0.0  5194.600558  5168.858398  5186.001773                 0.0      51516500                0.0              0.0                 False         -0.975778             False
```

### Last 3 rows
```
           Date  Close_^JKSE  Dividends_^JKSE   High_^JKSE    Low_^JKSE   Open_^JKSE  Stock_Splits_^JKSE  Volume_^JKSE  Stock_Split_Ratio  Dividend_Amount  Has_Corporate_Action  Price_Change_Pct  Large_Price_Jump
2658 2025-12-24  8537.911133              0.0  8611.333008  8525.100586  8597.387695                 0.0     280698800                0.0              0.0                 False         -0.545979             False
2659 2025-12-29  8644.255859              0.0  8652.182617  8545.721680  8545.721680                 0.0     334277800                0.0              0.0                 False          1.245559             False
2660 2025-12-30  8646.938477              0.0  8663.667969  8584.865234  8627.400391                 0.0     308173000                0.0              0.0                 False          0.031034             False
```

---


Note: Indonesian market has additional holidays not in standard calendars:
- Eid al-Fitr (Idul Fitri) - typically 1 week closure
- Eid al-Adha (Idul Adha)
- Nyepi (Balinese New Year)
- Independence Day (Aug 17)
- Collective leave days around major holidays
Gaps around these dates are expected and not data quality issues.
