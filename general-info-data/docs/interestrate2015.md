# BI Interest Rate (BI7DRR) - Indonesia

## Overview
This dataset contains Bank Indonesia's benchmark interest rate, known as BI 7-Day Reverse Repo Rate (BI7DRR). This is the primary monetary policy rate used by Bank Indonesia to manage inflation and economic stability.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `interestrate2015.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 123 |
| **Date Range** | December 2015 - Present |
| **Frequency** | Per BI Board Meeting (monthly) |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (d/m/yyyy) | BI Board of Governors Meeting date |
| `Value` | Float | BI7DRR interest rate (%) |

## Sample Data
| Date | Value (%) |
|------|-----------|
| 17/12/2015 | 7.50 |
| 21/4/2016 | 5.50 |
| 22/9/2016 | 5.00 |
| 15/11/2018 | 6.00 |
| 24/10/2019 | 5.00 |

## Policy Rate History
- **Pre-Aug 2016**: BI Rate was the benchmark
- **Aug 2016 onwards**: Transitioned to BI7DRR
- **Rate Easing Cycle**: 2016-2017 (7.5% → 4.25%)
- **Rate Hiking Cycle**: 2018 (4.25% → 6.0%)
- **Rate Easing Cycle**: 2019-2020

## Key Statistics
- **Historical Range** (in dataset): 4.25% - 7.50%
- **Meeting Frequency**: Monthly (Board of Governors)
- **Announcement**: Typically 3rd week of the month

## Monetary Policy Framework
Bank Indonesia's primary objectives:
1. **Price Stability**: Maintain inflation within target
2. **Exchange Rate Stability**: Manage IDR volatility
3. **Financial System Stability**: Support banking sector health

## Usage Notes
- Dates represent BI Board Meeting dates (not month-end)
- Rate changes typically announced same day as meeting
- Forward guidance often provided in BI statements

## Relevance to Stock Analysis

### Sector Sensitivity to Interest Rates
| Sector | Rate Increase | Rate Decrease |
|--------|---------------|---------------|
| Banking | ↑ NIM expansion | ↓ NIM compression |
| Property | ↓ Higher mortgage costs | ↑ Lower mortgage costs |
| Consumer | ↓ Reduced spending | ↑ Increased spending |
| Utilities | ↓ Higher financing costs | ↑ Lower financing costs |

### Investment Strategy
- **Anticipate rate decisions**: Monitor inflation and BI statements
- **Sector rotation**: Shift allocation based on rate cycle
- **Bond vs Equity**: Higher rates favor short-duration bonds

## Source
Bank Indonesia (www.bi.go.id)
