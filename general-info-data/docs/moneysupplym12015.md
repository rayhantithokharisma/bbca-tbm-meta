# Money Supply M1 - Indonesia

## Overview
This dataset contains Indonesia's M1 money supply (narrow money). M1 represents the most readily accessible money for spending and includes currency in circulation plus demand deposits at commercial banks.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `moneysupplym12015.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 121 |
| **Date Range** | October 2015 - Present |
| **Frequency** | Monthly |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (d/m/yyyy) | Measurement month |
| `Value` | Float | M1 money supply (in Billion IDR) |

## Sample Data
| Date | Value (Billion IDR) |
|------|---------------------|
| 1/10/2015 | 1,036,310.70 |
| 1/6/2016 | 1,184,328.90 |
| 1/12/2017 | 1,390,807.00 |
| 1/6/2019 | 1,513,519.70 |

## M1 Components
M1 (Narrow Money) consists of:
1. **Currency in Circulation**: Banknotes and coins held by the public
2. **Demand Deposits**: Checking accounts at commercial banks
3. **Traveler's Checks** (minimal amount)

## Comparison: M0 vs M1
| Aspect | M0 | M1 |
|--------|----|----|
| Size | Smaller | Larger |
| Components | Currency + Bank reserves | Currency + Demand deposits |
| Liquidity | Highest | Very High |
| Policy control | Direct BI control | Indirect through banking |

## Money Multiplier
The relationship between M0 and M1 is expressed through the money multiplier:
```
Money Multiplier = M1 / M0
```
- Higher multiplier indicates more efficient banking system
- Lower multiplier suggests banks holding excess reserves

## Seasonal Patterns
M1 typically shows:
- **Monthly variation**: End-of-month increases (salary payments)
- **Festive spikes**: Ramadan, Eid, Christmas periods
- **Year-end increases**: Bonus payments

## Usage Notes
- Values in Billion Indonesian Rupiah (IDR)
- Larger than M0 by a factor of ~2-2.5x
- Key indicator for transaction demand

## Relevance to Stock Analysis

### Economic Activity Indicator
- **Rising M1**: Indicates increased transaction demand, economic activity
- **Falling M1**: May signal economic slowdown
- **Growth rate**: Compare with GDP growth for insights

### Sector Implications
| M1 Trend | Sector Impact |
|----------|---------------|
| High growth | Retail, consumer discretionary benefit |
| Low growth | Defensive sectors may outperform |
| Stable growth | Supportive of overall market |

### Trading Implications
- M1 velocity changes affect spending patterns
- Rapid M1 growth may precede inflation
- Monitor alongside credit growth metrics

## Source
Bank Indonesia (www.bi.go.id)
