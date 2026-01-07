# Loan Growth - Indonesia

## Overview
This dataset contains Indonesia's banking sector loan growth rate (year-over-year), measuring the pace of credit expansion in the economy. Loan growth is a key indicator of economic activity and banking sector health.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `loangrowth2015.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 121 |
| **Date Range** | November 2015 - Present |
| **Frequency** | Monthly |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (d/m/yyyy) | Measurement month |
| `Value` | Float | Loan growth rate (Year-over-Year %) |

## Sample Data
| Date | Value (%) |
|------|-----------|
| 1/11/2015 | 9.8 |
| 1/9/2016 | 6.47 |
| 1/10/2018 | 13.35 |
| 1/9/2019 | 7.89 |

## Key Statistics
- **Range**: ~6% - 13%
- **Historical Average**: ~8-10%
- **Cyclical Pattern**: Follows economic cycles

## Loan Growth Drivers
1. **Economic growth**: Higher GDP → more credit demand
2. **Interest rates**: Lower rates → more borrowing
3. **Commodity prices**: Affects corporate borrowing
4. **Consumer confidence**: Impacts retail loan demand

## Loan Categories
Indonesian bank loans typically include:
- **Working Capital Loans**: ~45-50%
- **Investment Loans**: ~25-30%
- **Consumer Loans**: ~25-30%

## Usage Notes
- Year-over-year growth rate calculation
- Seasonality may affect monthly figures
- OJK/BI may have slightly different reporting methodologies

## Relevance to Stock Analysis

### Banking Sector (BBCA, BBRI, BMRI)
| Loan Growth | Impact |
|-------------|--------|
| High (>10%) | Revenue growth, but watch asset quality |
| Moderate (7-10%) | Healthy sustainable growth |
| Low (<7%) | Margin pressure, economic slowdown signal |

### Cross-Sector Implications
- **Property**: Correlated with mortgage growth
- **Automotive**: Consumer loan demand indicator
- **Infrastructure**: Investment loan expansion

### Key Metrics Relationship
```
Bank Profitability = f(Loan Growth, NIM, Asset Quality)
```

## Warning Signs
- Excessive loan growth (>15%) may indicate overheating
- Sharp decline may signal credit crunch
- Divergence between loan growth and GDP growth needs attention

## Source
Bank Indonesia / Financial Services Authority (OJK)
