# Consumer Price Index (CPI) - Indonesia

## Overview
This dataset contains Indonesia's Consumer Price Index (CPI), which measures the average change over time in the prices paid by urban consumers for a market basket of consumer goods and services.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `consumerpriceindex2020_cleaned.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 313 |
| **Date Range** | January 2000 - Present |
| **Frequency** | Monthly |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (yyyy-mm-dd) | Measurement month |
| `CPI` | Float | Consumer Price Index value |

## Sample Data
| Date | CPI |
|------|-----|
| 2000-01-01 | 205.12 |
| 2001-01-01 | 222.10 |
| 2002-01-01 | 254.12 |
| 2003-01-01 | 276.33 |
| 2004-01-01 | 110.45 |

## Data Notes
- **Base Year Change**: There appears to be a base year rebasing around 2004 (values drop from ~287 to ~110)
- Common practice to rebase CPI periodically for easier interpretation
- Different base years use different reference points (e.g., 2007=100, 2012=100, 2018=100)

## CPI Interpretation
- CPI measures price level changes over time
- **Increasing CPI**: Indicates inflation (rising prices)
- **Decreasing CPI**: Indicates deflation (falling prices)
- Year-over-year change represents inflation rate

## Usage Notes
- Date format differs from other files (ISO format: yyyy-mm-dd)
- Contains longer historical data (from 2000)
- Be aware of base year changes when analyzing trends

## Relevance to Stock Analysis
- **Real returns**: Adjust nominal stock returns using CPI
- **Sector impact**: 
  - Consumer staples often maintain pricing power during high CPI
  - Discretionary spending affected by high inflation
- **Monetary policy**: High CPI may trigger interest rate increases

## Source
Indonesia Statistics Bureau (BPS - Badan Pusat Statistik)
