# Lending Facility Rate - Indonesia

## Overview
This dataset contains Bank Indonesia's Lending Facility Rate, which is the interest rate charged to commercial banks when they borrow short-term funds from Bank Indonesia. It serves as the upper bound of the interest rate corridor.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `lendingfacilityrate2015.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 122 |
| **Date Range** | December 2015 - Present |
| **Frequency** | Monthly |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (d/m/yyyy) | Effective month |
| `Value` | Float | Lending Facility Rate (%) |

## Sample Data
| Date | Value (%) |
|------|-----------|
| 1/12/2015 | 8.00 |
| 1/8/2016 | 6.00 |
| 1/9/2017 | 5.00 |
| 1/11/2018 | 6.75 |

## Interest Rate Corridor System
Bank Indonesia operates an interest rate corridor with three key rates:

| Rate | Position | Purpose |
|------|----------|---------|
| **Lending Facility** | Ceiling | Rate for bank borrowing from BI |
| **BI7DRR** | Middle | Policy benchmark rate |
| **Deposit Facility** | Floor | Rate for bank deposits at BI |

### Typical Spread
- Lending Facility is typically **BI7DRR + 0.75%** to **BI7DRR + 1.0%**
- Creates upper bound for interbank rates

## Purpose of Lending Facility
1. **Liquidity management**: Provide emergency liquidity to banks
2. **Interest rate control**: Cap on overnight interbank rates
3. **Monetary transmission**: Support policy rate effectiveness

## Usage Notes
- Banks typically avoid borrowing at this rate (penalty rate)
- Rate changes usually follow BI7DRR adjustments
- Data may show duplicate dates when rates change mid-month

## Relevance to Stock Analysis

### Banking Sector Impact
- **Cost of funding**: Represents maximum emergency funding cost
- **Liquidity stress indicator**: Increased usage signals banking stress
- **NIM calculation**: Affects bank profitability models

### Market Implications
- High utilization of lending facility suggests liquidity tightness
- Changes often coincide with BI policy rate changes
- Important for understanding banking sector health

## Source
Bank Indonesia (www.bi.go.id)
