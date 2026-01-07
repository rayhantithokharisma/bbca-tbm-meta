# Money Supply M0 - Indonesia

## Overview
This dataset contains Indonesia's M0 money supply (also known as monetary base or reserve money). M0 is the most liquid form of money and represents the total currency in circulation plus commercial bank reserves held at Bank Indonesia.

## File Information
| Property | Value |
|----------|-------|
| **Filename** | `moneysupplym02015.csv` |
| **Format** | CSV |
| **Columns** | 2 |
| **Records** | 121 |
| **Date Range** | October 2015 - Present |
| **Frequency** | Monthly |

## Data Schema
| Column | Data Type | Description |
|--------|-----------|-------------|
| `Date` | Date (d/m/yyyy) | Measurement month |
| `Value` | Float | M0 money supply (in Billion IDR) |

## Sample Data
| Date | Value (Billion IDR) |
|------|---------------------|
| 1/10/2015 | 435,065.11 |
| 1/6/2016 | 511,294.54 |
| 1/12/2017 | 586,576.33 |
| 1/5/2019 | 675,635.19 |

## M0 Components
M0 (Monetary Base) consists of:
1. **Currency in Circulation**: Physical banknotes and coins
2. **Bank Reserves**: Commercial bank deposits at Bank Indonesia

## Money Supply Hierarchy
```
M0 (Monetary Base) ⊂ M1 ⊂ M2
```

| Measure | Components |
|---------|------------|
| M0 | Currency + Bank Reserves at BI |
| M1 | M0 + Demand Deposits |
| M2 | M1 + Time & Savings Deposits |

## Seasonal Patterns
M0 typically increases during:
- **Eid al-Fitr**: Cash withdrawals for THR and holiday spending
- **Year-end**: Bonus payments and holiday season
- **Chinese New Year**: Increased cash demand

## Usage Notes
- Values in Billion Indonesian Rupiah (IDR)
- Sharp spikes often coincide with festive periods
- BI manages M0 through open market operations

## Relevance to Stock Analysis

### Monetary Policy Indicator
- **Expansion**: M0 growth signals liquidity injection
- **Contraction**: M0 decline indicates tightening
- **Velocity**: M0 changes affect money multiplier

### Market Implications
| M0 Trend | Market Impact |
|----------|---------------|
| Rapid growth | Inflationary pressure, potential currency weakness |
| Stable growth | Healthy monetary conditions |
| Contraction | Liquidity tightening, potential credit crunch |

### Asset Class Effects
- **Equities**: Excess liquidity often supports stock prices
- **Bonds**: M0 growth may lead to inflation, hurting bonds
- **Currency**: Rapid M0 growth can weaken IDR

## Source
Bank Indonesia (www.bi.go.id)
