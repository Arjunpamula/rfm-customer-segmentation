# Customer Segmentation and RFM Analysis: Where Should Retention Budget Go?

**Tools:** Python (pandas) · Power BI · DAX

**Dataset:** UCI Online Retail II (UK online wholesaler, Dec 2009 to Dec 2011)

---

## 1. Business Question

> **Which customer segments will give the highest return on retention campaigns, and how should the marketing team allocate its budget across them?**

A retailer cannot spend the same amount on every customer. Some customers buy often and will keep buying. Some have gone quiet but used to be valuable. Some are gone for good. This project scores every customer on how recently, how often and how much they buy (RFM), groups them into named segments, and turns that into a recommended budget split.

---

## 2. Headline Findings

| Finding | Number |
|---|---|
| Customers analysed | **5,861** |
| Total revenue | **£17.44M** |
| Revenue from **Champions** | **68.4%** from only **22.1%** of customers |
| Revenue held by **At Risk + Can't Lose Them** | **£569,673** (about 3.3% of total) |
| Highest value per customer among lapsing groups | **Can't Lose Them: £2,610 average**, only 58 customers |
| Lowest value per customer | **Lost: £254 average**, 21.7% of customers but 1.9% of revenue |

**In one sentence:** revenue is highly concentrated in a small group of recent, frequent, high-spending customers, so the retention budget should be spent on the customers who are *slipping away but still worth keeping* (At Risk, Can't Lose Them, Loyal), not on customers who are already safe (Champions) or already lost.

---

## 3. Dashboard Preview

**Page 1: Retention Priority by Customer Segment**

![Page 1](images/page1_rfm_dashboard.png)

**Page 2: Recommended Retention Actions and Budget Split**

![Page 2](images/page2_recommendations.png)

Files: `dashboard/rfm_dashboard.pbix` (Power BI).

---

## 4. Dataset

- **Source:** UCI Machine Learning Repository, *Online Retail II* (also on Kaggle)
- **Size:** about 1.07 million transaction lines
- **Period:** December 2009 to December 2011
- **Business type:** UK-based online retailer selling gift items, many of its customers are wholesalers
- **Columns used:** `Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`

The raw data file is not included in this repository because of its size. Download it from the source above and place it in `data/`.

---

## 5. Method

### Step 1: Data cleaning (pandas)

| Issue found | Action | Why |
|---|---|---|
| About 243,000 rows (about 23%) with no `Customer ID` | Dropped | Anonymous purchases cannot be assigned to a customer segment |
| Cancelled orders (invoice numbers starting with `C`) | Removed | They are returns, not purchases |
| Zero or negative `Quantity` or `Price` | Removed | Adjustments and data errors |
| Non-product stock codes (`POST`, `M`, `D`, `DOT`, `BANK CHARGES`, `C2`, `CRUK`) | Removed | Postage, manual adjustments and charges inflated revenue; one manual entry was worth over £10,000 |
| Very large orders (for example 80,995 units of one item) | **Kept** | The business is a wholesaler, so bulk orders are real behaviour, not errors |
| `Customer ID` stored as float | Converted to integer | Clean identifier |

A `Revenue` column was created as `Quantity × Price`.

```python
df_clean = df.dropna(subset=["Customer ID"]).copy()
df_clean["Customer ID"] = df_clean["Customer ID"].astype(int)
df_clean = df_clean[~df_clean["Invoice"].astype(str).str.startswith("C")]
df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["Price"] > 0)]
df_clean = df_clean[~df_clean["StockCode"].isin(
    ["POST", "M", "D", "DOT", "BANK CHARGES", "C2", "CRUK"])]
df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])
df_clean["Revenue"] = df_clean["Quantity"] * df_clean["Price"]
```

### Step 2: Build RFM metrics (one row per customer)

The snapshot date is one day after the last transaction in the data.

| Metric | Definition |
|---|---|
| **Recency** | Days between the snapshot date and the customer's last purchase (lower is better) |
| **Frequency** | Number of distinct invoices (a 10-item basket counts as one purchase) |
| **Monetary** | Total revenue from the customer |

```python
rfm = df_clean.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "Invoice": "nunique",
    "Revenue": "sum"
}).reset_index()
rfm.columns = ["Customer ID", "Recency", "Frequency", "Monetary"]
```

Result: **5,861 customers**. The median customer buys 3 times and spends about £879, while a few customers spend far more. The maximum is about £609K, so the averages are heavily skewed. That is why quintile scoring is used instead of raw values.

### Step 3: Score each customer 1 to 5

Each metric is split into quintiles. Recency is reversed so that 5 means most recent. `rank(method="first")` is used for Frequency and Monetary because many customers share the same values, which would otherwise cause duplicate-bin errors in `pd.qcut`.

```python
rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1])
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
```

### Step 4: Assign segments (rule-based)

The first version used regex matching on score strings and left **1,202 customers (20%) in an "Other" bucket**. It was replaced with an ordered `if/elif` rule set that covers every possible score combination, so every customer receives a segment and an action.

| Segment | Rule (in priority order) | Meaning |
|---|---|---|
| **Champions** | R ≥ 4, F ≥ 4, M ≥ 4 | Bought recently, often, and spend a lot |
| **Loyal Customers** | F ≥ 4, M ≥ 3 | Frequent, good spenders, less recent |
| **New Customers** | R ≥ 4, F ≤ 2 | Recent first-time or second-time buyers |
| **At Risk** | R ≤ 2, F ≥ 3, M ≥ 3 | Used to buy regularly, now silent |
| **Can't Lose Them** | R ≤ 2, M ≥ 4 | Big spenders who have gone quiet |
| **Lost** | R ≤ 2, F ≤ 2, M ≤ 2 | Low on all three |
| **Needs Attention** | Everything else | Mid-range customers |

```python
def assign_segment(row):
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
    if r >= 4 and f >= 4 and m >= 4:   return "Champions"
    elif f >= 4 and m >= 3:            return "Loyal Customers"
    elif r >= 4 and f <= 2:            return "New Customers"
    elif r <= 2 and f >= 3 and m >= 3: return "At Risk"
    elif r <= 2 and m >= 4:            return "Can't Lose Them"
    elif r <= 2 and f <= 2 and m <= 2: return "Lost"
    else:                              return "Needs Attention"
```

### Step 5: Dashboard (Power BI)

The segmented table was exported to CSV and loaded into Power BI.

**Visuals**
- KPI cards: total revenue, total customers, average revenue per customer, revenue at risk
- Customers by segment (%) and revenue by segment (%), side by side
- Scatter plot of Recency against Monetary, coloured by segment, with a log scale on spend
- Recommended budget table with data bars
- Segment slicer to filter every visual
- A second page with the recommended action and budget for each segment

**Key DAX measures**

```DAX
Total Customers = DISTINCTCOUNT(rfm_segmented[Customer ID])
Total Revenue = SUM(rfm_segmented[Monetary])
Avg Revenue per Customer = DIVIDE([Total Revenue], [Total Customers])
Revenue % = DIVIDE([Total Revenue], CALCULATE([Total Revenue], ALL(rfm_segmented)))
Customer % = DIVIDE([Total Customers], CALCULATE([Total Customers], ALL(rfm_segmented)))
Avg Recency = AVERAGE(rfm_segmented[Recency])
Revenue at Risk = CALCULATE(
    [Total Revenue],
    REMOVEFILTERS(rfm_segmented[Segment]),
    rfm_segmented[Segment] IN {"At Risk", "Can't Lose Them"}
)
```

---

## 6. Results by Segment

| Segment | Customers | % of customers | % of revenue | Avg recency (days) | Avg revenue per customer |
|---|---:|---:|---:|---:|---:|
| Champions | 1,297 | 22.1% | 68.4% | 20 | £9,197 |
| Loyal Customers | 969 | 16.5% | 16.8% | 172 | £3,026 |
| Needs Attention | 1,528 | 26.1% | 7.3% | 161 | £829 |
| New Customers | 451 | 7.7% | 2.4% | 28 | £929 |
| At Risk | 288 | 4.9% | 2.4% | 381 | £1,452 |
| Lost | 1,270 | 21.7% | 1.9% | 467 | £254 |
| Can't Lose Them | 58 | 1.0% | 0.9% | 421 | £2,610 |
| **Total** | **5,861** | **100%** | **100%** | **201** | **£2,975** |

---

## 7. Recommendations and Budget Allocation

**Logic:** retention spend pays off most where a customer is *genuinely at risk of leaving* (high recency) **and** still holds meaningful value. Revenue held alone is not enough, which is why Champions get a small loyalty budget rather than a large retention one.

| Segment | Recommended action | Budget |
|---|---|---:|
| **Loyal Customers** | Loyalty rewards to nudge them toward Champion status | 25% |
| **At Risk** | Targeted win-back email within 2 weeks of lapse | 25% |
| **Can't Lose Them** | Personal outreach with a win-back offer (only 58 customers, so it is cheap to do one by one) | 20% |
| **Needs Attention** | Low-cost automated email, no discounts | 15% |
| **New Customers** | Second-purchase nudge | 10% |
| **Champions** | VIP perks and early access, not discounts, to protect margin | 5% |
| **Lost** | Minimal spend; reactivation is unlikely to pay back | 0% |

**Why this split**
- **Can't Lose Them** has the highest value per customer among the lapsing groups (£2,610) and only 58 people, so personal outreach is cheap relative to the revenue protected.
- **At Risk** holds £418K of historical revenue and is still recoverable if contacted soon.
- **Loyal Customers** are the main source of future Champions, so a modest nudge has good upside.
- **Champions** are already engaged. Discounts here would reduce margin without changing behaviour.
- **Lost** customers have the lowest value per customer and the longest silence, so spend here has the weakest expected return.

---

## 8. Limitations

1. **The budget split is a judgment-based recommendation, not a modelled ROI.** The dataset has no campaign cost, response rate or conversion data, so true return on investment cannot be calculated. The percentages come from reasoning about revenue held, recency and value per customer.
2. **Segment thresholds are rule-based.** The cut-offs (for example R ≤ 2 for "At Risk") are standard RFM conventions, not tuned to this business. Different cut-offs would move some customers between segments.
3. **Quintile scoring is relative.** Scores rank customers against each other, so a "5" means top 20% of this dataset, not an absolute standard.
4. **Wholesale buyers are included.** The business sells to wholesalers, so very large orders are kept. Excluding them would change the Champions group.
5. **Historical data.** The data ends in December 2011, so the findings illustrate a method rather than describe today's market.
6. **Revenue, not profit.** Margins are not available, so a segment with high revenue is not necessarily high profit.

---

## 9. What I Would Do Next

- Add an **illustrative ROI scenario**: assume a win-back rate per segment, apply it to the revenue held, and label it clearly as an assumption.
- Compare the rule-based segments with **K-means clustering** on the RFM scores.
- Add **product category** analysis to see what each segment buys.
- Track **cohort retention** by first-purchase month.
- Test how sensitive the segments are to different thresholds.

---

## 10. Repository Structure

```
rfm-customer-segmentation/
├── README.md
├── main.py                         (cleaning, RFM scoring, segmentation)
├── data/
│   └── online_retail_II.csv        (not included, download from source)
├── output/
│   └── rfm_segmented.csv           (one row per customer with segment)
├── dashboard/
│   └── rfm_dashboard.pbix
└── images/
    ├── page1_rfm_dashboard.png
    └── page2_recommendations.png
```

---

## 11. How to Reproduce

1. Download *Online Retail II* from the UCI repository or Kaggle and place the CSV in `data/`.
2. Install the requirements: `pip install pandas numpy`
3. Run `python main.py` to clean the data, build RFM scores and export `output/rfm_segmented.csv`.
4. Open `rfm_dashboard.pbix` in Power BI Desktop and refresh the data source to point to your copy of `rfm_segmented.csv`.

---

## 12. Skills Demonstrated

- Data cleaning on a 1M-row dataset, including handling missing IDs, returns and non-product records
- RFM feature engineering and quintile scoring in pandas
- Debugging real issues: duplicate bin edges in `qcut`, and a 20% unclassified "Other" bucket
- Rule-based customer segmentation
- Power BI dashboard design with DAX measures, a log-scale scatter plot and slicers
- Turning an analysis into a business recommendation, with its limitations stated

---

## 13. About

**Arjun Pamula**  
B.Tech – Metallurgical and Materials Engineering  
National Institute of Technology, Warangal

[LinkedIn](https://www.linkedin.com/in/arjun-p-1b74a4359/) | [Email](mailto:pamulaarjun2004@gmail.com)

*Dataset: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.*
