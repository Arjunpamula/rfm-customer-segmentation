import pandas as pd

df = pd.read_csv("data/online_retail_II.csv", encoding="ISO-8859-1")

# Quick shape and sanity check
print(df.shape)
print(df.info())
print(df.head())
print(df.isnull().sum())
print(df["Country"].value_counts().head())

# 1. Drop rows with no Customer ID — can't segment anonymous transactions
df_clean = df.dropna(subset=["Customer ID"]).copy()

# 2. Cast Customer ID to int (it's currently a float like 13085.0)
df_clean["Customer ID"] = df_clean["Customer ID"].astype(int)

# 3. Remove cancelled orders — these show up as Invoice numbers starting with 'C'
df_clean = df_clean[~df_clean["Invoice"].astype(str).str.startswith("C")]

# 4. Remove non-positive Quantity or Price (returns, adjustments, data errors)
df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["Price"] > 0)]

# 5. Convert InvoiceDate to a proper datetime
df_clean["InvoiceDate"] = pd.to_datetime(df_clean["InvoiceDate"])

# 6. Create the Revenue column you'll need for the Monetary metric later
df_clean["Revenue"] = df_clean["Quantity"] * df_clean["Price"]

# Sanity check
print(df_clean.shape)
print(df_clean.isnull().sum())
print(df_clean["Revenue"].describe())

# Look at the top 10 revenue-generating single transactions
print(df_clean.sort_values("Revenue", ascending=False).head(10)[["Invoice", "StockCode", "Description", "Quantity", "Price", "Revenue"]])


# Remove non-product codes: manual adjustments, postage, bank charges, discounts, etc.
non_product_codes = ["POST", "M", "D", "DOT", "BANK CHARGES", "C2", "CRUK"]
df_clean = df_clean[~df_clean["StockCode"].isin(non_product_codes)]

# Re-check the shape and top revenue rows
print(df_clean.shape)
print(df_clean.sort_values("Revenue", ascending=False).head(10)[["Invoice", "StockCode", "Description", "Quantity", "Price", "Revenue"]])

import datetime as dt

# Snapshot date = one day after the most recent transaction in the dataset
snapshot_date = df_clean["InvoiceDate"].max() + dt.timedelta(days=1)
print("Snapshot date:", snapshot_date)

rfm = df_clean.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,  # Recency
    "Invoice": "nunique",                                      # Frequency
    "Revenue": "sum"                                           # Monetary
})

rfm.columns = ["Recency", "Frequency", "Monetary"]
rfm = rfm.reset_index()

print(rfm.shape)
print(rfm.head())
print(rfm.describe())


# Recency: lower is better, so reverse the labels (5 = most recent)
rfm["R_Score"] = pd.qcut(rfm["Recency"], 5, labels=[5, 4, 3, 2, 1])

# Frequency and Monetary: higher is better, so 5 = highest
# rank(method="first") avoids errors from duplicate values
rfm["F_Score"] = pd.qcut(rfm["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
rfm["M_Score"] = pd.qcut(rfm["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])

# Combine into a single RFM score string, e.g. "555", "311"
rfm["RFM_Score"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)

# Also a simple sum, useful for later segmentation logic
rfm["RFM_Sum"] = rfm["R_Score"].astype(int) + rfm["F_Score"].astype(int) + rfm["M_Score"].astype(int)

print(rfm.head(10))
print(rfm["RFM_Score"].value_counts().head(10))


import re

segment_map = {
    r'555|554|544|545|454|455|445': 'Champions',
    r'[3-4][3-5][3-5]': 'Loyal Customers',
    r'[4-5][1-2][1-2]': 'New Customers',
    r'[1-2][3-5][3-5]': 'At Risk',
    r'[1-2][1-2][3-5]': "Can't Lose Them",
    r'[1-2][1-2][1-2]': 'Lost',
}

def assign_segment(score):
    for pattern, segment in segment_map.items():
        if re.match(pattern, score):
            return segment
    return 'Other'  # catches anything unmatched — should be near-zero

rfm["Segment"] = rfm["RFM_Score"].apply(assign_segment)

print(rfm["Segment"].value_counts())
print(rfm.groupby("Segment").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": ["mean", "sum"],
    "Customer ID": "count"
}).round(1))


def assign_segment(row):
    r, f, m = int(row["R_Score"]), int(row["F_Score"]), int(row["M_Score"])
    
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    elif f >= 4 and m >= 3:
        return "Loyal Customers"
    elif r >= 4 and f <= 2:
        return "New Customers"
    elif r <= 2 and f >= 3 and m >= 3:
        return "At Risk"
    elif r <= 2 and m >= 4:
        return "Can't Lose Them"
    elif r <= 2 and f <= 2 and m <= 2:
        return "Lost"
    else:
        return "Needs Attention"

rfm["Segment"] = rfm.apply(assign_segment, axis=1)

print(rfm["Segment"].value_counts())
print(rfm.groupby("Segment").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": ["mean", "sum"],
    "Customer ID": "count"
}).round(1))


total_revenue = rfm["Monetary"].sum()
total_customers = rfm["Customer ID"].count()

segment_summary = rfm.groupby("Segment").agg(
    Customers=("Customer ID", "count"),
    Avg_Recency=("Recency", "mean"),
    Avg_Frequency=("Frequency", "mean"),
    Avg_Monetary=("Monetary", "mean"),
    Total_Revenue=("Monetary", "sum")
).round(1)

segment_summary["Pct_of_Customers"] = (segment_summary["Customers"] / total_customers * 100).round(1)
segment_summary["Pct_of_Revenue"] = (segment_summary["Total_Revenue"] / total_revenue * 100).round(1)

print(segment_summary.sort_values("Total_Revenue", ascending=False))


rfm.to_csv("output/rfm_segmented.csv", index=False)