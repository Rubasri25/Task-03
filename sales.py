import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

#==========================================
#1. PROJECT SETTINGS
#==========================================
os.makedirs("graphs", exist_ok=True)

sns.set_theme(style="whitegrid")

print("=" * 60)
print("       SALES DATA EXPLORATORY DATA ANALYSIS")
print("=" * 60)
#==========================================
#2. LOAD DATASET
#==========================================
df = pd.read_csv(r"C:\Users\acer\Downloads\archive (3)\Sample - Superstore.csv", encoding="latin1")

print("\nORIGINAL DATASET")
print("Shape:", df.shape)
print("\nFirst 5 Records:")
print(df.head())
#==========================================
#3. DATA CLEANING
#==========================================
print("\nDATA CLEANING")
#Remove duplicate records
duplicates = df.duplicated().sum()
df = df.drop_duplicates()

print("Duplicate records removed:", duplicates)
#Remove extra spaces from column names
df.columns = df.columns.str.strip()
#Convert dates
df["Order Date"] = pd.to_datetime(
df["Order Date"], errors="coerce"
)

df["Ship Date"] = pd.to_datetime(
df["Ship Date"], errors="coerce"
)
#Convert numerical columns
numeric_columns = ["Sales", "Quantity", "Discount", "Profit"]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")
#Remove rows with missing essential values
df = df.dropna(
subset=["Order Date", "Sales", "Quantity", "Profit"]
)

print("Missing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:", df.shape)
#Save cleaned dataset
df.to_csv("cleaned_sales_data.csv", index=False)
#==========================================
#4. STATISTICAL ANALYSIS
#==========================================
print("\nSTATISTICAL SUMMARY")
print(df.describe())

print("\nTOTAL SALES:", round(df["Sales"].sum(), 2))
print("TOTAL PROFIT:", round(df["Profit"].sum(), 2))
print("TOTAL QUANTITY:", df["Quantity"].sum())
print("AVERAGE SALES:", round(df["Sales"].mean(), 2))
print("AVERAGE PROFIT:", round(df["Profit"].mean(), 2))

print("\nCATEGORY-WISE SALES")
print(df.groupby("Category")["Sales"].sum())

print("\nREGION-WISE SALES")
print(df.groupby("Region")["Sales"].sum())

print("\nCATEGORY-WISE PROFIT")
print(df.groupby("Category")["Profit"].sum())
#==========================================
#5. MONTHLY SALES ANALYSIS
#==========================================
df["Month"] = df["Order Date"].dt.to_period("M").astype(str)

monthly_sales = df.groupby("Month")["Sales"].sum()

plt.figure(figsize=(12, 6))
monthly_sales.plot(marker="o")
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/01_monthly_sales.png")
plt.close()
#==========================================
#6. CATEGORY-WISE SALES
#==========================================
category_sales = df.groupby("Category")["Sales"].sum()

plt.figure(figsize=(8, 5))
category_sales.plot(kind="bar")
plt.title("Sales by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/02_category_sales.png")
plt.close()
#==========================================
#7. REGION-WISE SALES
#==========================================
region_sales = df.groupby("Region")["Sales"].sum()

plt.figure(figsize=(8, 5))
region_sales.plot(kind="bar")
plt.title("Region-Wise Sales")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/03_region_sales.png")
plt.close()
#==========================================
#8. TOP 10 SELLING PRODUCTS
#==========================================
top_products = (
df.groupby("Product Name")["Sales"]
.sum()
.nlargest(10)
)

plt.figure(figsize=(12, 6))
top_products.sort_values().plot(kind="barh")
plt.title("Top 10 Products by Sales")
plt.xlabel("Total Sales")
plt.ylabel("Product Name")
plt.tight_layout()
plt.savefig("graphs/04_top_products.png")
plt.close()
#==========================================
#9. PROFIT BY CATEGORY
#==========================================
category_profit = df.groupby("Category")["Profit"].sum()

plt.figure(figsize=(8, 5))
category_profit.plot(kind="bar")
plt.title("Profit by Product Category")
plt.xlabel("Category")
plt.ylabel("Total Profit")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/05_category_profit.png")
plt.close()
#==========================================
#10. SALES DISTRIBUTION
#==========================================
plt.figure(figsize=(8, 5))
sns.histplot(df["Sales"], bins=30, kde=True)
plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("graphs/06_sales_distribution.png")
plt.close()
#==========================================
#11. DISCOUNT VS PROFIT
#==========================================
plt.figure(figsize=(8, 5))
sns.scatterplot(
data=df,
x="Discount",
y="Profit",
alpha=0.5
)
plt.title("Discount vs Profit Analysis")
plt.xlabel("Discount")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig("graphs/07_discount_profit.png")
plt.close()
#==========================================
#12. CUSTOMER SEGMENT ANALYSIS
#==========================================
segment_sales = df.groupby("Segment")["Sales"].sum()

plt.figure(figsize=(7, 7))
plt.pie(
segment_sales,
labels=segment_sales.index,
autopct="%1.1f%%",
startangle=90
)
plt.title("Sales by Customer Segment")
plt.tight_layout()
plt.savefig("graphs/08_customer_segment.png")
plt.close()
#==========================================
#13. OUTLIER DETECTION
#==========================================
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Category", y="Profit")
plt.title("Profit Outlier Detection")
plt.xlabel("Category")
plt.ylabel("Profit")
plt.tight_layout()
plt.savefig("graphs/09_profit_outliers.png")
plt.close()
#==========================================
#14. CORRELATION ANALYSIS
#==========================================
correlation = df[
["Sales", "Quantity", "Discount", "Profit"]
].corr()

print("\nCORRELATION MATRIX")
print(correlation)

plt.figure(figsize=(8, 6))
sns.heatmap(
correlation,
annot=True,
cmap="coolwarm",
fmt=".2f"
)
plt.title("Sales Data Correlation Heatmap")
plt.tight_layout()
plt.savefig("graphs/10_correlation_heatmap.png")
plt.close()
#==========================================
#15. KEY FINDINGS
#==========================================
print("\n" + "=" * 60)
print("                 KEY FINDINGS")
print("=" * 60)

best_category = category_sales.idxmax()
best_region = region_sales.idxmax()
best_product = top_products.idxmax()
best_segment = segment_sales.idxmax()

print("Highest Sales Category:", best_category)
print("Highest Sales Region:", best_region)
print("Top Selling Product:", best_product)
print("Highest Sales Customer Segment:", best_segment)

print("\nHighest Monthly Sales:")
print(monthly_sales.idxmax(), "-", round(monthly_sales.max(), 2))

print("\nMost Profitable Category:", category_profit.idxmax())
#==========================================
#16. SAVE FINAL REPORT
#==========================================
with open("EDA_Report.txt", "w", encoding="utf-8") as file:

    file.write("SALES DATA EDA REPORT\n")
    file.write("=" * 40 + "\n")

    file.write(f"Total Records: {len(df)}\n")
    file.write(f"Total Sales: {df['Sales'].sum():.2f}\n")
    file.write(f"Total Profit: {df['Profit'].sum():.2f}\n")
    file.write(f"Total Quantity: {df['Quantity'].sum()}\n")
 
    file.write(f"\nHighest Sales Category: {best_category}\n")
    file.write(f"Highest Sales Region: {best_region}\n")
    file.write(f"Top Selling Product: {best_product}\n")
    file.write(f"Best Customer Segment: {best_segment}\n")

    file.write("\nSTATISTICAL SUMMARY\n")
    file.write(df.describe().to_string())

    file.write("\n\nCORRELATION MATRIX\n")
    file.write(correlation.to_string())

print("\nAll 10 graphs saved successfully!")
print("Cleaned dataset saved successfully!")
print("EDA report generated successfully!")

print("\nPROJECT COMPLETED SUCCESSFULLY!")