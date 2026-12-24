
# ==========================================
# UBER EATS DATA ANALYSIS PROJECT
# ==========================================

# 1. Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Load the dataset

from pathlib import Path

csv_path = Path(r"C:\Users\HP\OneDrive\Desktop\Project1 - Greedy Uber Eats\Raw_Data.csv")

df = pd.read_csv(csv_path)

print("Dataset imported successfully!")

# 3. Understand the dataset

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

# 4. Check missing values

print("\nMissing Values:")
print(df.isnull().sum())

# 5. Check duplicate records

print("\nDuplicate Records:")
print(df.duplicated().sum())
df.shape
df.columns.tolist()
df.info()


# =====================================================
# BUSINESS PROBLEM 1: CUSTOMER SEGMENTATION USING RFM
# =====================================================

# Step 1: Create output folder

from pathlib import Path

output_folder = Path(__file__).parent / "output" / "01_Customer_Segmentation"
output_folder.mkdir(parents=True, exist_ok=True)


# Step 2: Prepare the data

# Convert Order_Date into date format
df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

# Standardize order status
df["Order_Status"] = df["Order_Status"].astype(str).str.strip().str.lower()

# Keep delivered orders only
delivered_df = df[df["Order_Status"] == "delivered"].copy()

# Remove records with missing important values
delivered_df = delivered_df.dropna(
    subset=["Customer_ID", "Order_Date", "Final_Order_Value_INR"]
)

print("\nTotal Delivered Records:", len(delivered_df))
print("Unique Customers:", delivered_df["Customer_ID"].nunique())


# Step 3: Calculate RFM values

reference_date = delivered_df["Order_Date"].max() + pd.Timedelta(days=1)

rfm = delivered_df.groupby("Customer_ID").agg(
    Recency=("Order_Date", lambda x: (reference_date - x.max()).days),
    Frequency=("Order_ID", "nunique"),
    Monetary=("Final_Order_Value_INR", "sum")
).reset_index()


# Step 4: Calculate RFM scores

# Rank customers from 1 to 5
# Higher score = better customer value

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)


# Step 5: Segment the customers

conditions = [
    (rfm["R_Score"] >= 4) & (rfm["F_Score"] >= 4) & (rfm["M_Score"] >= 4),

    (rfm["R_Score"] >= 3) & (rfm["F_Score"] >= 4),

    (rfm["R_Score"] >= 4) & (rfm["F_Score"] <= 2),

    (rfm["R_Score"] <= 2) & (rfm["F_Score"] >= 3)
]

segments = [
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "At Risk"
]

rfm["Customer_Segment"] = np.select(
    conditions,
    segments,
    default="Others"
)


# Step 6: Display results

print("\nCUSTOMER SEGMENTATION RESULTS")

segment_summary = rfm.groupby("Customer_Segment").agg(
    Total_Customers=("Customer_ID", "count"),
    Average_Orders=("Frequency", "mean"),
    Average_Spending=("Monetary", "mean"),
    Average_Recency=("Recency", "mean")
).round(2)

print(segment_summary)


# Step 7: Save the results

rfm.to_csv(output_folder / "Customer_RFM_Analysis.csv", index=False)

segment_summary.to_csv(output_folder / "Customer_Segment_Summary.csv")


# Step 8: Create visualization

plt.figure(figsize=(10, 6))

sns.barplot(
    data=rfm,
    x="Customer_Segment",
    y="Monetary",
    estimator="mean",
    errorbar=None
)

plt.title("Average Customer Spending by Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Spending (INR)")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(output_folder / "Customer_Spending_by_Segment.png", dpi=300)

plt.show()

print("\nCustomer segmentation analysis completed!")


# =====================================================
# BUSINESS PROBLEM 2: DELIVERY PERFORMANCE ANALYSIS
# =====================================================

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# STEP 1: Create output folder

delivery_folder = Path(__file__).parent / "output" / "02_Delivery_Analysis"
delivery_folder.mkdir(parents=True, exist_ok=True)


# STEP 2: Prepare delivery data

delivery_df = df.copy()

delivery_df["Order_Status"] = (
    delivery_df["Order_Status"].astype(str).str.strip().str.lower()
)

# Consider successfully delivered orders only
delivery_df = delivery_df[
    delivery_df["Order_Status"] == "delivered"
].copy()

# Columns required for our analysis
required_columns = [
    "Delivery_Time_Min",
    "Distance_KM",
    "Order_Hour",
    "Weather",
    "Weekend",
    "Meal_Period"
]

# Remove records with missing required values
delivery_df = delivery_df.dropna(subset=required_columns)

print("\nDELIVERY ANALYSIS")
print("Total delivered orders:", len(delivery_df))


# STEP 3: Correlation analysis

correlation_data = delivery_df[
    ["Delivery_Time_Min", "Distance_KM", "Order_Hour"]
]

correlation_matrix = correlation_data.corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix)

# Save correlation results
correlation_matrix.to_csv(
    delivery_folder / "Delivery_Correlation.csv"
)

# Correlation heatmap
plt.figure(figsize=(8, 5))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Delivery Factors")
plt.tight_layout()

plt.savefig(
    delivery_folder / "Delivery_Correlation_Heatmap.png",
    dpi=300
)

plt.show()


# STEP 4: Compare delivery time by weather

weather_analysis = delivery_df.groupby("Weather").agg(
    Average_Delivery_Time=("Delivery_Time_Min", "mean"),
    Total_Orders=("Order_ID", "count")
).round(2)

weather_analysis = weather_analysis.sort_values(
    "Average_Delivery_Time",
    ascending=False
)

print("\nDELIVERY PERFORMANCE BY WEATHER")
print(weather_analysis)

weather_analysis.to_csv(
    delivery_folder / "Weather_Delivery_Analysis.csv"
)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=delivery_df,
    x="Weather",
    y="Delivery_Time_Min",
    estimator="mean",
    errorbar=None
)

plt.title("Average Delivery Time by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Average Delivery Time (Minutes)")
plt.xticks(rotation=30)
plt.tight_layout()

plt.savefig(
    delivery_folder / "Weather_Delivery_Chart.png",
    dpi=300
)

plt.show()


# STEP 5: Compare delivery time by ordering hour

hour_analysis = delivery_df.groupby("Order_Hour").agg(
    Average_Delivery_Time=("Delivery_Time_Min", "mean"),
    Total_Orders=("Order_ID", "count")
).round(2)

print("\nDELIVERY PERFORMANCE BY ORDER HOUR")
print(hour_analysis)

hour_analysis.to_csv(
    delivery_folder / "Hourly_Delivery_Analysis.csv"
)

plt.figure(figsize=(11, 5))

sns.lineplot(
    data=hour_analysis.reset_index(),
    x="Order_Hour",
    y="Average_Delivery_Time",
    marker="o"
)

plt.title("Average Delivery Time by Order Hour")
plt.xlabel("Order Hour")
plt.ylabel("Average Delivery Time (Minutes)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    delivery_folder / "Hourly_Delivery_Chart.png",
    dpi=300
)

plt.show()


# STEP 6: Build a delivery time prediction model

# Features used to predict delivery time
numeric_features = [
    "Distance_KM",
    "Order_Hour"
]

categorical_features = [
    "Weather",
    "Weekend",
    "Meal_Period"
]

features = numeric_features + categorical_features

X = delivery_df[features].copy()

y = delivery_df["Delivery_Time_Min"]

# Convert categorical information into numerical columns
X = pd.get_dummies(
    X,
    columns=categorical_features,
    dtype=int
)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create the machine learning model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

# Train the model
model.fit(X_train, y_train)

# Predict delivery time
predictions = model.predict(X_test)


# STEP 7: Evaluate the model

mae = mean_absolute_error(y_test, predictions)

r2 = r2_score(y_test, predictions)

print("\nDELIVERY PREDICTION MODEL RESULTS")

print("Mean Absolute Error:", round(mae, 2), "minutes")

print("R2 Score:", round(r2, 3))


# STEP 8: Find the most influential factors

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

# Combine encoded columns belonging to the same original feature
feature_groups = {}

for feature in features:
    matching_columns = [
        col for col in importance.index
        if col == feature or col.startswith(feature + "_")
    ]

    feature_groups[feature] = importance[matching_columns].sum()

feature_importance = pd.Series(feature_groups).sort_values(
    ascending=False
)

print("\nMOST IMPORTANT DELIVERY FACTORS")
print(feature_importance)

feature_importance.to_csv(
    delivery_folder / "Delivery_Factor_Importance.csv"
)

plt.figure(figsize=(9, 5))

sns.barplot(
    x=feature_importance.values,
    y=feature_importance.index
)

plt.title("Factors Influencing Delivery Time")
plt.xlabel("Relative Feature Importance")
plt.ylabel("Delivery Factor")
plt.tight_layout()

plt.savefig(
    delivery_folder / "Delivery_Factor_Importance.png",
    dpi=300
)

plt.show()

print("\nDelivery performance analysis completed!")


# =====================================================
# BUSINESS PROBLEM 3: DISCOUNT OPTIMIZATION
# =====================================================

from pathlib import Path

# STEP 1: Create output folder

discount_folder = (
    Path(__file__).parent / "output" / "03_Discount_Optimization"
)

discount_folder.mkdir(parents=True, exist_ok=True)


# STEP 2: Prepare financial data

discount_df = df.copy()

discount_df["Order_Status"] = (
    discount_df["Order_Status"].astype(str).str.strip().str.lower()
)

# Consider delivered orders only
discount_df = discount_df[
    discount_df["Order_Status"] == "delivered"
].copy()

financial_columns = [
    "Discount_INR",
    "Final_Order_Value_INR",
    "Estimated_Profit_INR",
    "Estimated_Cost_INR"
]

discount_df = discount_df.dropna(subset=financial_columns)

print("\nDISCOUNT AND PROFITABILITY ANALYSIS")
print("Total delivered orders:", len(discount_df))


# STEP 3: Create discount categories

discount_df["Discount_Category"] = pd.cut(
    discount_df["Discount_INR"],
    bins=[-0.01, 0, 25, 50, 100, np.inf],
    labels=[
        "No Discount",
        "Rs 1-25",
        "Rs 26-50",
        "Rs 51-100",
        "Above Rs 100"
    ]
)

# Calculate profit margin
discount_df["Profit_Margin_Percent"] = np.where(
    discount_df["Final_Order_Value_INR"] > 0,
    (
        discount_df["Estimated_Profit_INR"]
        / discount_df["Final_Order_Value_INR"]
    ) * 100,
    np.nan
)


# STEP 4: Compare profitability across discount categories

discount_analysis = discount_df.groupby(
    "Discount_Category",
    observed=False
).agg(
    Total_Orders=("Order_ID", "nunique"),
    Average_Discount=("Discount_INR", "mean"),
    Average_Order_Value=("Final_Order_Value_INR", "mean"),
    Average_Profit=("Estimated_Profit_INR", "mean"),
    Total_Estimated_Profit=("Estimated_Profit_INR", "sum"),
    Average_Profit_Margin=("Profit_Margin_Percent", "mean")
).round(2)

print("\nPROFITABILITY BY DISCOUNT CATEGORY")
print(discount_analysis)

discount_analysis.to_csv(
    discount_folder / "Profitability_by_Discount_Category.csv"
)


# STEP 5: Compare discounted and non-discounted orders

discount_df["Discount_Type"] = np.where(
    discount_df["Discount_INR"] > 0,
    "Discounted Orders",
    "Non-Discounted Orders"
)

discount_comparison = discount_df.groupby("Discount_Type").agg(
    Total_Orders=("Order_ID", "nunique"),
    Average_Discount=("Discount_INR", "mean"),
    Average_Order_Value=("Final_Order_Value_INR", "mean"),
    Average_Profit=("Estimated_Profit_INR", "mean"),
    Total_Profit=("Estimated_Profit_INR", "sum")
).round(2)

print("\nDISCOUNTED VS NON-DISCOUNTED ORDERS")
print(discount_comparison)

discount_comparison.to_csv(
    discount_folder / "Discounted_vs_Non_Discounted.csv"
)


# STEP 6: Visualize average profit by discount category

plt.figure(figsize=(10, 6))

sns.barplot(
    data=discount_df,
    x="Discount_Category",
    y="Estimated_Profit_INR",
    estimator="mean",
    errorbar=None
)

plt.title("Average Estimated Profit by Discount Category")
plt.xlabel("Discount Category")
plt.ylabel("Average Estimated Profit (INR)")
plt.xticks(rotation=25)
plt.tight_layout()

plt.savefig(
    discount_folder / "Average_Profit_by_Discount.png",
    dpi=300
)

plt.show()


# STEP 7: Visualize discount versus estimated profit

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=discount_df.sample(
        min(3000, len(discount_df)),
        random_state=42
    ),
    x="Discount_INR",
    y="Estimated_Profit_INR",
    alpha=0.5
)

plt.title("Relationship Between Discount and Estimated Profit")
plt.xlabel("Discount (INR)")
plt.ylabel("Estimated Profit (INR)")
plt.tight_layout()

plt.savefig(
    discount_folder / "Discount_vs_Profit_Scatter.png",
    dpi=300
)

plt.show()


# STEP 8: Simulate discount reduction scenarios

# ASSUMPTION:
# Uber Eats/platform bears the full discount.
# Order volume, order value and other costs remain unchanged.
# Therefore, reducing the discount increases estimated
# platform profit by the amount of discount saved.

current_profit = discount_df["Estimated_Profit_INR"].sum()

total_discount = discount_df["Discount_INR"].sum()

scenario_results = []

for reduction in [0, 10, 20, 30, 40, 50]:

    additional_profit = total_discount * (reduction / 100)

    simulated_profit = current_profit + additional_profit

    scenario_results.append({
        "Discount_Reduction_Percent": reduction,
        "Estimated_Profit_Baseline_INR": current_profit,
        "Additional_Profit_INR": additional_profit,
        "Simulated_Profit_INR": simulated_profit
    })

scenario_df = pd.DataFrame(scenario_results)

print("\nDISCOUNT REDUCTION SCENARIOS")
print(scenario_df.round(2).to_string(index=False))

scenario_df.to_csv(
    discount_folder / "Discount_Reduction_Scenarios.csv",
    index=False
)


# STEP 9: Visualize the scenarios

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=scenario_df,
    x="Discount_Reduction_Percent",
    y="Simulated_Profit_INR",
    marker="o"
)

plt.title("Estimated Profit Under Different Discount Reduction Scenarios")
plt.xlabel("Discount Reduction (%)")
plt.ylabel("Simulated Estimated Profit (INR)")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    discount_folder / "Discount_Optimization_Scenarios.png",
    dpi=300
)

plt.show()


# STEP 10: Final summary

print("\nFINAL DISCOUNT ANALYSIS SUMMARY")

print("Total estimated profit:", round(current_profit, 2))

print("Total discounts:", round(total_discount, 2))

print(
    "Potential additional profit with 20% discount reduction:",
    round(total_discount * 0.20, 2)
)

print("\nDiscount optimization analysis completed!")
