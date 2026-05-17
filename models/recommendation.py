import pandas as pd
import joblib
import numpy as np

# =========================
# LOAD MODEL + ENCODERS
# =========================

model = joblib.load(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models\crop_model.pkl"
)

state_encoder = joblib.load(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models\state_encoder.pkl"
)

district_encoder = joblib.load(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models\district_encoder.pkl"
)

# =========================
# LOAD MARKET DATASET
# =========================

market_df = pd.read_csv(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\data\market.csv"
)

# Fix column names
market_df.columns = market_df.columns.str.replace(
    "_x0020_",
    "_"
)

# Clean text columns
market_df["State"] = (
    market_df["State"]
    .astype(str)
    .str.lower()
    .str.strip()
)

market_df["District"] = (
    market_df["District"]
    .astype(str)
    .str.lower()
    .str.strip()
)

market_df["Commodity"] = (
    market_df["Commodity"]
    .astype(str)
    .str.lower()
    .str.strip()
)

# Convert market price to numeric
market_df["Modal_Price"] = pd.to_numeric(
    market_df["Modal_Price"],
    errors="coerce"
)

# Remove null values
market_df = market_df.dropna()

# =========================
# USER INPUT
# =========================

state = "kerala"
district = "ernakulam"

N = 90
P = 42
K = 43

temperature = 20.8
humidity = 82
ph = 6.5
rainfall = 202

# =========================
# ENCODE REGION
# =========================

encoded_state = state_encoder.transform(
    [state]
)[0]

encoded_district = district_encoder.transform(
    [district]
)[0]

# =========================
# CREATE INPUT DATA
# =========================

input_data = pd.DataFrame([{
    "N": N,
    "P": P,
    "K": K,
    "temperature": temperature,
    "humidity": humidity,
    "ph": ph,
    "rainfall": rainfall,
    "State": encoded_state,
    "District": encoded_district
}])

# =========================
# PREDICT PROBABILITIES
# =========================

probabilities = model.predict_proba(input_data)[0]

crop_names = model.classes_

# Create result dataframe
result_df = pd.DataFrame({
    "crop": crop_names,
    "probability": probabilities
})

# Top 5 crops
top_crops = result_df.sort_values(
    by="probability",
    ascending=False
).head(5)

# =========================
# CROP NAME MAPPING
# =========================

crop_mapping = {
    "rice": "rice",
    "banana": "banana",
    "coffee": "coffee",
    "chickpea": "bengal gram",
    "kidneybeans": "rajma",
    "pigeonpeas": "red gram",
    "mungbean": "green gram",
    "blackgram": "black gram",
    "lentil": "masur dal",
    "maize": "maize",
    "mango": "mango",
    "apple": "apple",
    "orange": "orange",
    "papaya": "papaya",
    "coconut": "coconut",
    "cotton": "cotton",
    "jute": "jute"
}

# Map predicted crops
top_crops["market_crop"] = top_crops["crop"].map(
    crop_mapping
)

# =========================
# FILTER REGION DATA
# =========================

region_data = market_df[
    (market_df["State"] == state) &
    (market_df["District"] == district)
]

print("\nRegion Data:")
print(region_data.head())

# =========================
# GET MARKET PRICES
# =========================

price_data = region_data.groupby(
    "Commodity"
)["Modal_Price"].mean().reset_index()

price_data.columns = [
    "market_crop",
    "market_price"
]

# =========================
# MERGE DATA
# =========================

final_df = pd.merge(
    top_crops,
    price_data,
    on="market_crop",
    how="left"
)

# Fill missing prices
final_df["market_price"] = final_df[
    "market_price"
].fillna(0)

# =========================
# NORMALIZE PRICE
# =========================

max_price = final_df["market_price"].max()

if max_price != 0:
    final_df["normalized_price"] = (
        final_df["market_price"] / max_price
    )
else:
    final_df["normalized_price"] = 0

# =========================
# FINAL SCORE
# =========================


final_df["final_score"] = (
    0.7 * final_df["probability"] +
    0.3 * final_df["normalized_price"]
)

# Sort by best crops
final_df = final_df.sort_values(
    by="final_score",
    ascending=False
)

# Convert suitability to percentage
final_df["Suitability (%)"] = (
    final_df["probability"] * 100
).round(2)

# Round values
final_df["market_price"] = final_df[
    "market_price"
].round(2)

final_df["final_score"] = final_df[
    "final_score"
].round(2)

# =========================
# FINAL OUTPUT
# =========================

display_df = final_df[[
    "crop",
    "Suitability (%)",
    "market_price",
    "final_score"
]]

display_df.columns = [
    "Crop",
    "Suitability %",
    "Market Price",
    "Profit Score"
]

print("\n========== FINAL CROP RECOMMENDATION ==========\n")

print(display_df)

# Best crop
best_crop = display_df.iloc[0]

print("\n========== BEST CROP ==========\n")

print(f"Crop Name        : {best_crop['Crop']}")
print(f"Suitability      : {best_crop['Suitability %']}%")
print(f"Market Price     : ₹{best_crop['Market Price']}")
print(f"Profit Score     : {best_crop['Profit Score']}")