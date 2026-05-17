import pandas as pd

# Load crop recommendation dataset
crop_df = pd.read_csv(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\data\Crop_recommendation (1).csv"
)

# Load market dataset
market_df = pd.read_csv(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\data\market.csv"
)

# Clean column names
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

# Convert price to numeric
market_df["Modal_Price"] = pd.to_numeric(
    market_df["Modal_Price"],
    errors="coerce"
)

market_df = market_df.dropna()

# Crop name mapping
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

# Add market crop column
crop_df["market_crop"] = (
    crop_df["label"]
    .str.lower()
    .map(crop_mapping)
)

# Average market price
price_df = market_df.groupby(
    ["State", "District", "Commodity"]
)["Modal_Price"].mean().reset_index()

# Merge datasets
final_df = pd.merge(
    crop_df,
    price_df,
    left_on="market_crop",
    right_on="Commodity",
    how="inner"
)

# Rename columns
final_df.rename(columns={
    "label": "crop",
    "Modal_Price": "market_price"
}, inplace=True)

# Drop unnecessary columns
final_df = final_df.drop(
    columns=["Commodity", "market_crop"]
)

# Save final dataset
final_df.to_csv(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\data\final_dataset.csv",
    index=False
)

print("Final dataset created successfully!")

print(final_df.head())