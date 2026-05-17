import streamlit as st
import pandas as pd
import joblib

# =========================
# LOAD MODEL
# =========================

model = joblib.load(
    r"C:\Users\fahad mohamed\Downloads\jacob.ai\models\crop_model.pkl"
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

# Convert price column
market_df["Modal_Price"] = pd.to_numeric(
    market_df["Modal_Price"],
    errors="coerce"
)

# Remove null rows
market_df = market_df.dropna()

# =========================
# STREAMLIT UI
# =========================

st.title("AI Crop Profit Recommendation System")

st.subheader("Enter Region")

state = st.text_input("State")
district = st.text_input("District")

st.subheader("Enter Soil and Weather Values")

N = st.number_input("Nitrogen (N)", min_value=0.0)
P = st.number_input("Phosphorus (P)", min_value=0.0)
K = st.number_input("Potassium (K)", min_value=0.0)

temperature = st.number_input("Temperature", min_value=0.0)
humidity = st.number_input("Humidity", min_value=0.0)
ph = st.number_input("pH", min_value=0.0)
rainfall = st.number_input("Rainfall", min_value=0.0)

# =========================
# BUTTON
# =========================

if st.button("Recommend Crop"):

    # Clean inputs
    state = state.lower().strip()
    district = district.lower().strip()

    # Validate
    if len(state) == 0 or len(district) == 0:
        st.error("Please enter State and District.")
        st.stop()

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
        "rainfall": rainfall
    }])

    # =========================
    # PREDICT
    # =========================

    probabilities = model.predict_proba(
        input_data
    )[0]

    crop_names = model.classes_

    result_df = pd.DataFrame({
        "crop": crop_names,
        "probability": probabilities
    })

    # Top crops
    top_crops = result_df.sort_values(
        by="probability",
        ascending=False
    ).head(10)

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

    top_crops["market_crop"] = top_crops[
        "crop"
    ].map(crop_mapping)

    # =========================
    # FILTER REGION
    # =========================

    region_data = market_df[
        (market_df["State"] == state) &
        (market_df["District"] == district)
    ]

    if region_data.empty:
        st.error(
            "No market data found for this region."
        )
        st.stop()

    # =========================
    # MARKET PRICE
    # =========================

    price_data = region_data.groupby(
        "Commodity"
    )["Modal_Price"].mean().reset_index()

    price_data.columns = [
        "market_crop",
        "market_price"
    ]

    # =========================
    # MERGE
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

    max_price = final_df[
        "market_price"
    ].max()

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

    # Sort
    final_df = final_df.sort_values(
        by="final_score",
        ascending=False
    )

    # =========================
    # FORMAT OUTPUT
    # =========================

    final_df["Suitability (%)"] = (
        final_df["probability"] * 100
    ).round(2)

    final_df["market_price"] = final_df[
        "market_price"
    ].round(2)

    final_df["final_score"] = final_df[
        "final_score"
    ].round(2)

    # Final display
    display_df = final_df[[
        "crop",
        "Suitability (%)",
        "market_price",
        "final_score"
    ]]

    display_df.columns = [
        "Crop",
        "Suitability %",
        "Market Price (₹)",
        "Profit Score"
    ]

    # =========================
    # SHOW OUTPUT
    # =========================

    st.subheader("Top Recommended Crops")

    st.dataframe(display_df)

    # =========================
    # BAR CHART
    # =========================

    st.subheader("Market Price Comparison")

    st.bar_chart(
        display_df.set_index("Crop")[
            "Market Price (₹)"
        ]
    )

    # =========================
    # BEST CROP
    # =========================

    best_crop = display_df.iloc[0]

    st.success(
        f"""
Best Crop: {best_crop['Crop'].upper()}

Suitability: {best_crop['Suitability %']}%

Expected Market Price: ₹{best_crop['Market Price (₹)']}

Profit Score: {best_crop['Profit Score']}
"""
    )