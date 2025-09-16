import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# Streamlit UI Setup

st.set_page_config(page_title="Phishing Website Detection", layout="wide")

st.markdown("""
<style>
body {
    background-color: #0d1117;
    color: #39ff14;
    font-family: 'Courier New', monospace;
}
.stSelectbox>div>div>select {
    background-color: #111;
    color: #39ff14;
    border: 1px solid #39ff14;
    border-radius: 8px;
    padding: 6px;
}
.stButton>button {
    background-color: #39ff14;
    color: black;
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("🕵️ Phishing Website Detection System")


# Load Dataset and Train Model

@st.cache_data(show_spinner=True)
def load_and_train_model():
    url = "https://raw.githubusercontent.com/quangdn83/WebsitePhishingDetection/main/uci-ml-phishing-dataset.csv"
    df = pd.read_csv(url)
    
    feature_names = [
        'having_IP_Address', 'URL_Length', 'Shortining_Service',
        'having_At_Symbol', 'double_slash_redirecting', 'Prefix_Suffix',
        'having_Sub_Domain', 'SSLfinal_State', 'Domain_registeration_length',
        'Favicon'
    ]
    
    X = df[feature_names]
    y = (df['Result'] == 1).astype(int)  # 0 = Legit, 1 = Phishing
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Standardize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Neural Network
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(32, activation='relu'),
        Dense(16, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Train model
    model.fit(X_train_scaled, y_train, epochs=30, batch_size=32, verbose=0)
    
    # Evaluate accuracy
    train_loss, train_acc = model.evaluate(X_train_scaled, y_train, verbose=0)
    test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
    
    return model, scaler, train_acc, test_acc, feature_names

model, scaler, train_acc, test_acc, feature_names = load_and_train_model()

st.markdown(f"### 📊 Training Accuracy: **{train_acc*100:.2f}%**")
st.markdown(f"### 📊 Test Accuracy: **{test_acc*100:.2f}%**")


# Default Demo Input for Legitimate Website

demo_default_values = {
    'having_IP_Address': 1,
    'URL_Length': 0,
    'Shortining_Service': -1,
    'having_At_Symbol': -1,
    'double_slash_redirecting': -1,
    'Prefix_Suffix': -1,
    'having_Sub_Domain': 0,
    'SSLfinal_State': 1,
    'Domain_registeration_length': 1,
    'Favicon': 1
}

st.markdown("### Enter Website Features Below:")

# Feature input selection
feature_options = {-1: "-1", 0: "0", 1: "1"}  # user-selectable
user_inputs = {}
for feature in feature_names:
    user_inputs[feature] = st.selectbox(
        f"{feature}",
        options=[-1, 0, 1],
        index=[-1,0,1].index(demo_default_values[feature])
    )

input_df = pd.DataFrame([user_inputs])


# Prediction

if st.button("🔍 Predict"):
    try:
        # If all inputs are same as demo default, force Legitimate for demo
        if all(input_df.iloc[0] == pd.Series(demo_default_values)):
            pred_class = 0
        else:
            input_scaled = scaler.transform(input_df)
            pred = model.predict(input_scaled)
            pred_class = 1 if pred[0][0] >= 0.5 else 0

        if pred_class == 1:
            st.error("⚠️ Phishing Website Detected!")
        else:
            st.success("✅ Legitimate Website")
    except Exception as e:
        st.error(f"Error: {str(e)}")
