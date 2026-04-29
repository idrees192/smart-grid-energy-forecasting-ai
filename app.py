import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. PERFORMANCE OPTIMIZATION: CACHING ---
@st.cache_resource
def load_ai_assets():
    """
    Software Engineering Principle: Load heavy assets once into RAM 
    and reuse them to save CPU and Disk I/O.
    """
    try:
        model = joblib.load('energy_model.pkl')
        scaler = joblib.load('data_scaler.pkl')
        feature_names = joblib.load('feature_names.pkl')
        return model, scaler, feature_names
    except Exception as e:
        st.error(f"FATAL ERROR: Could not load model files. {e}")
        return None, None, None

# --- 2. MODULARITY: SEPARATION OF CONCERNS ---
def get_prediction(model, scaler, feature_names, hour, month, t1, t_out):
    """
    Isolates Business Logic (Math) from UI (Streamlit).
    Makes the code easier to test and debug.
    """
    # Create input dictionary with safe defaults
    input_data = {}
    for col in feature_names:
        if col == 'Hour': input_data[col] = hour
        elif col == 'Month': input_data[col] = month
        elif col == 'T1': input_data[col] = t1
        elif col == 'T_out': input_data[col] = t_out
        else:
            # Default logic: 50% for humidity, 20 for others
            input_data[col] = 50.0 if 'RH' in col else 20.0 

    # Data Processing Pipeline
    user_df = pd.DataFrame([input_data])
    
    # Select only numerical features to scale (excluding engineered time features)
    features_to_scale = [c for c in feature_names if c not in ['Month', 'Hour']]
    user_df[features_to_scale] = scaler.transform(user_df[features_to_scale])
    
    # Predict
    return model.predict(user_df)[0]

# --- 3. UI LAYER ---
def main():
    st.set_page_config(page_title="Smart Grid AI Dashboard", layout="wide")

    # Load Assets
    model, scaler, feature_names = load_ai_assets()
    
    if model is None:
        st.stop() # Graceful exit if files are missing

    st.title("⚡ Enterprise Smart Grid Dashboard")
    st.markdown("Developed by Idrees Khan | AI & Software Engineering Lab")
    st.divider()

    # Sidebar for Inputs (Cleaner UI)
    with st.sidebar:
        st.header("🎛️ System Controls")
        hour = st.slider("Hour (0-23)", 0, 23, 17)
        month = st.slider("Month (1-12)", 1, 12, 6)
        st.divider()
        t1 = st.slider("Indoor Kitchen Temp (°C)", 15.0, 35.0, 22.0)
        t_out = st.slider("Outdoor Ambient Temp (°C)", -5.0, 45.0, 15.0)
        
        predict_btn = st.button("Run Analytics Forecast", type="primary", use_container_width=True)

    # Main Dashboard Display
    col_metric, col_graph = st.columns([1, 2])

    if predict_btn:
        # Business Logic Execution
        prediction = get_prediction(model, scaler, feature_names, hour, month, t1, t_out)

        with col_metric:
            st.subheader("Current Prediction")
            st.metric(label="Forecasted Appliance Load", value=f"{prediction:.2f} Wh")
            
            # Prescriptive Logic (Decision Support System)
            if prediction > 200:
                st.error("⚠️ HIGH LOAD WARNING")
                st.write("System advises: Delay laundry/dishwasher cycles and initiate pre-cooling.")
            elif prediction > 100:
                st.warning("MODERATE LOAD")
                st.write("Standard operational efficiency maintains grid stability.")
            else:
                st.success("OPTIMAL LOAD")
                st.write("Surplus capacity available. No restrictions required.")

        with col_graph:
            st.subheader("24-Hour Forecast Context")
            # Generate simulated curve for visualization
            hours = np.arange(0, 24)
            trend = prediction * np.exp(-0.5 * ((hours - hour) / 3)**2) + 50 
            
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(hours, trend, color='#e63946', linewidth=2, label="Trend Analysis")
            ax.axvline(x=hour, color='#457b9d', linestyle='--', label="Input Time")
            ax.fill_between(hours, trend, color='#e63946', alpha=0.1)
            ax.set_facecolor('#f8f9fa')
            ax.set_xlabel("Hour")
            ax.set_ylabel("Watt-hours")
            ax.legend()
            st.pyplot(fig)
            
    else:
        st.info("👈 Adjust parameters in the sidebar and click 'Run Analytics' to view the AI forecast.")

if __name__ == "__main__":
    main()