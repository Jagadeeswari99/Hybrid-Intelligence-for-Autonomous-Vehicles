import streamlit as st
import plotly.express as px
import pydeck as pdk
import numpy as np
import pandas as pd

# Set Page Config
st.set_page_config(page_title='Hybrid AI Dashboard', layout='wide', page_icon='🚗')

# Custom CSS for Futuristic Look
st.markdown("""
    <style>
        body { background-color: #121212; color: #fff; }
        .css-18e3th9 { background-color: #121212; }
        .css-1d391kg { color: #fff; }
        .stSidebar { background-color: #1e1e1e; }
    </style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.title("🔍 Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Live Predictions", "3D Visualization"])

# Dashboard Page
if page == "Dashboard":
    st.title("🚀 Hybrid AI Autonomous Vehicle Dashboard")
    st.subheader("Real-time Data Insights & Analytics")
    
    # Sample Data
    data = pd.DataFrame({
        'speed': np.random.randint(30, 120, 50),
        'drift_angle': np.random.uniform(-10, 10, 50),
        'timestamp': pd.date_range(start='1/1/2024', periods=50, freq='T')
    })
    
    # Line Chart
    fig = px.line(data, x='timestamp', y='speed', title='Speed Variation Over Time', markers=True)
    st.plotly_chart(fig, use_container_width=True)
    
    # Gauge Meter
    speed_gauge = px.scatter_polar(r=[data['speed'].iloc[-1]], theta=[0], range_r=[0, 200], title='Current Speed')
    st.plotly_chart(speed_gauge)

# Live Predictions Page
elif page == "Live Predictions":
    st.title("🤖 AI-Powered Predictions")
    st.subheader("Real-time Model Output")
    
    # Input fields
    speed_input = st.slider("Vehicle Speed (km/h)", 0, 150, 60)
    angle_input = st.slider("Steering Angle (degrees)", -30, 30, 0)
    
    # Dummy Prediction
    predicted_risk = np.abs(angle_input) / speed_input if speed_input != 0 else 0
    risk_level = "High" if predicted_risk > 0.1 else "Low"
    
    st.metric("Risk Level", risk_level)

# 3D Visualization Page
elif page == "3D Visualization":
    st.title("🌍 3D Map of Vehicle Movement")
    
    # Dummy GPS Data
    df = pd.DataFrame({
        'lat': np.linspace(37.76, 37.77, 50),
        'lon': np.linspace(-122.42, -122.41, 50)
    })
    
    # PyDeck Map
    st.pydeck_chart(pdk.Deck(
        map_style='mapbox://styles/mapbox/dark-v9',
        initial_view_state=pdk.ViewState(latitude=37.765, longitude=-122.415, zoom=14, pitch=50),
        layers=[pdk.Layer('ScatterplotLayer', df, get_position=['lon', 'lat'], get_color=[0, 255, 0], get_radius=100)]
    ))

st.sidebar.text("🚗 AI for Autonomous Vehicles")
