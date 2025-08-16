import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import open3d as o3d
from ultralytics import YOLO
import time
import random

# === 🚗 Setup Dashboard === #
st.set_page_config(page_title="Hybrid AI-AV Dashboard", layout="wide")

st.title("🚗 Hybrid AI-Human Autonomous Driving Dashboard")
st.write("Real-time AI-driven vehicle monitoring with human intervention capabilities.")

# === 🛠️ Define Driving Modes === #
modes = ["Autonomous", "Assisted", "Manual"]
mode = st.sidebar.radio("🔄 Select Driving Mode", modes)

# === 📊 Load or Generate Data === #
@st.cache_data
def load_data():
    # Simulating real-time vehicle sensor data
    return pd.DataFrame({
        "Timestamp": pd.date_range(start="2025-03-08 12:00:00", periods=50, freq="S"),
        "Speed_kmh": np.random.randint(20, 120, 50),
        "Acceleration_m_s2": np.random.uniform(-5, 5, 50),
        "Steering_Angle_deg": np.random.uniform(-30, 30, 50),
        "AI_Confidence": np.random.uniform(60, 100, 50),
        "Obstacle_Distance_m": np.random.uniform(5, 100, 50),
        "Human_Override": np.random.choice([0, 1], 50, p=[0.85, 0.15])  # 15% Human override
    })

df = load_data()

# === 📊 Live Vehicle Metrics === #
st.subheader("📊 Real-Time Vehicle Metrics")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("🚀 Speed", f"{df['Speed_kmh'].iloc[-1]} km/h")
    st.metric("📉 Acceleration", f"{df['Acceleration_m_s2'].iloc[-1]:.2f} m/s²")

with col2:
    st.metric("🎯 Steering Angle", f"{df['Steering_Angle_deg'].iloc[-1]:.1f}°")
    st.metric("⚠️ Obstacle Distance", f"{df['Obstacle_Distance_m'].iloc[-1]:.1f} m")

with col3:
    st.metric("🤖 AI Confidence", f"{df['AI_Confidence'].iloc[-1]:.1f}%")
    st.metric("🛑 Human Override", "YES" if df["Human_Override"].iloc[-1] else "NO")

# === 📉 Dynamic Line Chart: Speed & Steering Angle === #
st.subheader("📈 Driving Pattern Over Time")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df["Timestamp"], y=df["Speed_kmh"], mode="lines", name="Speed (km/h)", line=dict(color="blue")))
fig.add_trace(go.Scatter(x=df["Timestamp"], y=df["Steering_Angle_deg"], mode="lines", name="Steering Angle (°)", line=dict(color="red")))
st.plotly_chart(fig, use_container_width=True)

# === 🛠️ AI Decision Analysis Panel === #
st.subheader("🤖 AI Decision-Making Insights")
if mode == "Autonomous":
    decision = "AI is handling all driving tasks."
elif mode == "Assisted":
    decision = "AI is assisting, but human can override critical decisions."
else:
    decision = "Manual mode - Human has full control."

st.info(f"🧠 AI Decision: {decision}")

if df["AI_Confidence"].iloc[-1] < 70:
    st.warning("⚠️ AI confidence is low. Human override may be required!")

# === 🔀 Human Override Panel === #
if mode != "Autonomous":
    st.subheader("🛠️ Human Override Control")
    override = st.toggle("🛑 Engage Manual Control")
    
    if override:
        steering = st.slider("🎯 Adjust Steering Angle", -30, 30, 0)
        braking = st.slider("🛑 Adjust Braking Intensity", 0, 100, 50)
        acceleration = st.slider("⚡ Adjust Acceleration", -5, 5, 0)
        st.success(f"✅ Human override applied: Steering {steering}°, Braking {braking}%, Acceleration {acceleration} m/s²")

# === 🌍 3D Environment Visualization === #
st.subheader("🌍 Vehicle & Obstacle Positioning (3D)")

# Simulated point cloud for vehicle environment
pcd = o3d.geometry.PointCloud()
points = np.random.uniform(-10, 10, (100, 3))  # Random point cloud for demo
pcd.points = o3d.utility.Vector3dVector(points)

# Show the 3D visualization (Disabled in Streamlit but can be used in standalone Open3D viewer)
o3d.io.write_point_cloud("sample_environment.ply", pcd)
st.write("🚗 AI-Detected Objects & Environment (Rendered in Open3D)")

# === 🔄 Continuous Update Simulation === #
st.subheader("🔄 Live AI-Human Interaction Summary")

# Simulated AI vs Human override stats
ai_handled = df["Human_Override"].value_counts().get(0, 0)
human_intervened = df["Human_Override"].value_counts().get(1, 0)

st.progress(ai_handled / (ai_handled + human_intervened) if (ai_handled + human_intervened) > 0 else 1)
st.write(f"🤖 AI successfully handled **{ai_handled}** decisions")
st.write(f"👤 Human intervened in **{human_intervened}** cases")

# === 🎯 AI Learning Summary === #
st.subheader("📚 AI Learning Curve (From Human Corrections)")
st.line_chart(np.cumsum(np.random.randint(0, 2, 50)))  # Simulated AI learning graph

st.success("🎉 Dashboard Running: AI-Human Collaboration in Real-Time!")

