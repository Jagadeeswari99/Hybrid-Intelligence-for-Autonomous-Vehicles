import streamlit as st
import numpy as np
import pandas as pd
import random
import time

# Initialize session state
if 'system_active' not in st.session_state:
    st.session_state.system_active = False
if 'current_mode' not in st.session_state:
    st.session_state.current_mode = 'DRIVER_ASSISTANCE'
if 'speed' not in st.session_state:
    st.session_state.speed = 0
if 'steering_angle' not in st.session_state:
    st.session_state.steering_angle = 0
if 'decision_source' not in st.session_state:
    st.session_state.decision_source = 'human'
if 'notifications' not in st.session_state:
    st.session_state.notifications = []

# Generate random objects (environment simulation)
def generate_random_objects():
    object_types = ['vehicle', 'pedestrian', 'bicycle', 'obstacle']
    objects = [
        {
            "type": random.choice(object_types),
            "distance": random.uniform(10, 100),
            "relative_speed": random.uniform(-10, 10)
        }
        for _ in range(random.randint(1, 5))
    ]
    return objects

# Process system cycle
def process_cycle():
    if not st.session_state.system_active:
        return
    
    # Update environment
    objects = generate_random_objects()
    signal_state = random.choice(["green", "yellow", "red"])
    
    # Adjust speed based on traffic signal
    target_speed = 50 if signal_state == "green" else (20 if signal_state == "yellow" else 0)
    st.session_state.speed = max(0, min(70, st.session_state.speed + (target_speed - st.session_state.speed) * 0.1))
    
    # Random steering adjustments
    st.session_state.steering_angle += random.uniform(-1, 1) * 0.1
    st.session_state.steering_angle = max(-1, min(1, st.session_state.steering_angle))
    
    # Decision source logic
    sources = ['AI', 'Human', 'Fallback']
    st.session_state.decision_source = random.choices(sources, weights=[0.6, 0.3, 0.1])[0]
    
    # Add occasional notifications
    if random.random() < 0.3:
        messages = [
            "Traffic conditions updated",
            "Pedestrian detected ahead",
            "System functioning normally",
            "GPS signal strong"
        ]
        st.session_state.notifications.append(random.choice(messages))
        if len(st.session_state.notifications) > 5:
            st.session_state.notifications.pop(0)
    
# UI Components
st.title("🚗 Hybrid Intelligence for Autonomous Vehicles")

# Toggle system state
if st.button("Activate System" if not st.session_state.system_active else "Deactivate System", key="toggle"):
    st.session_state.system_active = not st.session_state.system_active
    process_cycle()
    st.rerun()

# Display system status
st.write(f"**System Status:** {'🟢 Active' if st.session_state.system_active else '🔴 Inactive'}")
st.write(f"**Current Mode:** {st.session_state.current_mode}")
st.write(f"**Speed:** {st.session_state.speed:.1f} mph")
st.write(f"**Steering Angle:** {st.session_state.steering_angle:.2f}")
st.write(f"**Decision Source:** {st.session_state.decision_source}")

# Emergency stop button
if st.button("Emergency Stop", key="emergency_stop"):
    st.session_state.speed = 0
    st.session_state.steering_angle = 0
    st.session_state.current_mode = "DRIVER_ASSISTANCE"
    st.session_state.notifications.append("⚠️ EMERGENCY STOP ACTIVATED!")
    st.rerun()

# Mode selection
mode_options = ["DRIVER_ASSISTANCE", "PARTIAL_AUTOMATION", "CONDITIONAL_AUTOMATION", "HIGH_AUTOMATION", "FULL_HYBRID"]
st.session_state.current_mode = st.selectbox("Select Operational Mode", mode_options, index=mode_options.index(st.session_state.current_mode))

# Display notifications
st.subheader("Notifications")
for note in st.session_state.notifications[-5:]:
    st.write(f"- {note}")

# Run system cycle every second when active
if st.session_state.system_active:
    time.sleep(1)
    process_cycle()
    st.rerun()
