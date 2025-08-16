import os
import pandas as pd
import numpy as np
import torch
import tensorflow as tf
from ultralytics import YOLO  # YOLOv8 for Perception
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Adam
import gym
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import PPO  # Reinforcement Learning for Planning

# ✅ Load Processed Data
data_path = "processed_data.csv"
if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Processed data file '{data_path}' not found! Please check.")

df = pd.read_csv(data_path)
print(f"✅ Data Loaded Successfully! Shape: {df.shape}")

### === 🚀 Train Perception Model (YOLOv8) === ###
print("🚀 Training Perception Model (YOLOv8)...")
model = YOLO("yolov8n.pt")  # Use a small pre-trained YOLOv8 model

dataset_path = r"C:\Users\JAGADEESWARI JM\HIsystem for AV\train_images"
if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"❌ Dataset folder '{dataset_path}' not found!")

results = model.train(data=dataset_path, epochs=10, batch=16, imgsz=640, save=True)
model.save("yolov8_perception_model.pt")
print("✅ YOLOv8 Training Complete!")

### === 🚀 Train Prediction Model (LSTM for Trajectory Forecasting) === ###
print("🚀 Training Prediction Model (LSTM)...")
X_train = np.array(df[['speed', 'acceleration', 'radar_range']])
y_train = np.array(df[['future_x', 'future_y']])
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))  # Reshape for LSTM input

lstm_model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    LSTM(32),
    Dense(2)  # Predict future (x, y) trajectory
])
lstm_model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
lstm_model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)
lstm_model.save("prediction_model.h5")
print("✅ LSTM Training Complete!")

### === 🚀 Train Planning Model (Actor-Critic Reinforcement Learning) === ###
print("🚀 Training Planning Model (Actor-Critic)...")
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, action_dim), nn.Tanh()
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1)  # Q-value output
        )
    
    def forward(self, state):
        action = self.actor(state)
        value = self.critic(state)
        return action, value

env = gym.make("CarRacing-v0")  # Use a simulated driving environment
agent = PPO("MlpPolicy", env, verbose=1)
agent.learn(total_timesteps=100000)
agent.save("planning_model.zip")
print("✅ Actor-Critic Training Complete!")

### === 🎯 Save Trained Models === ###
print("🎉 All Models Trained & Saved Successfully!")
