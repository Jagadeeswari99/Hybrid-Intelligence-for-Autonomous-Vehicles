# scripts/train_lstm.py
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

# ✅ Load Processed Data
df = pd.read_csv("dataset/processed_data.csv")
features = ["speed", "acceleration", "steering_angle"]
target = ["future_x", "future_y"]

# ✅ Normalize Data
scaler = MinMaxScaler()
df[features + target] = scaler.fit_transform(df[features + target])

# ✅ Convert Data to Sequences
SEQ_LEN = 10
X, Y = [], []
for i in range(len(df) - SEQ_LEN):
    X.append(df[features].iloc[i : i + SEQ_LEN].values)
    Y.append(df[target].iloc[i + SEQ_LEN].values)

X, Y = np.array(X), np.array(Y)

# ✅ Define LSTM Model
class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, output_dim=2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1])

# ✅ Train LSTM Model
device = torch.device("cpu")
model = LSTMModel(len(features)).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

X_train = torch.tensor(X, dtype=torch.float32).to(device)
Y_train = torch.tensor(Y, dtype=torch.float32).to(device)

for epoch in range(10):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, Y_train)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}: Loss = {loss.item()}")

# ✅ Save Model
torch.save(model.state_dict(), "models/lstm_model.pth")
print("✅ LSTM Model Trained & Saved!")
