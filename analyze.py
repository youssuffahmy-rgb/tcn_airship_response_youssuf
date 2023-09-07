from utils.plot import plot_interference_results
from utils.data import UpdraftsDataset, Normalizer
from networks.tcn import TCN
import torch
from torch.utils.data import DataLoader
import yaml
import numpy as np
import os
import json

# Settings:
CONFIG_PATH = "config/config_v10.yaml"
WAYPOINTS_PATH = "dataset_generation/waypoints.json"
MODEL_PATH = "models/model_v10.pth"
DATASET_DIR = "dataset/v0"
TEST_FOLDER = "test"
X_FOLDER = "x"
Y_FOLDER = "y"
SHUFFLE = True


# Set device for PyTorch
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available

# Load config
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Load waypoints
with open(WAYPOINTS_PATH) as f:
    waypoints = json.load(f)

# Init data normalization
normalizer = Normalizer(config)

# Configure dataset
data_test = UpdraftsDataset(os.path.join(DATASET_DIR, TEST_FOLDER, X_FOLDER),
                            os.path.join(DATASET_DIR, TEST_FOLDER, Y_FOLDER),
                            (normalizer.normalize_x, np.transpose), normalizer.normalize_y)

# Configure dataloader
dataloader_test = DataLoader(data_test, batch_size=1, shuffle=SHUFFLE)

# Configure network
model = TCN(config).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# Get prediction
with torch.no_grad():
    x, y = next(iter(dataloader_test))
    # Move data to device
    x, y = x.float().to(device), y.float().to(device)

    # Compute prediction and loss
    pred = model(x)

x = x.cpu().numpy()
x = np.squeeze(x)
x = np.transpose(x)
x = normalizer.unnormalize_x(x)

y = y.cpu().numpy()
y = normalizer.unnormalize_y(y)
y = np.squeeze(y)

pred = pred.cpu().numpy()
pred = normalizer.unnormalize_y(pred)
pred = np.squeeze(pred)

waypoints = np.array(waypoints)

plot_interference_results(x, y, pred, waypoints, config)

print("Done")
