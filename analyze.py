from utils.plot import plot_interference_results
from utils.data import UpdraftsDataset, Normalizer, remove_roll_moment
from networks.tcn import TCN
import torch
from torch.utils.data import DataLoader
import yaml
import numpy as np
import os
import json
import pandas as pd


# Settings:
CONFIG_PATH = "config/config_v18.yaml"
WAYPOINTS_PATH = "dataset_generation/waypoints.json"
MODEL_PATH = "models/model_v18.pth"
DATASET_DIR = "dataset/v3"
TEST_FOLDER = "test_pf"
X_FOLDER = "x"
Y_FOLDER = "y"
SHUFFLE = False
IGNORE_ROLL_MOMENT = False
REAL_WORLD_DATA = None #"dataset/real_world_data.csv"  # or None if it should not be used
PICKED_DATAPOINT = 14
PLOT_PF_ESTIMATE = False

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
if IGNORE_ROLL_MOMENT:
    x_transforms = (normalizer.normalize_x, remove_roll_moment, np.transpose)
else:
    x_transforms = (normalizer.normalize_x, np.transpose)
data_test = UpdraftsDataset(os.path.join(DATASET_DIR, TEST_FOLDER, X_FOLDER),
                            os.path.join(DATASET_DIR, TEST_FOLDER, Y_FOLDER),
                            x_transforms, normalizer.normalize_y)

# Configure dataloader
dataloader_test = DataLoader(data_test, batch_size=1, shuffle=SHUFFLE)

# Load a datapoint
iterator = iter(dataloader_test)
for _ in range(PICKED_DATAPOINT):
    _, _ = next(iterator)
x, y = next(iterator)

# Move data to device
x, y = x.float().to(device), y.float().to(device)

# Configure network
model = TCN(config).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# Get prediction
with torch.no_grad():
    # Compute prediction
    pred = model(x)

y = y.cpu().numpy()
y = normalizer.unnormalize_y(y)
y = np.squeeze(y)

x = x.cpu().numpy()
x = np.squeeze(x)
x = np.transpose(x)
if IGNORE_ROLL_MOMENT:
    x = normalizer.unnormalize_x(np.hstack((x, np.zeros((len(x), 1)))))
else:
    x = normalizer.unnormalize_x(x)

pred = pred.cpu().numpy()
pred = normalizer.unnormalize_y(pred)
pred = np.squeeze(pred)

waypoints = np.array(waypoints)

# Get particle filter estimate
if PLOT_PF_ESTIMATE:
    with open(os.path.join(f"pf_estimates/{PICKED_DATAPOINT}.json")) as f:
        estimate = json.load(f)
    pred1 = np.array(estimate)[:, 0].flatten()
    pred2 = np.array(estimate)[:, 1].flatten()
    pred3 = np.array(estimate)[:, 2].flatten() # -1*np.ones_like(pred1)
    pred = np.hstack((pred1, pred2, pred3))

plot_interference_results(x, y, pred, None, config)

print("Done")
