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

DARK_BLUE = "#00519E"
LIGHT_BLUE = "#00BEFF"
ORANGE = "#FFC000"
GREEN = "#009051"

# Settings:
CONFIG_PATH = "config/config_v17.yaml"
WAYPOINTS_PATH = "dataset_generation/waypoints.json"
MODEL_PATH = "models/model_v17.pth"
DATASET_DIR = "dataset/v3"
TEST_FOLDER = "test_pf"
X_FOLDER = "x"
Y_FOLDER = "y"
SHUFFLE = True
IGNORE_ROLL_MOMENT = True
REAL_WORLD_DATA = None #"dataset/real_world_data.csv"  # or None if it should not be used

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

if REAL_WORLD_DATA is None:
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
    x, y = next(iter(dataloader_test))

    # Move data to device
    x, y = x.float().to(device), y.float().to(device)
else:
    x_orig = pd.read_csv(REAL_WORLD_DATA)
    x_orig = x_orig.drop(columns=["t"])
    x_orig = x_orig.to_numpy()
    zeros = np.zeros((len(x_orig),1))
    x_orig = np.hstack((x_orig, zeros))
    x = normalizer.normalize_x(x_orig)
    x = remove_roll_moment(x)
    x = x.T
    x = torch.Tensor(x).float().to(device)
    x = torch.unsqueeze(x, 0)

    y = np.array((100,200, 50, 3, 300, 400, 50, 3, -1, -1, -1, -1))
    y = y[None, :]
    y = normalizer.normalize_y(y)
    y = torch.Tensor(y).float().to(device)
    y = torch.unsqueeze(y, 0)




# Configure network
model = TCN(config).to(device)
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

# Get prediction
with torch.no_grad():
    # Compute prediction
    pred = model(x)

if REAL_WORLD_DATA:
    x = x_orig
else:
    x = x.cpu().numpy()
    x = np.squeeze(x)
    x = np.transpose(x)
    if IGNORE_ROLL_MOMENT:
        x = normalizer.unnormalize_x(np.hstack((x, np.zeros((len(x), 1)))))
    else:
        x = normalizer.unnormalize_x(x)

y = y.cpu().numpy()
y = normalizer.unnormalize_y(y)
y = np.squeeze(y)

pred = pred.cpu().numpy()
pred = normalizer.unnormalize_y(pred)
pred = np.squeeze(pred)

waypoints = np.array(waypoints)

plot_interference_results(x, y, pred, None, config)

print("Done")
