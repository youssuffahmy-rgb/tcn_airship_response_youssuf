import numpy as np
import pandas as pd
import os
from torch.utils.data import Dataset


class Normalizer:
    def __init__(self, config):
        n_updrafts_max = config["updrafts"]["n"][1]
        config_norm = config["normalization"]

        self.l = config_norm["output_range"][0]
        self.u = config_norm["output_range"][1]

        # Set min and max arrays for x
        self.min_x = np.array([minimum for minimum, maximum in config_norm["training_data_range"].values()])
        self.max_x = np.array([maximum for maximum, maximum in config_norm["training_data_range"].values()])

        # Set min and max arrays for y
        self.min_y = np.array([minimum for minimum, maximum in config_norm["labels_and_predictions_range"].values()])
        self.max_y = np.array([maximum for maximum, maximum in config_norm["labels_and_predictions_range"].values()])
        self.min_y = np.tile(self.min_y, n_updrafts_max)  # Take into account that values for n_updrafts_max can be in y
        self.max_y = np.tile(self.max_y, n_updrafts_max)

    def normalize_x(self, x):
        return (x - self.min_x) / (self.max_x - self.min_x) * (self.u - self.l) + self.l

    def normalize_y(self, y):
        return (y - self.min_y) / (self.max_y - self.min_y) * (self.u - self.l) + self.l


class UpdraftsDataset(Dataset):
    def __init__(self, x_dir, y_dir, x_transform=None, y_transform=None):
        self.x_dir = x_dir
        self.y_dir = y_dir
        self.x_transform = x_transform
        self.y_transform = y_transform

    def __len__(self):
        return len([f for f in os.listdir(self.y_dir) if os.path.isfile(os.path.join(self.y_dir, f))])

    def __getitem__(self, idx):
        # Load and process feature (x)
        x_path = os.path.join(self.x_dir, f"{idx}.csv")
        x = pd.read_csv(x_path)
        x = x.drop(columns=["t"])
        x = x.to_numpy()
        if self.x_transform:
            x = self.x_transform(x)

        # Load and process label (y)
        y_path = os.path.join(self.y_dir, f"{idx}.csv")
        y = pd.read_csv(y_path)
        y = y.to_numpy()
        if self.y_transform:
            y = self.y_transform(y)

        return x, y
