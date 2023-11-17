import numpy as np
import pandas as pd
import os
from torch.utils.data import Dataset
from utils.code_snippets import extract_keys,has_key

class Normalizer:
    def __init__(self, config):
        self.config = config
        config_norm = config["normalization"]

        self.l = config_norm["output_range"][0]
        self.u = config_norm["output_range"][1]

        # Set min and max arrays for x
        self.min_x = np.array([minimum for minimum, maximum in config_norm["training_data_range"].values()])
        self.max_x = np.array([maximum for maximum, maximum in config_norm["training_data_range"].values()])

        # Set min and max arrays for y
        self.min_y = np.array([minimum for minimum, maximum in config_norm["labels_and_predictions_range"].values()])
        self.max_y = np.array([maximum for maximum, maximum in config_norm["labels_and_predictions_range"].values()])
       

    def normalize_x(self, x):
        return (x - self.min_x) / (self.max_x - self.min_x) * (self.u - self.l) + self.l

    def unnormalize_x(self, x):
        x =  (x - self.l) / (self.u - self.l) * (self.max_x - self.min_x) + self.min_x
        return 

    def normalize_y(self, y):
        y_return = (y - self.min_y) / (self.max_y - self.min_y) * (self.u - self.l) + self.l
        # print(y_return)
        return y_return


    def unnormalize_y(self, y):
        min_y = np.transpose(np.tile(self.min_y,(self.config["network"]["sequence_length"],1)))
        max_y = np.transpose(np.tile(self.max_y,(self.config["network"]["sequence_length"],1)))

        y = (y - self.l) / (self.u - self.l) * (max_y - min_y) + min_y
        return y


class BlimpResponseDataset(Dataset):
    def __init__(self, x_dir, y_dir,config , x_transform=None, y_transform=None):
        self.x_dir = x_dir
        self.y_dir = y_dir
        self.x_transform = x_transform
        self.y_transform = y_transform
        self.config = config

    def __len__(self):
        return len([f for f in os.listdir(self.y_dir) if os.path.isfile(os.path.join(self.y_dir, f))])

    def __getitem__(self, idx):
        # Load and process feature (x)
        x_path = os.path.join(self.x_dir, f"{idx}.csv")
        x = pd.read_csv(x_path)
        # x = x.drop(columns=["t"])
        observations = list(extract_keys(self.config["normalization"]["training_data_range"]))
        # print("observation:",observations)
        x = x[observations].to_numpy()
        # print("np.shape(x)",np.shape(x))
        if not len(x) == self.config["dataset_info"]["sequence_length"]:
            print(f"{idx}.csv",len(x))
        if self.x_transform:
            try:
                for t in self.x_transform:  # Multiple transform functions
                    x = t(x)
            except TypeError:  # Only one transform function
                x = self.x_transform(x)
        

        # Load and process label (y)
        y_path = os.path.join(self.y_dir, f"{idx}.csv")
        y = pd.read_csv(y_path)
        labels = extract_keys(self.config["normalization"]["labels_and_predictions_range"])
        # print("labels =",labels)
        y = y[labels].to_numpy()

        # y = np.array([y["a_x"].to_numpy()[0],y["b_x"].to_numpy()[0],y["c_x"].to_numpy()[0],y["d_x"].to_numpy()[0],y["a_y"].to_numpy()[0],y["b_y"].to_numpy()[0],y["c_y"].to_numpy()[0],y["d_y"].to_numpy()[0],y["a_z"].to_numpy()[0],y["b_z"].to_numpy()[0],y["c_z"].to_numpy()[0],y["d_z"].to_numpy()[0]])
        # print("||| shape: ",np.shape(y))
        # y = y.to_numpy()
        if self.y_transform:
            try:
                for t in self.y_transform:  # Multiple transform functions
                    y = t(y)
            except TypeError:  # Only one transform function

                y = self.y_transform(y)
        return x, y


def remove_roll_moment(x):
    return x[:, :-1]
