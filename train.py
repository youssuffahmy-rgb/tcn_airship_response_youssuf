from utils.data import UpdraftsDataset, Normalizer
import yaml
import torch
import torch.nn
from torch.utils.data import DataLoader

# Settings:
# TODO: Rewrite script as command line tool
DIR_X_TRAIN = "dataset/v0/train/x"
DIR_Y_TRAIN = "dataset/v0/train/y"
DIR_X_VAL = "dataset/v0/val/x"
DIR_Y_VAL = "dataset/v0/val/y"
CONFIG = "config/config_v0.yaml"
BATCH_SIZE = 64

# Load config
with open(CONFIG) as f:
    config = yaml.safe_load(f)

# Init normalization
normalizer = Normalizer(config)

# Configure dataset and dataloader
data_train = UpdraftsDataset(DIR_X_TRAIN, DIR_Y_TRAIN, normalizer.normalize_x, normalizer.normalize_y)
data_val = UpdraftsDataset(DIR_X_VAL, DIR_Y_VAL, normalizer.normalize_x, normalizer.normalize_y)
dataloader_train = DataLoader(data_train, batch_size=BATCH_SIZE, shuffle=True)
dataloader_val = DataLoader(data_val, batch_size=BATCH_SIZE, shuffle=True)

train_features, train_labels = next(iter(dataloader_train))

# TODO: Finish code
print("Done")
