from dataset_generation.data_generator import DataGenerator
from models.wind import Wind
from models.glider import Glider
from multiprocessing import Pool
from tqdm import tqdm
import numpy as np
import yaml
import json
import os

# Settings
CONFIG_FILE_PATH = "config/config_v0.yaml"
WAYPOINTS_FILE_PATH = "dataset_generation/waypoints.json"
INDEX_START = 0
INDEX_END = 999
FEATURES_DIR = "dataset/v0/x"
LABELS_DIR = "dataset/v0/y"


def main():
    # Load config file
    with open(CONFIG_FILE_PATH) as f:
        config = yaml.safe_load(f)

    # Load waypoints
    with open(WAYPOINTS_FILE_PATH) as f:
        waypoints_list = json.load(f)
    waypoints = np.array(waypoints_list)

    # Initialize data generator
    data_generator = DataGenerator(config, Wind, Glider, waypoints)

    # Create list of output file paths
    assert INDEX_START < INDEX_END
    output_file_paths = [{"x": os.path.join(FEATURES_DIR, f"{str(i)}.csv"),
                          "y": os.path.join(LABELS_DIR, f"{str(i)}.csv")}
                         for i in range(INDEX_START, INDEX_END+1)]

    # Generate dataset using parallel computing
    n_tasks = len(output_file_paths)
    chunksize = np.ceil(n_tasks / (4 * os.cpu_count()))  # Inspired by source code of pool.map
    with Pool() as pool:
        for _ in tqdm(pool.imap(data_generator.generate_data, output_file_paths, chunksize), total=n_tasks):
            pass


if __name__ == '__main__':
    main()
