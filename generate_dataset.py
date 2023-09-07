from dataset_generation.data_generator import DataGenerator
from dataset_generation.path_generator import PathGenerator
from physics.wind import Wind
from physics.glider import Glider
from multiprocessing import Pool
from tqdm import tqdm
import numpy as np
import argparse
import yaml
import json
import os
import random


def parse_args():
    parser = argparse.ArgumentParser(description="Tool to generate a dataset for training a ML-based updraft estimator")
    parser.add_argument("config",
                        help="File path to a YAML file containing the config")
    parser.add_argument("waypoints",
                        help="File path to a JSON file containing a list of waypoints")
    parser.add_argument("--output_dir", default="",
                        help="Directory where the dataset is saved, default: in working directory")
    parser.add_argument("--dataset_name", default="dataset",
                        help="Name of the dataset, default: 'dataset'")
    parser.add_argument("--sub_folder", default="",
                        help="Sub folder, e.g., for train/val/test splits, default: no sub folder")
    parser.add_argument("--index_start", type=int, default=0,
                        help="Index of the first output dataset element, default: 0")
    parser.add_argument("--index_end", type=int, default=10000,
                        help="Index of the final output dataset element, index_end+1 - index_start defines the number "
                             "of generated dataset elements, default: 10000")
    parser.add_argument("--processes", type=int, default=os.cpu_count(),
                        help="Number of processes, default: use all cpu cores")
    parser.add_argument('--transform_path', action='store_true')
    return parser.parse_args()


def main(args):
    # Check if indices are valid
    assert args.index_start < args.index_end

    # Load config file
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Load waypoints
    with open(args.waypoints) as f:
        waypoints_list = json.load(f)
    waypoints = np.array(waypoints_list)

    # Initialize data generator
    if args.transform_path:
        path_transformations = (PathGenerator.rotate_90_deg, PathGenerator.flip_vertically, PathGenerator.flip_horizontally)
    else:
        path_transformations = None
    data_generator = DataGenerator(config, Wind, Glider, waypoints, path_transformations=path_transformations)

    # Prepare directories
    dir_x = os.path.join(args.output_dir, args.dataset_name, args.sub_folder, "x")
    dir_y = os.path.join(args.output_dir, args.dataset_name, args.sub_folder, "y")
    dir_info = os.path.join(args.output_dir, args.dataset_name, args.sub_folder, "info")
    os.makedirs(dir_x, exist_ok=True)
    os.makedirs(dir_y, exist_ok=True)
    os.makedirs(dir_info, exist_ok=True)

    # Create list of output file paths
    output_file_paths = [{"x": os.path.join(dir_x, f"{str(i)}.csv"),
                          "y": os.path.join(dir_y, f"{str(i)}.csv"),
                          "info": os.path.join(dir_info, f"{str(i)}.csv")
                          }
                         for i in range(args.index_start, args.index_end+1)]

    # Generate dataset using parallel computing
    print("Dataset generation started. Progress:")
    with Pool(args.processes) as pool:
        for _ in tqdm(pool.imap(data_generator.generate_data, output_file_paths),
                      total=len(output_file_paths), smoothing=0.001):
            pass
    print("Dataset generation completed.")


if __name__ == '__main__':
    args = parse_args()
    main(args)
