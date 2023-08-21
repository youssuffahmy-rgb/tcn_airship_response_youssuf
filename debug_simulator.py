from dataset_generator.simulator import Simulator
from utils import plot
from models.glider import Glider
from models.wind import Wind
import numpy as np
import yaml
import json

# Settings
CONFIG_FILE_PATH = "config/config_v0.yaml"
WAYPOINTS_FILE_PATH = "dataset_generator/waypoints.json"
RUNS = 2

# Load config file
with open(CONFIG_FILE_PATH) as f:
    config = yaml.safe_load(f)

# Load waypoints
with open(WAYPOINTS_FILE_PATH) as f:
    waypoints_list = json.load(f)
waypoints = np.array(waypoints_list)

# Initialize simulator
simulator = Simulator(config)

# Run simulation
for _ in range(RUNS):
    # Initialize models
    wind = Wind(config)
    glider = Glider(config, waypoints, wind.get_wind)

    results = simulator.simulate(glider, wind)

    plot.plot_simulation_results(results, waypoints, wind, config, output_file_path="simulation_result.pdf")
