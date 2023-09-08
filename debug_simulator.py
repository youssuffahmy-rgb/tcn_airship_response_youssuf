from dataset_generation.simulator import Simulator
from utils import plot
from physics.glider import Glider
from physics.wind import Wind
import numpy as np
import yaml
import json

# Settings
CONFIG_FILE_PATH = "config/config_debug.yaml"
WAYPOINTS_FILE_PATH = "dataset_generation/waypoints_debug.json"
RUNS = 1
SHOW_PLOTS = True
MAX_STEPS = 35000  # Stop after this number of simulation steps


def main():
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
        # Initialize physics
        wind = Wind(config)
        glider = Glider(config, waypoints, wind.get_wind)

        results = simulator.simulate(glider, wind)

        if MAX_STEPS:
            results = {k: l[:MAX_STEPS] for k, l in results.items()}

        plot.plot_simulation_results(results, waypoints, wind, config,
                                     show_in_window=SHOW_PLOTS, output_file_path="simulation_result.pdf")

        print(f"Sequence length: {len(results['t'])/5}")


if __name__ == '__main__':
    main()
