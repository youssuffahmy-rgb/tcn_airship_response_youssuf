from dataset_generation.simulator import Simulator
from physics.wind import Wind
from physics.glider import Glider
import numpy as np
import pandas as pd
import random

class DataGenerator:
    """
    Class to generate the items of a dataset for thermal updraft detection according to the provided config, physics,
    and waypoints.
    """

    def __init__(self, config, wind_physics_class, glider_physics_class, waypoints, path_transformations=None):
        """
        Initiates a DataGenerator that generates the items of a dataset for thermal updraft detection according to the
        provided config, physics, and waypoints.
        """
        # Store config, physics, and waypoints
        self.config = config
        self.waypoints = waypoints
        self.path_transformations = path_transformations
        self.wind_model = wind_physics_class
        self.glider_model = glider_physics_class

        # Initialize simulator
        self.simulator = Simulator(config)

        # Calc sampling info
        self.steps_to_skip = int(config["simulation"]["dt_output_sequence"] / config["simulation"]["dt_simulation"])

        # Get max number of updrafts
        self.n_updrafts_max = config["updrafts"]["n"][1]

        # Prepare column names for labels
        self.column_names_labels = []
        for i in range(self.n_updrafts_max):
            self.column_names_labels += [f"p_n_th_{i}", f"p_e_th_{i}", f"w_th_{i}", f"r_th_{i}"]

    def generate_data(self, output_file_paths):
        """
        Generates one pair of features and corresponding labels and saves it as csv files.
        """
        # Run new simulations until the required sequence length is obtained
        while True:
            # Prepare waypoints
            waypoints = self.waypoints
            applied_transformations = []
            if self.path_transformations is not None:
                for path_transformation in self.path_transformations:
                    if random.choice([True, False]):
                        waypoints = path_transformation(waypoints)
                        applied_transformations.append(path_transformation.__name__)

            # Initialize new wind field and glider instance
            wind = self.wind_model(self.config)
            glider = self.glider_model(self.config, waypoints, wind.get_wind)

            # Simulate
            simulation_result = self.simulator.simulate(glider, wind)

            if (int(len(simulation_result["t"]) / self.steps_to_skip) >=
                    self.config["simulation"]["output_sequence_length"]):
                break

        # Get label (updraft ground truth)
        y = -np.ones((1, 4 * self.n_updrafts_max))  # output padding with -1
        updrafts_sorted = sorted(wind.updrafts, key=lambda u: u.w, reverse=True)  # Sort -> stronger updrafts first
        for i, updraft in enumerate(updrafts_sorted):  # Fill label variable
            y[0, 4*i:4*i + 4] = updraft.get_info()
        y = pd.DataFrame(y, columns=self.column_names_labels)

        # Get features (sequence of simulated sensor measurements)
        x = pd.DataFrame(simulation_result)
        x = x[["t", "p_n_gl", "p_e_gl", "w_th", "L_th"]]  # Pick relevant data
        x["t"] -= x["t"][0]  # Let t start at 0 s
        x = x[::self.steps_to_skip]  # Resample to match desired sample period of output sequences
        x = x.reset_index(drop=True)  # Reset index after resampling
        x = x[:self.config["simulation"]["output_sequence_length"]]  # Truncate too long sequences

        # Get info
        info = pd.Series(applied_transformations+[wind.n_updrafts])

        # Save to csv files
        y.to_csv(output_file_paths["y"], index=False, float_format='%.4E')
        x.to_csv(output_file_paths["x"], index=False, float_format='%.4E')
        info.to_csv(output_file_paths["info"], index=False, header=False)
