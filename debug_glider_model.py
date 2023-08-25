from physics.glider import Glider
from physics.wind import Wind
from utils import plot
import numpy as np
import yaml
import json

# Settings
CONFIG_FILE_PATH = "config/config_v0.yaml"
WAYPOINTS_FILE_PATH = "dataset_generation/waypoints.json"


def main():
    # Load config file
    with open(CONFIG_FILE_PATH) as f:
        config = yaml.safe_load(f)

    # Load waypoints
    with open(WAYPOINTS_FILE_PATH) as f:
        waypoints_list = json.load(f)
    waypoints = np.array(waypoints_list)

    # Initialize physics
    wind = Wind(config)
    glider = Glider(config, waypoints, wind.get_wind)

    # Simulate
    north_pos = []
    east_pos = []
    altitude = []
    updraft_velocity = []
    induced_roll_moment = []
    t = []
    t_i = 0
    is_tracking_path = True
    while is_tracking_path:
        # Perform one simulation step
        is_tracking_path = glider.step()

        # Stop simulation if end of path is reached
        if not is_tracking_path:
            break
        else:
            # Get new state of glider
            pos_i = glider.x[:3]
            velocity_i = glider.x[3:]
            theta_i = glider.control[0]  # Use commanded bank angle as approximation for the roll angle
            psi_i = glider.chi  # Use chi as approximation for psi since beta is assumed to be zero
            v_A_norm_i = glider.v_A_norm

            # Get wind data
            updraft_velocity_i = -wind.get_vertical_wind(pos_i[:2])
            induced_roll_moment_i = wind.get_induced_roll_moment(pos_i[:2], v_A_norm_i, theta_i, psi_i)

            # Update data lists
            north_pos.append(pos_i[0])
            east_pos.append(pos_i[1])
            altitude.append(-pos_i[2])
            updraft_velocity.append(updraft_velocity_i)
            induced_roll_moment.append(induced_roll_moment_i)

            # Update time list
            t_i += config["simulation"]["dt_simulation"]
            t.append(t_i)

    results = {"p_n_gl": north_pos,
               "p_e_gl": east_pos,
               "p_d_gl": [-alt for alt in altitude],
               "w_th": updraft_velocity,
               "L_th": induced_roll_moment,
               "t": t}
    plot.plot_simulation_results(results, waypoints, wind, config,
                                 show_in_window=True, output_file_path="simulation_result.pdf")

    # Print altitude at the end
    print(f"Altitude at the end: {altitude[-1]:.3f} m")


if __name__ == '__main__':
    main()
