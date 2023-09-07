from dataset_generation.path_generator import PathGenerator
import matplotlib.pyplot as plt
import numpy as np
import yaml

# Settings
CONFIG_FILE_PATH = "config/config_v0.yaml"
WAYPOINTS_FILE_PATH = "dataset_generation/waypoints_debug.json"


def main():
    # Load config file
    with open(CONFIG_FILE_PATH) as f:
        config = yaml.safe_load(f)

    # Generate waypoints
    path_gen = PathGenerator(config)
    waypoints = path_gen.get_waypoints()

    # Transform
    #waypoints = PathGenerator.rotate_90_deg(waypoints)
    #waypoints = PathGenerator.flip_vertically(waypoints)
    #waypoints = PathGenerator.flip_horizontally(waypoints)

    # Save waypoints
    PathGenerator.save_waypoints_as_json_file(waypoints, WAYPOINTS_FILE_PATH)

    # Set plot settings
    north_min, north_max = 0, config["path"]["field_size"][0]
    east_min, east_max = 0, config["path"]["field_size"][1]
    plt.xlim((east_min, east_max))
    plt.xticks(np.arange(east_min, east_max, step=100))
    plt.xlabel("East [m]")
    plt.ylim((north_min, north_max))
    plt.yticks(np.arange(north_min, north_max, step=100))
    plt.ylabel("North [m]")
    plt.grid()
    ax = plt.gca()
    ax.set_aspect('equal', adjustable='box')

    # Plot waypoints
    plt.plot(waypoints[:, 1], waypoints[:, 0])
    plt.plot(waypoints[0, 1], waypoints[0, 0], "og")
    plt.plot(waypoints[-1, 1], waypoints[-1, 0], "or")
    plt.show()


if __name__ == '__main__':
    main()
