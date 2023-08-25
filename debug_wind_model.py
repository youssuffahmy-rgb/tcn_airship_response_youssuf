from physics.wind import Wind
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from matplotlib import cm
import yaml

# Settings
PARAMETERS_PATH = "config/config_v0.yaml"
SAMPLE_POINTS_PER_AXIS = 200  # For creating the vertical wind field map


def main():
    # Load config file
    with open(PARAMETERS_PATH) as f:
        config = yaml.safe_load(f)

    # Get wind field
    wind = Wind(config)

    # Create vertical wind field map
    # TODO: Make this faster and elegant
    north_min, north_max = 0, config["path"]["field_size"][0]
    east_min, east_max = 0, config["path"]["field_size"][1]
    north_1d = np.linspace(north_min, north_max, SAMPLE_POINTS_PER_AXIS)
    east_1d = np.linspace(east_min, east_max, SAMPLE_POINTS_PER_AXIS)
    north_2d, east_2d = np.meshgrid(north_1d, east_1d)
    updraft_map = np.zeros((SAMPLE_POINTS_PER_AXIS, SAMPLE_POINTS_PER_AXIS))
    for n in range(SAMPLE_POINTS_PER_AXIS):
        for e in range(SAMPLE_POINTS_PER_AXIS):
            pos = np.array((north_1d[n], north_1d[e]))
            updraft_map[n, e] = -wind.get_vertical_wind(pos)

    # Plot vertical wind field map in 3D
    fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
    ax.plot_surface(north_2d, east_2d, updraft_map, cmap=cm.coolwarm)
    ax.set_xlabel('North [m]')
    ax.set_ylabel('East [m]')
    ax.set_zlabel('Vertical Wind Speed [m/s]')
    plt.show()


if __name__ == '__main__':
    main()
