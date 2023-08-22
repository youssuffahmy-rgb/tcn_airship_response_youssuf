import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FormatStrFormatter


def plot_simulation_results(results, waypoints, wind, config, show_in_window=True, output_file_path=None):
    """
    Plots the simulation results. If an output file path is provided, the plot will be saved.
    """
    # Prepare plot
    fig = plt.figure("Simulation Results", constrained_layout=True)
    fig.set_size_inches(11.69, 8.27)  # Set size to DIN A4
    if wind.n_updrafts == 1:
        fig.suptitle(f"Simulation Results with 1 Updraft")
    else:
        fig.suptitle(f"Simulation Results with {wind.n_updrafts} Updrafts")
    grid = gridspec.GridSpec(nrows=3, ncols=2, figure=fig)
    ax_map = fig.add_subplot(grid[0:2, 0])
    ax_induced_roll_moment = fig.add_subplot(grid[0, 1])
    ax_updraft_velocity = fig.add_subplot(grid[1, 1])
    ax_altitude = fig.add_subplot(grid[2, :])

    # Plot the desired flight path, the actual flight path, and the updrafts
    north_min, north_max = 0, config["path"]["field_size"][0] + 100
    east_min, east_max = 0, config["path"]["field_size"][1]
    ax_map.set_title("Map")
    ax_map.set_xlim(east_min, east_max)
    ax_map.set_xticks(np.arange(east_min, east_max, step=100))
    ax_map.set_xlabel("east [m]")
    ax_map.set_ylim(north_min, north_max)
    ax_map.set_yticks(np.arange(north_min, north_max, step=100))
    ax_map.set_ylabel("north [m]")
    ax_map.grid(True)
    ax_map.set_aspect('equal', adjustable='box')
    ax_map.plot(waypoints[:, 1], waypoints[:, 0], color="gray", linestyle="dashed")  # Plot the desired flight path
    ax_map.plot(results["p_e_gl"], results["p_n_gl"], color="orange")  # Plot the actual flight path
    for updraft in wind.updrafts:  # Plot the updrafts
        updraft_pos = tuple(np.flip(updraft.pos))  # Note that here the x-axis shows the east coordinate
        ax_map.add_patch(plt.Circle(updraft_pos, 0.33 * updraft.r, color='deepskyblue', fill=False))
        ax_map.add_patch(plt.Circle(updraft_pos, 0.66 * updraft.r, color='skyblue', fill=False))
        ax_map.add_patch(plt.Circle(updraft_pos, updraft.r, color='lightskyblue', fill=False))
    ax_map.legend(("Desired flight path", "Actual flight path", "Updrafts"))

    # Plot the induced roll moment against the flight time
    ax_induced_roll_moment.set_title("Induced Roll Moment")
    ax_induced_roll_moment.set_xlabel("t [s]")
    ax_induced_roll_moment.set_ylabel("induced roll moment [Nm]")  # TODO: Check if unit is correct
    # ax_induced_roll_moment.yaxis.set_major_formatter(FormatStrFormatter('%5.3f'))
    ax_induced_roll_moment.plot(results["t"], results["L_th"], color="deepskyblue")

    # Plot the vertical wind velocity against the flight time
    ax_updraft_velocity.set_title("Updraft Velocity")
    ax_updraft_velocity.set_xlabel("t [s]")
    ax_updraft_velocity.set_ylabel("updraft velocity [m/s]")
    # ax_updraft_velocity.yaxis.set_major_formatter(FormatStrFormatter('%5.0f'))
    ax_updraft_velocity.plot(results["t"], results["w_th"], color="deepskyblue")

    # Plot the altitude against the flight time
    ax_altitude.set_title("Altitude")
    ax_altitude.set_xlabel("t [s]")
    ax_altitude.set_ylabel("altitude [m]")
    ax_altitude.plot(results["t"], [-p_d for p_d in results["p_d_gl"]], color="orange")

    # Save plot?
    if output_file_path:
        plt.savefig(output_file_path)

    # Show plot?
    if show_in_window:
        plt.show()
