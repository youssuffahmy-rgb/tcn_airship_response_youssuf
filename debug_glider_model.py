from models.glider import Glider
from models.wind import Wind
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import yaml
import json

# Settings
CONFIG_FILE_PATH = "config/config_v0.yaml"
WAYPOINTS_FILE_PATH = "dataset_generator/waypoints.json"

# Load config file
with open(CONFIG_FILE_PATH) as f:
    config = yaml.safe_load(f)

# Load waypoints
with open(WAYPOINTS_FILE_PATH) as f:
    waypoints_list = json.load(f)
waypoints = np.array(waypoints_list)

# Initialize models
wind = Wind(config)
glider = Glider(config, waypoints, wind.get_wind)

# Simulate
dt = 0.02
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
    is_tracking_path = glider.step(dt)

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
        t_i += dt
        t.append(t_i)

# Prepare plot
fig = plt.figure(constrained_layout=True)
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
north_min, north_max = 0, config["path"]["field_size"][0]+100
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
ax_map.plot(east_pos, north_pos, color="orange")  # Plot the actual flight path
for updraft in wind.updrafts:  # Plot the updrafts
    updraft_pos = tuple(np.flip(updraft.pos))  # Note that here the x-axis shows the east coordinate
    ax_map.add_patch(plt.Circle(updraft_pos, 0.33*updraft.r, color='deepskyblue', fill=False))
    ax_map.add_patch(plt.Circle(updraft_pos, 0.66*updraft.r, color='skyblue', fill=False))
    ax_map.add_patch(plt.Circle(updraft_pos, updraft.r, color='lightskyblue', fill=False))
ax_map.legend(("Desired flight path", "Actual flight path", "Updrafts"))

# Plot the induced roll moment against the flight time
ax_induced_roll_moment.set_title("Induced Roll Moment")
ax_induced_roll_moment.set_xlabel("t [s]")
ax_induced_roll_moment.set_ylabel("induced roll moment [Nm]")  # TODO: Check if unit is correct
# ax_induced_roll_moment.yaxis.set_major_formatter(FormatStrFormatter('%5.3f'))
ax_induced_roll_moment.plot(t, induced_roll_moment, color="deepskyblue")

# Plot the vertical wind velocity against the flight time
ax_updraft_velocity.set_title("Updraft Velocity")
ax_updraft_velocity.set_xlabel("t [s]")
ax_updraft_velocity.set_ylabel("updraft velocity [m/s]")
# ax_updraft_velocity.yaxis.set_major_formatter(FormatStrFormatter('%5.0f'))
ax_updraft_velocity.plot(t, updraft_velocity, color="deepskyblue")

# Plot the altitude against the flight time
ax_altitude.set_title("Altitude")
ax_altitude.set_xlabel("t [s]")
ax_altitude.set_ylabel("altitude [m]")
ax_altitude.plot(t, altitude, color="orange")

# Show and save plot
plt.savefig("simulation_result.pdf")
plt.show()

# Print altitude at the end
print(f"Altitude at the end: {altitude[-1]:.3f} m")
