from models.glider import Glider
from models.wind import Wind
import matplotlib.pyplot as plt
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
north_vel = []
east_vel = []
down_vel = []
t_vec = []
t = 0
while True:
    x_i = glider.step(dt)
    if x_i is None:
        break
    else:
        # Update state lists
        north_pos.append(x_i[0])
        east_pos.append(x_i[1])
        altitude.append(-x_i[2])
        north_vel.append(x_i[3])
        east_vel.append(x_i[4])
        down_vel.append(x_i[5])

        # Update time list
        t += dt
        t_vec.append(t)

# Set plot settings for plotting the waypoints and the simulated trajectory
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
plt.plot(waypoints[:, 1], waypoints[:, 0], "--")

# Plot simulated trajectory
# TODO: Plot in 3D and show updrafts
plt.plot(east_pos, north_pos)

# Plot updrafts
for updraft in wind.updrafts:
    ax.add_patch(plt.Circle(updraft.pos, 0.33*updraft.r, color='gray', fill=False))
    ax.add_patch(plt.Circle(updraft.pos, 0.66*updraft.r, color='darkgray', fill=False))
    ax.add_patch(plt.Circle(updraft.pos, updraft.r, color='lightgray', fill=False))

plt.legend(("Desired flight path", "Actual flight path", "Updrafts"))
plt.show()


# Plot altitude against time
plt.plot(t_vec, altitude)
plt.xlabel("t [s]")
plt.ylabel("Altitude [m]")
plt.show()

# Print altitude at the end
print(f"Altitude at the end: {altitude[-1]:.3f} m")
