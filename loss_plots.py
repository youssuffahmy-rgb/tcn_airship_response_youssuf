import matplotlib.pyplot as plt
import json
import numpy as np

DARK_BLUE = "#00519E"
LIGHT_BLUE = "#00BEFF"
ORANGE = "#FFC000"
GREEN = "#009051"
DATASET = "val"

with open("loss_data/loss_v17.json") as f:
    loss = json.load(f)
with open("loss_data/loss_v18.json") as f:
    loss_r = json.load(f)

n_epochs = len(loss[DATASET])
fig, ax = plt.subplots(figsize=(4, 0.666*4))
ax.plot(np.arange(n_epochs), loss[DATASET], color=DARK_BLUE)
ax.plot(np.arange(n_epochs), loss_r[DATASET], color=LIGHT_BLUE)
ax.set_xlim((0, n_epochs))
ax.set_ylim((1E-3, 1E-1))
ax.set_xlabel("epochs")
ax.set_ylabel("MSE")
ax.set_yscale('log')
ax.legend(("w/o roll moment data", "w/ roll moment data"))

plt.tight_layout()
plt.show()

print("Done.")