from particle_filter.particle_filter import ParticleFilter
from utils.data import UpdraftsDataset
from torch.utils.data import DataLoader
import numpy as np
from scipy.spatial import distance
import tqdm
import os

UPDRAFT_PROPERTIES = ("p_n", "p_e", "w", "r")

def calc_mae_pf(estimate, true, n_updrafts_max=3, n_updraft_properties=4):
    # Transform data to desired shape
    true = true.reshape((n_updrafts_max, n_updraft_properties))
    estimate = estimate.T

    # Determine number of updrafts
    n_updrafts_true = np.count_nonzero(true[:, 0] != -1)
    n_updrafts_estimate = np.count_nonzero(estimate[:, 0] != 0)
    n_matches = min(n_updrafts_true, n_updrafts_estimate)
    if n_matches == 0:
        return None

    # Match estimated updrafts to the closest true updraft
    true = true[~np.all(true == -1, axis=1)]  # Remove rows of ones
    estimate = estimate[~np.all(estimate == 0, axis=1)]  # Remove rows of zeros
    matches = {}
    distances = distance.cdist(true[:, 0:2], estimate[:, 0:2])
    indices_true = list(range(n_updrafts_true))
    indices_estimate = list(range(n_updrafts_estimate))
    for _ in range(n_matches):
        i_true, i_estimate = np.unravel_index(np.argmin(distances), distances.shape)
        matches[indices_true[i_true]] = indices_estimate[i_estimate]
        indices_true.remove(indices_true[i_true])
        indices_estimate.remove(indices_estimate[i_estimate])
        distances = np.delete(distances, i_true, 0)
        distances = np.delete(distances, i_estimate, 1)

    # Calc mean average error
    mae = {p: 0 for p in UPDRAFT_PROPERTIES}
    for i_true, i_estimate in matches.items():
        for i_p, p in enumerate(UPDRAFT_PROPERTIES):
            mae[p] += np.abs(estimate[i_estimate, i_p] - true[i_true, i_p])

    return {p: mae[p]/n_matches for p in mae}


# Settings:
DATASET_DIR = "dataset/v0"
DATASET_SUB_FOLDER = "test_pf"
X_FOLDER = "x"
Y_FOLDER = "y"

# Configure particle filter
particle_filter = ParticleFilter()

# Configure dataset
data = UpdraftsDataset(os.path.join(DATASET_DIR, DATASET_SUB_FOLDER, X_FOLDER),
                       os.path.join(DATASET_DIR, DATASET_SUB_FOLDER, Y_FOLDER))
dataloader = DataLoader(data, shuffle=True)

# Test
print(len(dataloader))
mae_total = {p: 0 for p in UPDRAFT_PROPERTIES}
debug_i = 0
for x, y in tqdm.tqdm(dataloader):
    x = np.squeeze(x.numpy())
    y = np.squeeze(y.numpy())
    for x_i in x:
        pos = x_i[0:2]
        w = x_i[2]

        estimate, updraft_detected = particle_filter.run_filter_step(pos, w)

    mae = calc_mae_pf(estimate, y)
    if mae is not None:
        for p in mae_total:
            mae_total[p] += mae[p]

    if debug_i == 3:
        break
    debug_i += 1

for p in mae_total:
    mae_total[p] /= len(dataloader)
print(mae_total)

# y = (0,1,2342,534534,0,5,325424,234234,0,10,24524,23525)
# estimate = ((10,10,234525,235252),(3,4.5,3424,2342), (3,5.6,2342,23423),(0.1,5,44234,23424))
# y = np.array(y)
# estimate = np.array(estimate).T
# calc_mse_pf(estimate, y)

