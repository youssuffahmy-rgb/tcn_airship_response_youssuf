from utils.data import UpdraftsDataset, Normalizer, remove_roll_moment
from utils.data import UpdraftsDataset
from networks.tcn import TCN
from torch.utils.data import DataLoader
import numpy as np
from scipy.spatial import distance
import tqdm
import os
import json
import yaml
import torch
import time

# Settings:
UPDRAFT_PROPERTIES = ("p_n", "p_e", "w", "r")
OUTPUT_PATH = "mae_tests/test_3updrafts_all_v17.json"
CONFIG_PATH = "config/config_v17.yaml"
MODEL_PATH = "models/model_v17.pth"
DATASET_DIR = "dataset/v3"
DATASET_SUB_FOLDER = "test"
ESTIMATES_PF_DIR = "pf_estimates"
X_FOLDER = "x"
Y_FOLDER = "y"
IGNORE_ROLL_MOMENT = True
N_DECIMALS = 3
TEST_TCN = True
TEST_PF = False
# Only test cases with specific number of updrafts and examine a specific updraft number
N_UPDRAFTS = 3
UPDRAFT_NO = None  # 0, 1, or 2

# Set device for PyTorch
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available
# device = torch.device("cpu")

def calc_mae_pf(estimate, true, n_updrafts_max=3, n_updraft_properties=4):
    # Transform data to desired shape
    true = true.reshape((n_updrafts_max, n_updraft_properties))
    estimate = estimate.T

    # Determine number of updrafts
    wrong_number = False
    n_updrafts_true = np.count_nonzero(true[:, 0] != -1)
    n_updrafts_estimate = np.count_nonzero(estimate[:, 0] != 0)
    if n_updrafts_estimate != n_updrafts_true:
        wrong_number = True
    n_matches = min(n_updrafts_true, n_updrafts_estimate)
    if n_matches == 0:
        return None, wrong_number

    # Match estimated updrafts to the closest true updraft
    true = true[~np.all(true == -1, axis=1)]  # Remove rows of minus ones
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

    return {p: mae[p]/n_matches for p in mae}, wrong_number


def calc_mae_tcn(estimate, true, n_updrafts_max=3, n_updraft_properties=4):
    # Check if only a specific updraft shall be examined
    wrong_number = False
    if len(true) > 4:
        # Transform data to desired shape
        true = true.reshape((n_updrafts_max, n_updraft_properties))
        estimate = estimate.reshape((n_updrafts_max, n_updraft_properties))

        # Determine number of updrafts
        n_updrafts_true = np.count_nonzero(true[:, 0] != -1)
        n_updrafts_estimate = np.count_nonzero(np.any(estimate > -0.33, axis=1))
        if n_updrafts_estimate != n_updrafts_true:
            wrong_number = True
        n_matches = min(n_updrafts_true, n_updrafts_estimate)
        if n_matches == 0:
            return None, wrong_number

        # Match estimated updrafts to the closest true updraft
        true = true[~np.all(true == -1, axis=1)]  # Remove rows of minus ones
        estimate = estimate[~np.all(estimate <= -0.33, axis=1)]  # Remove rows of minus ones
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
        result = {p: mae[p]/n_matches for p in mae}
    else:
        # Calc mean average error
        mae = {p: 0 for p in UPDRAFT_PROPERTIES}
        for i_p, p in enumerate(UPDRAFT_PROPERTIES):
            mae[p] += np.abs(estimate[i_p] - true[i_p])
        result = mae

    return result, wrong_number


def main():
    # Load config
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    # Configure dataset
    normalizer = Normalizer(config)
    if IGNORE_ROLL_MOMENT:
        x_transforms = (normalizer.normalize_x, remove_roll_moment, np.transpose)
    else:
        x_transforms = (normalizer.normalize_x, np.transpose)
    data = UpdraftsDataset(os.path.join(DATASET_DIR, DATASET_SUB_FOLDER, X_FOLDER),
                                os.path.join(DATASET_DIR, DATASET_SUB_FOLDER, Y_FOLDER),
                                x_transforms, normalizer.normalize_y)

    # Configure dataloader
    dataloader = DataLoader(data, batch_size=1)

    # Prepare particle fiter test
    if TEST_PF:
        # Get filenames of particle filter estimates
        filenames = [filename.split(".")[0] for filename in
                     sorted(os.listdir(ESTIMATES_PF_DIR), key=lambda filename: int(filename.split(".")[0]))]

        # Set variables to store particle filter results
        mae_pf_total = {p: 0 for p in UPDRAFT_PROPERTIES}
        wrong_n_pf_total = 0
        n_pf_total = 0
    else:
        filenames = len(dataloader) * [None]

    # Prepare TCN test
    if TEST_TCN:
        # Configure network
        model = TCN(config).to(device)
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()

        # Set variables to store TCN results
        mae_tcn_total = {p: 0 for p in UPDRAFT_PROPERTIES}
        wrong_n_tcn_total = 0
        n_tcn_total = 0


    # Test
    n_examined = 0
    for filename, data in tqdm.tqdm(zip(filenames, dataloader), total=len(dataloader)):
        # Prepare data
        x, y = data[0], data[1].numpy()
        y = normalizer.unnormalize_y(y)
        n_updrafts_true = np.count_nonzero(y != -1)/4
        if N_UPDRAFTS is not None and n_updrafts_true != N_UPDRAFTS:
            continue
        n_examined += 1
        if UPDRAFT_NO is not None:
            y = y[UPDRAFT_NO*len(UPDRAFT_PROPERTIES):(UPDRAFT_NO+1)*len(UPDRAFT_PROPERTIES):]

        # Test particle filter
        if TEST_PF:
            # Get particle filter estimate
            with open(os.path.join(ESTIMATES_PF_DIR, f"{filename}.json")) as f:
                estimate = json.load(f)
            estimate = np.array(estimate)

            # Calc MAEs
            mae_pf, wrong_n_pf = calc_mae_pf(estimate, y)

            # Store MAEs
            if mae_pf is not None:
                for p in UPDRAFT_PROPERTIES:
                    mae_pf_total[p] += mae_pf[p]
                n_pf_total += 1
            wrong_n_pf_total += wrong_n_pf

        # Test TCN
        if TEST_TCN:
            # Get TCN prediction
            with torch.no_grad():
                # Compute prediction
                start_time = time.perf_counter()
                pred = model(x.float().to(device))
                end_time = time.perf_counter()
            pred = pred.cpu().numpy()
            pred = normalizer.unnormalize_y(pred)
            print(end_time - start_time)

            # Calc MAEs
            if UPDRAFT_NO is not None:
                pred = pred[UPDRAFT_NO * len(UPDRAFT_PROPERTIES):(UPDRAFT_NO + 1) * len(UPDRAFT_PROPERTIES):]
            mae_tcn, wrong_n_tcn = calc_mae_tcn(pred, y)

            # Store MAEs
            if mae_tcn is not None:
                for p in UPDRAFT_PROPERTIES:
                    mae_tcn_total[p] += mae_tcn[p]
                n_tcn_total += 1
            wrong_n_tcn_total += wrong_n_tcn

    # Calc results
    result = {"n_total": len(filenames), "n_examined": n_examined}
    if TEST_PF:
        for p in UPDRAFT_PROPERTIES:
            mae_pf_total[p] = np.round(mae_pf_total[p]/n_pf_total, N_DECIMALS)
        result["pf"] = {"mae": mae_pf_total, "wrong_n": wrong_n_pf_total, "n_total": n_pf_total},
    if TEST_TCN:
        for p in UPDRAFT_PROPERTIES:
            mae_tcn_total[p] = np.round(mae_tcn_total[p]/n_tcn_total, N_DECIMALS)
        result["tcn"] = {"mae": mae_tcn_total, "wrong_n": wrong_n_tcn_total, "n_total": n_tcn_total},

    with open(OUTPUT_PATH, "w") as f:
        json.dump(result, f)


if __name__ == '__main__':
    main()
