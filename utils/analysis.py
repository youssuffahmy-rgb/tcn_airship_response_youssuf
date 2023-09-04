import numpy as np


def calc_mse_per_updraft(preds, labels, normalizer, n_updrafts_max, n_updraft_properties=4):
    mse = {i: {k: 0 for k in range(1, n_updrafts_max+1, 1)} for i in range(1, n_updrafts_max+1, 1)}
    labels_per_n_updraft = {i: 0 for i in range(1, n_updrafts_max+1, 1)}
    for true, pred in zip(labels.copy(), preds.copy()):
        for i in range(n_updrafts_max, 0, -1):
            if true[(i-1)*n_updraft_properties] != -1:
                n_updrafts = i
                labels_per_n_updraft[i] += 1
                break
        for i in range(n_updrafts):
            true_i = true[i*n_updraft_properties:(i+1)*n_updraft_properties]
            pred_i = pred[i*n_updraft_properties:(i+1)*n_updraft_properties]

            mse[i+1][n_updrafts] += np.sum((true_i - pred_i)**2)/n_updraft_properties

    for i in range(1, n_updrafts_max+1, 1):
        for k in range(1, n_updrafts_max+1, 1):
            mse[i][k] /= labels_per_n_updraft[k]

    return mse


def calc_rmse_per_property(preds, labels, normalizer, updraft_no=0, n_updraft_properties=4):
    mse = {i: 0 for i in range(n_updraft_properties)}
    for true, pred in zip(labels.copy(), preds.copy()):
        true = normalizer.unnormalize_y(true[None, ])
        pred = normalizer.unnormalize_y(pred[None, ])

        for i in range(n_updraft_properties):
            true_i = true[updraft_no * n_updraft_properties + i]
            pred_i = pred[updraft_no * n_updraft_properties + i]

            mse[i] += (true_i - pred_i)**2

    for i in mse:
        mse[i] /= len(labels)

    rmse = {i: np.sqrt(mse[i]) for i in mse}

    return tuple(rmse.values())


def calc_mae_per_property(preds, labels, normalizer, updraft_no=0, n_updraft_properties=4):
    mae = {i: 0 for i in range(n_updraft_properties)}
    for true, pred in zip(labels.copy(), preds.copy()):
        true = normalizer.unnormalize_y(true[None, ])
        pred = normalizer.unnormalize_y(pred[None, ])

        for i in range(n_updraft_properties):
            true_i = true[updraft_no * n_updraft_properties + i]
            pred_i = pred[updraft_no * n_updraft_properties + i]

            mae[i] += np.abs(true_i - pred_i)

    for i in mae:
        mae[i] /= len(labels)

    return tuple(mae.values())
