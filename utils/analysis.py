import numpy as np


def calc_mse_per_updraft(preds, labels, normalizer, n_updrafts_max, n_updraft_properties=4):
    mse = {i: 0 for i in range(n_updrafts_max)}
    for true, pred in zip(labels.copy(), preds.copy()):
        for i in range(n_updrafts_max):
            true_i = true[i*n_updraft_properties:(i+1)*n_updraft_properties]
            pred_i = pred[i*n_updraft_properties:(i+1)*n_updraft_properties]

            mse[i] += np.sum((true_i - pred_i)**2)/len(true_i)

    for i in mse:
        mse[i] /= len(labels)

    return tuple(mse.values())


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
