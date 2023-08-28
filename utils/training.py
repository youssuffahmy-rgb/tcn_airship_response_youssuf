import torch
import torch.nn as nn
import itertools


class ArbitraryOrderMSE(nn.Module):
    def __init__(self, n_updrafts_max, n_updraft_properties=4):
        super(ArbitraryOrderMSE, self).__init__()
        self.n_updrafts_max = n_updrafts_max
        self.n_updraft_properties = n_updraft_properties
        self.loss = nn.MSELoss()

    def forward(self, pred, true):
        if len(pred.shape) == 1:
            mini_batch_size = 1
            pred = torch.unsqueeze(pred, 0)
            true = torch.unsqueeze(true, 0)
        else:
            mini_batch_size = len(pred)

        pred = pred.double()
        true = true.double()
        loss_accumulated = torch.tensor(0, dtype=pred.dtype, device=pred.device)

        for b in range(mini_batch_size):
            updraft_properties_list = []
            arbitrary_order_mse = None
            for i in range(self.n_updrafts_max):
                updraft_properties_list.append(true[b, i*self.n_updraft_properties:(i+1)*self.n_updraft_properties])
            for permutation in itertools.permutations(updraft_properties_list):
                true_i = torch.hstack(permutation)
                mse = self.loss(pred[b], true_i)
                if arbitrary_order_mse is None:
                    arbitrary_order_mse = mse
                else:
                    arbitrary_order_mse *= mse
            loss_accumulated += arbitrary_order_mse
        return loss_accumulated/mini_batch_size
