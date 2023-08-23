from utils.data import UpdraftsDataset
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# TODO: Clean up

DATA_NAMES_ORDERED = ("p_n_gl", "p_e_gl", "w_th", "L_th")

data = UpdraftsDataset("../dataset/v0/x", "../dataset/v0/y")
dataloader = DataLoader(data)

min_max = {name: None for name in DATA_NAMES_ORDERED}
is_first_iteration = True
for x, _ in tqdm(dataloader, total=int(len(dataloader))):
    x = x.numpy()
    for i, data_name in enumerate(DATA_NAMES_ORDERED):
        min = np.min(x[0, :, i])
        max = np.max(x[0, :, i])
        if is_first_iteration:
            min_max[data_name] = np.array((min, max))
        else:
            if min_max[data_name][0] > min:
                min_max[data_name][0] = min
            if min_max[data_name][1] < max:
                min_max[data_name][1] = max
    is_first_iteration = False
print(min_max)
