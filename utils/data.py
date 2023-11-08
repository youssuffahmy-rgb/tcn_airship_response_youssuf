import numpy as np
import pandas as pd
import os
from torch.utils.data import Dataset
from utils.code_snippets import extract_keys,has_key

class Normalizer:
    def __init__(self, config):
        self.config = config
        config_norm = config["normalization"]

        self.l = config_norm["output_range"][0]
        self.u = config_norm["output_range"][1]

        # Set min and max arrays for x
        self.min_x = np.array([minimum for minimum, maximum in config_norm["training_data_range"].values()])
        self.max_x = np.array([maximum for maximum, maximum in config_norm["training_data_range"].values()])

        # Set min and max arrays for y
        self.min_y = np.array([minimum for minimum, maximum in config_norm["labels_and_predictions_range"].values()])
        self.max_y = np.array([maximum for maximum, maximum in config_norm["labels_and_predictions_range"].values()])



    def normalize_x(self, x):
        return (x - self.min_x) / (self.max_x - self.min_x) * (self.u - self.l) + self.l

    def unnormalize_x(self, x):
        includes_roll_moment = False if x.shape[1] == 3 else True
        
    # # if includes_roll_moment:
    #     c = []
    #     feature_idx = 0
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_vx"): 
    #         c += [feature_idx]
    #         feature_idx += 1
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_ax"):
    #         c += [feature_idx]
    #         feature_idx += 1
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_ang_vx"): 
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_pitch"):  
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_vy"): 
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_ay"): 
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_ang_vy"): 
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_roll"):   
    #         c += [feature_idx]
    #         feature_idx += 1
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_vz"): 
    #         c += [feature_idx]
    #         feature_idx += 1
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_lin_az"): 
    #         c += [feature_idx]
    #         feature_idx += 1
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_ang_vz"): 
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     if has_key(self.config["normalization"]["training_data_range"],"blimp_yaw"):    
    #         c += [feature_idx]
    #         feature_idx += 1        
    #     columns_to_unnorm = np.array(c)
    #     print("|||||||||||||||||||feature_idx",c)
    # # else:
    #     # columns_to_unnorm = np.array((0,1,2,3,4,5,6,7,8,9,10,11))

        x =  (x - self.l) / (self.u - self.l) * (self.max_x - self.min_x) + self.min_x
        return 

    def normalize_y(self, y):
        # y = y[0]
        # indicies_to_norm = (y != -1).nonzero()  # Do not scale minus ones that mark that there are no more updrafts
        # y[indicies_to_norm] = ((y[indicies_to_norm] - self.min_y[indicies_to_norm]) /
        #                        (self.max_y[indicies_to_norm] - self.min_y[indicies_to_norm]) *
        #                        (self.u - self.l) + self.l)
        # print("shape y",np.shape(y))
        # print("shape min_y",np.shape(self.min_y))
        # print("shape max_y",np.shape(self.max_y))
        # print("shape u",np.shape(self.u))
        # print("shape l",np.shape(self.l))
        # print("---")
        # print(y)



        #TODO implement here the normalization columns things


        y_return = (y - self.min_y) / (self.max_y - self.min_y) * (self.u - self.l) + self.l
        # print(y_return)
        return y_return


    def unnormalize_y(self, y):
        # y = y[0]
        # idx = []
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_x"): idx += [0]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_x"): idx += [1]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_x"): idx += [2]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_x"): idx += [3]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_y"): idx += [4]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_y"): idx += [5]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_y"): idx += [6]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_y"): idx += [7]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_z"): idx += [8]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_z"): idx += [9]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_z"): idx += [10]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_z"): idx += [11]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_roll"): idx += [12]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_roll"): idx += [13]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_roll"): idx += [14]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_roll"): idx += [15]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_pitch"): idx += [16]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_pitch"): idx += [17]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_pitch"): idx += [18]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_pitch"): idx += [19]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_yaw"): idx += [20]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_yaw"): idx += [21]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_yaw"): idx += [22]
        # if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_yaw"): idx += [23]

        # indicies_to_unnorm = np.array(idx)
        # # indicies_to_unnorm = np.array((0,1,2,3,4,5,6,7,8,9,10,11))  # Do not scale minus ones that mark that there are no more updrafts
        # y[indicies_to_unnorm] = (y[indicies_to_unnorm] - self.l) / (self.u - self.l) * (self.max_y[indicies_to_unnorm] - self.min_y[indicies_to_unnorm]) + self.min_y[indicies_to_unnorm]
        y = (y - self.l) / (self.u - self.l) * (self.max_y - self.min_y) + self.min_y

        return y


class BlimpResponseDataset(Dataset):
    def __init__(self, x_dir, y_dir,config , x_transform=None, y_transform=None):
        self.x_dir = x_dir
        self.y_dir = y_dir
        self.x_transform = x_transform
        self.y_transform = y_transform
        self.config = config

    def __len__(self):
        return len([f for f in os.listdir(self.y_dir) if os.path.isfile(os.path.join(self.y_dir, f))])

    def __getitem__(self, idx):
        # Load and process feature (x)
        x_path = os.path.join(self.x_dir, f"{idx}.csv")
        x = pd.read_csv(x_path)
        x = x.drop(columns=["t"])
        observations = list(extract_keys(self.config["normalization"]["training_data_range"]))
        # print("observation:",observations)
        x = x[observations].to_numpy()
        # print("np.shape(x)",np.shape(x))
        if not len(x) == 98:
            print(f"{idx}.csv",len(x))
        if self.x_transform:
            try:
                for t in self.x_transform:  # Multiple transform functions
                    x = t(x)
            except TypeError:  # Only one transform function
                x = self.x_transform(x)

        # Load and process label (y)
        y_path = os.path.join(self.y_dir, f"{idx}.csv")
        y = pd.read_csv(y_path)
        y_list = []
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_x"): y_list += [y["a_x"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_x"): y_list += [y["b_x"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_x"): y_list += [y["c_x"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_x"): y_list += [y["d_x"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_y"): y_list += [y["a_y"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_y"): y_list += [y["b_y"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_y"): y_list += [y["c_y"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_y"): y_list += [y["d_y"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_z"): y_list += [y["a_z"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_z"): y_list += [y["b_z"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_z"): y_list += [y["c_z"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_z"): y_list += [y["d_z"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_roll"): y_list += [y["a_roll"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_roll"): y_list += [y["b_roll"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_roll"): y_list += [y["c_roll"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_roll"): y_list += [y["d_roll"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_pitch"): y_list += [y["a_pitch"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_pitch"): y_list += [y["b_pitch"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_pitch"): y_list += [y["c_pitch"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_pitch"): y_list += [y["d_pitch"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"a_yaw"): y_list += [y["a_yaw"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"b_yaw"): y_list += [y["b_yaw"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"c_yaw"): y_list += [y["c_yaw"].to_numpy()[0]]
        if has_key(self.config["normalization"]["labels_and_predictions_range"],"d_yaw"): y_list += [y["d_yaw"].to_numpy()[0]]
        # print(y_list)
        y = np.array(y_list)

        # y = np.array([y["a_x"].to_numpy()[0],y["b_x"].to_numpy()[0],y["c_x"].to_numpy()[0],y["d_x"].to_numpy()[0],y["a_y"].to_numpy()[0],y["b_y"].to_numpy()[0],y["c_y"].to_numpy()[0],y["d_y"].to_numpy()[0],y["a_z"].to_numpy()[0],y["b_z"].to_numpy()[0],y["c_z"].to_numpy()[0],y["d_z"].to_numpy()[0]])
        # print("||| shape: ",np.shape(y))
        # y = y.to_numpy()
        if self.y_transform:
            try:
                for t in self.y_transform:  # Multiple transform functions
                    y = t(y)
            except TypeError:  # Only one transform function
                y = self.y_transform(y)
        return x, y


def remove_roll_moment(x):
    return x[:, :-1]
