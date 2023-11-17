from utils.time_series_data import Normalizer
from networks.residual_block_tcn import CausalTCN
import torch
import yaml
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import tf2_geometry_msgs
from tf.transformations import euler_from_quaternion,quaternion_from_euler
from geometry_msgs.msg import TransformStamped, Vector3Stamped, PoseStamped
import os
import argparse
from utils.code_snippets import extract_keys,get_feature_idx
from copy import deepcopy
from scipy import signal
from scipy.interpolate import BPoly


parser = argparse.ArgumentParser(description="Script for plotting data")
parser.add_argument("-p","--save_path", help="Path to the save directory",default=None)
parser.add_argument("-t","--time", help="Observation start time for plotting",default=None)


args = parser.parse_args()



CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v0.28.yaml"
MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/models/model_v0.28.pth"

CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v0.30.yaml"
MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/checkpoints/latest_checkpoint_v0.30.pth"

# MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/checkpoints/latest_checkpoint_v0.13.pth"
# MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/models/model_v2.13.pth"
# CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/config/config_v2.13.yaml"
# CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_4/tcn/config/config_v4.13.yaml"
# MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_4/tcn/checkpoints/latest_checkpoint_v4.13.pth"
LOAD_CHECKPOINT = True
IGNORE_ROLL_MOMENT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_450.csv"
PLOT_REQUEST = ["lat","long","vert"]
LOAD_MODE = "RUN" #"RUN" - load temporal sequence from specified run; "DATASET" - load temporal sequence from dataset
# LOAD_FEATURE_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/extracted_dataset_v4_latlon/train/x/10.csv"
# LOAD_LABEL_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/extracted_dataset_v4_latlon/train/y/10.csv"
LOAD_FEATURE_PATH = "test"
LOAD_LABEL_PATH = "test"
# FEATURES_LIST = ["blimp_lin_vx","blimp_lin_ax","blimp_ang_vx","blimp_pitch","blimp_lin_vy","blimp_lin_ay","blimp_ang_vy","blimp_roll","blimp_lin_vz","blimp_lin_az","blimp_ang_vz","blimp_yaw"]
# FEATURES_LIST = ["blimp_lin_vx","blimp_pitch"]
T_0 = 2
T_MPC = 3
DEG = 3
DT = 0.1 #s
CUT_OFF_FREQ = 0.3 #hz

MULTI_T_MPC = 3*T_MPC #s
MULTI_DT = T_MPC #s



TARGET = "docking_port"
CORRECT_OFFSET = True


if args.time is not None:
    T_0 = float(args.time)
    save_fig_path = args.save_path
    print("T_O =",T_0)
    print("save_fig_path =",save_fig_path)
if args.save_path is not None:
    plt.rcParams["figure.figsize"] = (20, 11)


class PlotData():
    def __init__(self,CONFIG_PATH,RUN_PATH,PLOT_REQUEST,T_0,T_MPC,DEG,DT,CUT_OFF_FREQ,LOAD_MODE,LOAD_FEATURE_PATH,LOAD_LABEL_PATH,LOAD_CHECKPOINT,MODEL_PATH,IGNORE_ROLL_MOMENT,TARGET,CORRECT_OFFSET,MULTI_T_MPC,MULTI_DT):
        
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f)
        #Store values in class
        self.t_0 = T_0
        self.t_mpc = T_MPC
        self.multi_t_mpc = MULTI_T_MPC
        self.deg = DEG
        self.dt = DT
        self.multi_dt = MULTI_DT
        self.cut_off_freq = CUT_OFF_FREQ
        self.plot_request = PLOT_REQUEST
        self.run_path = RUN_PATH
        self.load_mode = LOAD_MODE
        self.load_feature_path = LOAD_FEATURE_PATH
        self.load_label_path = LOAD_LABEL_PATH
        self.target = TARGET
        self.correct_offset = CORRECT_OFFSET
        self.motion_dir = self.get_motion_direction()
        if self.motion_dir == "x": self.angle_name = "pitch"
        elif self.motion_dir == "y": self.angle_name = "roll"
        elif self.motion_dir == "z": self.angle_name = "yaw"
        elif self.motion_dir == "xy": self.angle_name = ["pitch","roll"]
        
        print("Detected direction of motion:",self.motion_dir)
        #Import required data data
        self.data = pd.read_csv(RUN_PATH)

        if self.target == "docking_port":
            self.data["blimp_lin_vx"],self.data["blimp_lin_vy"],self.data["blimp_lin_vz"] = zip(*self.data.apply(lambda row : self.transform_vel(row),axis=1))
            
            self.data["dp_qx"],self.data["dp_qy"], self.data["dp_qz"], self.data["dp_qw"],self.data["dp_roll"],self.data["dp_pitch"], self.data["dp_yaw"] = zip(*self.data.apply(lambda row : self.transform_orientation(row),axis=1))
            

            # self.data["dp_roll"] = self.data["dp_roll"].apply(lambda x:self.remap_angle_range(x,-np.pi,np.pi,0,2*np.pi))
            # self.data["dp_yaw"] = self.data["dp_yaw"].apply(lambda x:self.remap_angle_range(x,-np.pi,np.pi,0,2*np.pi))
            
            self.data["blimp_px"] = self.data["dp_px"]
            self.data["blimp_py"] = self.data["dp_py"]
            self.data["blimp_pz"] = self.data["dp_pz"]

            self.data["blimp_qx"] = self.data["dp_qx"]
            self.data["blimp_qy"] = self.data["dp_qy"]
            self.data["blimp_qz"] = self.data["dp_qz"]
            self.data["blimp_qw"] = self.data["dp_qw"]

            
            self.data["blimp_roll"] = self.data["dp_roll"]
            self.data["blimp_pitch"] = self.data["dp_pitch"]
            self.data["blimp_yaw"] = self.data["dp_yaw"]

        #Cleaning data
        self.data["time"] = self.data["time"]-self.data["time"][0]
        self.data["blimp_lin_vx"] = self.data["blimp_lin_vx"]-self.data["blimp_lin_vx"][0]
        self.data["blimp_px"] = self.data["blimp_px"]-self.data["blimp_px"][0]
        self.data["blimp_py"] = self.data["blimp_py"]-self.data["blimp_py"][0]
        self.data["blimp_pz"] = self.data["blimp_pz"]-self.data["blimp_pz"][0]

        #Run functions to generate derivatives
        self.data["blimp_lin_ax"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vx"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_lin_ay"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vy"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_lin_az"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vz"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vx"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_roll"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vy"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_pitch"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vz"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_yaw"].to_numpy(),0,self.cut_off_freq)
        self.x_raw,_ = self.extract_features()
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,IGNORE_ROLL_MOMENT,False,self.x_raw,LOAD_CHECKPOINT)
        return
    
    def get_motion_direction(self):
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        combined = '\t'.join(features_list)
        motion_dir = ""

        if "x" in combined:
            motion_dir += "x"
        if "y" in combined:
            motion_dir += "y"
    
        return motion_dir
    def remap_angle_range(self,angle,old_lower_angle,old_upper_angle,new_lower_angle,new_upper_angle):
        m = (new_upper_angle-new_lower_angle) / (old_upper_angle-old_lower_angle)
        new_angle = m * (angle - old_lower_angle) + new_lower_angle
        return new_angle
        
    
    def transform_vel(self,row):
        v = Vector3Stamped()
        v.vector.x = row["dp_lin_vx"]
        v.vector.y = row["dp_lin_vy"]
        v.vector.z = row["dp_lin_vz"]

        t = TransformStamped()
        t.transform.translation.x = row["dp_transform_px"]
        t.transform.translation.y = row["dp_transform_py"]
        t.transform.translation.z = row["dp_transform_pz"]

        t.transform.rotation.x = row["dp_transform_qx"]
        t.transform.rotation.y = row["dp_transform_qy"]
        t.transform.rotation.z = row["dp_transform_qz"]
        t.transform.rotation.w = row["dp_transform_qw"]
        
        vt = tf2_geometry_msgs.do_transform_vector3(v, t)
        return vt.vector.x ,vt.vector.y, vt.vector.z

    def transform_orientation(self,row):
        p = PoseStamped()
        p.pose.position.x = row["dp_px"]
        p.pose.position.y = row["dp_py"]
        p.pose.position.z = row["dp_pz"]
        p.pose.orientation.x = row["dp_qx"]
        p.pose.orientation.y = row["dp_qy"]
        p.pose.orientation.z = row["dp_qz"]
        p.pose.orientation.w = row["dp_qw"]


        t = TransformStamped()
        t.transform.translation.x = row["dp_transform_px"]
        t.transform.translation.y = row["dp_transform_py"]
        t.transform.translation.z = row["dp_transform_pz"]

        t.transform.rotation.x = row["dp_transform_qx"]
        t.transform.rotation.y = row["dp_transform_qy"]
        t.transform.rotation.z = row["dp_transform_qz"]
        t.transform.rotation.w = row["dp_transform_qw"]

        pt = tf2_geometry_msgs.do_transform_pose(p,t)
        qt = [pt.pose.orientation.x,pt.pose.orientation.y,pt.pose.orientation.z,pt.pose.orientation.w]
        roll_t,pitch_t,yaw_t = euler_from_quaternion(qt)
        return pt.pose.orientation.x,pt.pose.orientation.y,pt.pose.orientation.z,pt.pose.orientation.w,roll_t,pitch_t,yaw_t


    # def diff_smoothing(self,x_h,x,x_dot0,cut_off_freq):
    #     cut_off_ang_freq = 2*np.pi * cut_off_freq
    #     x_dot_filtered = np.zeros(np.size(x))
    #     x_dot_filtered[0] = x_dot0
    #     for i in range(1,len(x)):
    #         dt_sample = x_h[i]-x_h[i-1]
    #         x_dot_filtered[i] = np.exp(-cut_off_ang_freq*dt_sample)*x_dot_filtered[i-1] + (1 - np.exp(-cut_off_ang_freq*dt_sample)) * (x[i] - x[i-1]) / dt_sample
    #     return x_dot_filtered

    def calc_diff(self,x_h,x):
        x_dot = np.zeros(np.size(x))
        x_filtered = np.zeros(np.size(x))
        h = np.mean(np.diff(x_h))
        for i in range(2,len(x)-2,1):
            x_dot[i] = (-x[i+2] + 8*x[i+1] - 8*x[i-1] + x[i-2]) / (12*h)
        return x_dot

    def diff_smoothing(self,x_h,x,x_dot0,cut_off_freq):
        '''
        padding in the beginning and end of x will be done with 0s.
        Error is of 4th order
        '''
        x_dot = self.calc_diff(x_h,x)
        # x_dot_filtered = butter_lowpass_filter(x_dot, cut_off_freq, fs, order=1)
        x_dot_filtered = signal.savgol_filter(x_dot, window_length=11, polyorder=3, mode="nearest")
        return x_dot_filtered

    def extract_features(self,return_pd = False):
        if self.load_mode == "RUN":
            t = self.data["time"].to_numpy()
            idx_t0 = np.argmax(t>=self.t_0)
            data_clipped = self.data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
            features_list = extract_keys(self.config["normalization"]["training_data_range"])
            print("detected features for forming the observation:")
            print(features_list)
            if return_pd:
                x = data_clipped
            else:
                x = data_clipped[features_list].to_numpy()
        elif self.load_mode == "DATASET":
            x = pd.read_csv(self.load_feature_path).drop("t",axis = 1).to_numpy()
        return x,data_clipped["time"].to_numpy()
    
    def get_features(self,feature_data,t0,tend):
        t = feature_data["time"].to_numpy()
        idx_t0 = np.argmax(t>=t0)
        idx_tend = np.argmax(t>=tend)
        feature_data_clipped = feature_data.iloc[t0,tend]
        return feature_data_clipped
    
    def extract_true_blimp_response(self):
        t = self.data["time"].to_numpy()
        idx_t0 = np.argmax(t>=self.t_0)+self.config["dataset_info"]["sequence_length"]
        idx_t_end = int(self.t_mpc*(1/self.dt))
        data_clipped = self.data.iloc[idx_t0:idx_t_end]
        t = data_clipped["time"]
        px = data_clipped["blimp_px"]
        vx = data_clipped["blimp_vx"]
        py = data_clipped["blimp_py"]
        vy = data_clipped["blimp_vy"]
        pz = data_clipped["blimp_pz"]
        vz = data_clipped["blimp_vz"]
        return t,px,vx,py,vy,pz,vz
    
    def extract_polyfit_blimp_response(self):
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        print("Velocity polyfit calculated with",features_list[0])
        print("Angular polyfit calculated with",features_list[-1])
        c_v,tv,v = self.calc_poly_fit(self.data["time"].to_numpy(),self.data[features_list[0]].to_numpy(),self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt,self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt+self.t_mpc,self.deg)
        c_ang,tang,ang = self.calc_poly_fit(self.data["time"].to_numpy(),self.data[features_list[-1]].to_numpy(),self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt,self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt+self.t_mpc,self.deg)
        return tv,v,ang,c_v,c_ang
    
    def integrate_b_over_a(self,dt,a,b,b0):
        b_int = np.zeros(np.shape(a))
        b_int[0] = b0
        for i in range(1,len(b)):
            b_int[i] = self.one_step_first_order_euler(dt,b[i-1],b_int[i-1])
        return b_int
    
    def one_step_first_order_euler(self,h,y_dot,y0):
        return  h*y_dot + y0
    

    def calculate_smoothed_prediction(self,v,ang):
        smoothed_v_nn =  signal.savgol_filter(v, window_length=11, polyorder=3, mode="nearest")
        smoothed_ang_nn =  signal.savgol_filter(ang, window_length=11, polyorder=3, mode="nearest")
        return smoothed_v_nn,smoothed_ang_nn
    
    def calculate_corrected_prediction(self,v,ang,motion_key = None, pd_features = None):
        if motion_key == "x": ang_name = "pitch"
        if motion_key == "y": ang_name = "roll"
        if pd_features is None:
            x,t_features = self.extract_features(return_pd=True)
        else:
            x = pd_features
            t_features = x["time"].to_numpy()
        t = np.arange(len(v))*self.config["dataset_info"]["dt"]
        v_dot_features = self.diff_smoothing(t_features,x["blimp_lin_v"+motion_key].to_numpy(),0,self.cut_off_freq)
        ang_dot_features = self.diff_smoothing(t_features,x["blimp_"+ang_name].to_numpy(),0,self.cut_off_freq)
        v_dot =  self.diff_smoothing(t,v,0,self.cut_off_freq)
        ang_dot =  self.diff_smoothing(t,ang,0,self.cut_off_freq)
        #Fit a polyomial of degree 3 in such a way that it bridges 
        #the gap from end of observations until somewhere in the predictions.
        #The first order derivative is used to obtain kink-free connection points.
        #Define number of fade in time spets
        n_k_fade_in = 15
        t_fade_in = np.arange(n_k_fade_in)*self.config["dataset_info"]["dt"]

        t0 = 0
        t1 = t_fade_in[-1]
        v0 = x["blimp_lin_v"+motion_key].to_numpy()[-1]
        ang0 = x["blimp_"+ang_name].to_numpy()[-1]
        vdot0 = v_dot_features[-1]
        angdot0 = ang_dot_features[-1]
        v1 = v[n_k_fade_in]
        ang1 = ang[n_k_fade_in]
        vdot1 = v_dot[n_k_fade_in]
        angdot1 = ang_dot[n_k_fade_in]
       # print("------------------")
       # print("t0 =",t0)
       # print("t1 =",t1)
       # print("v0 =",v0)
       # print("ang0 =", ang0)
       # print("vdot0 =",vdot0)
       # print("angdot0 =",angdot0)
       # print("v1 =",v1)
       # print("ang1 =", ang1)
       # print("vdot1 =",vdot1)
       # print("angdot1 =",angdot1)
       # print("------------------")
        bp_v = BPoly.from_derivatives([t0,t1], [[v0,vdot0], [v1,vdot1]])
        bp_ang = BPoly.from_derivatives([t0,t1], [[ang0,angdot0], [ang1,angdot1]])
        fade_in_v = bp_v(t_fade_in)
        fade_in_ang = bp_ang(t_fade_in)
        #Replace first values with fade in polynomial values
        v_cor = v
        ang_cor = ang
        v_cor[0:n_k_fade_in] = fade_in_v
        ang_cor[0:n_k_fade_in] = fade_in_ang      
        return t + t_features[-1],v_cor,ang_cor
    
    def generate_multi_predict(self,motion_key): 
        x_raw_save = self.x_raw
        if motion_key == "x": ang_name = "pitch"
        if motion_key == "y": ang_name = "roll"


        print("\033[93m Multi step prediction: Currently using obs vx,pitch,vy,roll for generating pred vx,vy,roll,pitch")
        x_raw,_ = self.extract_features(return_pd=True)
        #Init variables
        t_return = np.array([x_raw["time"].to_numpy()[-1]])
        v_return = np.array([x_raw["blimp_lin_v"+motion_key].to_numpy()[-1]])
        ang_return = np.array([x_raw["blimp_"+ang_name].to_numpy()[-1]])

        #Build initial observation
        t = np.array(x_raw["time"].to_numpy())
        v_x = np.array(x_raw["blimp_lin_vx"].to_numpy())
        v_y = np.array(x_raw["blimp_lin_vy"].to_numpy())
        ang_x = np.array(x_raw["blimp_pitch"].to_numpy())
        ang_y = np.array(x_raw["blimp_roll"].to_numpy())
 

        x_raw_pd = pd.DataFrame({"time":t,"blimp_lin_vx":v_x,"blimp_pitch":ang_x,"blimp_lin_vy":v_y,"blimp_roll":ang_y})


        #Iterate through different prediction cycles
        for i in range(4):
            #Get predictions
            v_x_raw,ang_x_raw = self.calculate_raw_prediction(x_raw_pd.drop("time",axis=1).to_numpy(),motion_key="x")
            v_x_smoothed,ang_x_smoothed = self.calculate_smoothed_prediction(v_x_raw,ang_x_raw)
            t,v_x,ang_x = self.calculate_corrected_prediction(v_x_smoothed,ang_x_smoothed,motion_key="x",pd_features=x_raw_pd)

            v_y_raw,ang_y_raw = self.calculate_raw_prediction(x_raw_pd.drop("time",axis=1).to_numpy(),motion_key="y")
            v_y_smoothed,ang_y_smoothed = self.calculate_smoothed_prediction(v_y_raw,ang_y_raw)
            t,v_y,ang_y = self.calculate_corrected_prediction(v_y_smoothed,ang_y_smoothed,motion_key="y",pd_features=x_raw_pd)

            #Arange prediction to form new observations
            x_raw_pd = pd.DataFrame({"time":t,"blimp_lin_vx":v_x,"blimp_pitch":ang_x,"blimp_lin_vy":v_y,"blimp_roll":ang_y})
            
            #save values
            if motion_key == "x":
                t_return = np.hstack((t_return,t))
                v_return = np.hstack((v_return,v_x))
                ang_return = np.hstack((ang_return,ang_x))
            elif motion_key == "y":
                t_return = np.hstack((t_return,t))
                v_return = np.hstack((v_return,v_y))
                ang_return = np.hstack((ang_return,ang_y))

            print(i,"loop completed")
        #Put prediction generator in original state
        self.prediction_generator.x_raw = x_raw_save
        return t_return,v_return,ang_return

    def calculate_raw_prediction(self,x_raw,motion_key = None):
        self.prediction_generator.x_raw = x_raw
        pred = np.transpose(self.prediction_generator.generate_prediction())
        if self.motion_dir == "xy":
            print("Asuuming that there is vx, vy, roll, pitch in the prediction")
            v = pred[:,:2]
            ang = pred[:,2:]
            if motion_key == "x":
                v=v[:,0]
                ang=ang[:,1]
                print("vx,pitch used")
            elif motion_key == "y":
                v=v[:,1]
                ang=ang[:,0]
                print("vy,roll used")
        elif self.motion_dir == "x":

            if np.shape(pred)[1] == 2:
                print("Assuming that there is vx, pitch in the prediction")
                v = pred[:,0]
                ang = pred[:,1]
            elif np.shape(pred)[1] == 1:
                print("shape",np.shape(pred))
                print("Assuming that there is vx in the prediction")
                v = pred[:,0]
                ang = np.zeros(np.size(v))
        elif self.motion_dir == "y":

            if np.shape(pred)[1] == 2:
                print("Assuming that there is vy, roll in the prediction")
                v = pred[:,0]
                ang = pred[:,1]
            elif np.shape(pred)[1] == 1:
                print("Assuming that there is vy in the prediction")
                v = pred[:,0]
                ang = np.zeros(np.size(v))
        else: 
            raise NotImplementedError("Selected direction"+self.motion_dir+"not implemented!")
        return v,ang

               

    
    def extract_nn_blimp_response(self,motion_key = None):
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        t_pred = np.arange(self.config["dataset_info"]["sequence_length"])*self.dt
        pred = np.transpose(self.prediction_generator.generate_prediction())
        if self.motion_dir == "xy":
            print("Asuuming that there is vx, vy, roll, pitch in the prediction")
            v = pred[:,:2]
            ang = pred[:,2:]
            if motion_key == "x":
                v=v[:,0]
                ang=ang[:,1]
                print("vx,pitch used")
            elif motion_key == "y":
                v=v[:,1]
                ang=ang[:,0]
                print("vy,roll used")
        elif self.motion_dir == "x":

            if np.shape(pred)[1] == 2:
                print("Assuming that there is vx, pitch in the prediction")
                v = pred[:,0]
                ang = pred[:,1]
            elif np.shape(pred)[1] == 1:
                print("shape",np.shape(pred))
                print("Assuming that there is vx in the prediction")
                v = pred[:,0]
                ang = np.zeros(np.size(v))
        elif self.motion_dir == "y":

            if np.shape(pred)[1] == 2:
                print("Assuming that there is vy, roll in the prediction")
                v = pred[:,0]
                ang = pred[:,1]
            elif np.shape(pred)[1] == 1:
                print("Assuming that there is vy in the prediction")
                v = pred[:,0]
                ang = np.zeros(np.size(v))
        else: 
            raise NotImplementedError("Selected direction"+self.motion_dir+"not implemented!")


       
        return t_pred+self.data["time"][idx_mpc_t0],v,ang 
    
 
      

    def calc_poly_fit(self,x_raw,y_raw,x_0,x_end,deg:int):
        #Select data in specified interval
        x = x_raw[(x_raw >= x_0) & (x_raw <= x_end)]
        y = y_raw[(x_raw >= x_0) & (x_raw <= x_end)]
        #Convert relevant data to np
        x_init = x[0]
        y_0 = y[0]
        x = x-x_init
        #perform polyfit
        c = np.polyfit(x,y,deg)
        c_flip = np.flip(c)
        x_plot = x +x_init
        y_plot = np.zeros(np.size(y))
        y_plot = c[0]*x**3 + c[1]*x**2 +c[2]*x**1 + y_0

        return c,x_plot,y_plot
    
    def color_plot_background(self,ax,x0,x_end,facecolor,alpha,linecolor = "white",linestyle = "dashed"):

        ylim = ax.get_ylim()    
        ax.axvspan(x0,x_end, facecolor=facecolor, alpha=alpha)
        ax.vlines([x0,x_end],ylim[0],ylim[1],color = linecolor,linestyle = linestyle)
        return

    
    def get_data_in_time_period(self,data_label,t_0,t_end):
        t = self.data["time"].to_numpy()
        idx_t0 = np.argmax(t>=t_0)
        idx_tend = np.argmax(t>=t_end)
        data_clipped = self.data.iloc[idx_t0:idx_tend]
        t_return = data_clipped["time"].to_numpy()
        # data_return = data_clipped[data_label].to_numpy()
        data_return = data_clipped[data_label].to_numpy()  
        return t_return,data_return




    def plot_x(self,motion_key=None):


        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        
        
        
        #Plot gust data        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_x"],color = "blue")
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        #True data over entire timespan
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vx"],color = "blue",label="True",linewidth = 2)
        ax_long_7.plot(self.data["time"],self.data["blimp_pitch"],color="blue",label="True",linewidth = 2)

        #True data in prediction interval
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = 2*self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        t,v = self.get_data_in_time_period("blimp_lin_vx",t0,tend)
        ax_long_4.plot(t,v,color = "white")
        t,roll = self.get_data_in_time_period("blimp_pitch",t0,tend)
        ax_long_7.plot(t,roll,color = "white")

        #NN raw prediction data
        t_nn,v_nn,ang_nn = self.extract_nn_blimp_response(motion_key=motion_key)
        ax_long_4.plot(t_nn,v_nn,color = "lime",linewidth = 2,label="NN Raw")
        ax_long_7.plot(t_nn,ang_nn,color = "lime",linewidth = 2,label="NN Raw")

        #Smoothed NN pred data
        smoothed_v_nn, smoothed_ang_nn = self.calculate_smoothed_prediction(v_nn,ang_nn)
        ax_long_4.plot(t_nn,smoothed_v_nn,color = "black",label="NN Smoothed")
        ax_long_7.plot(t_nn,smoothed_ang_nn,color = "black",label="NN Smoothed")

        #NN corrected prediction data
#        t_cor,v_cor,ang_cor = self.calculate_corrected_prediction(smoothed_v_nn,smoothed_ang_nn,motion_key = motion_key)
#        ax_long_4.plot(t_cor,v_cor,color = "cyan",label="NN Corrected")
#        ax_long_7.plot(t_cor,ang_cor,color = "cyan",label="NN Corrected")

        #NN multi predict
        t_mp,v_mp,ang_mp = self.generate_multi_predict(motion_key = "x")
        ax_long_4.plot(t_mp,v_mp,color = "orange",linewidth = 2,label = "NN Multi Step")
        ax_long_7.plot(t_mp,ang_mp,color = "orange",linewidth = 2,label = "NN Multi Step")
        
        #Plot other data
        ax_long_3.plot(self.data["time"],self.data["blimp_px"],color = "blue")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ax"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vy"],color="blue",linewidth = 2) 

        
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*5*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*5*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        #add labels
        ax_long_1.set_ylabel("gust v_x \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_x \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_x \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_x \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp pitch vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp pitch \n[rad]")

        #set title and legends
        ax_long_1.set_title("Longitudinal gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
        ax_long_4.legend()
        ax_long_7.legend()
        #activate grid
        ax_long_1.grid()
        ax_long_2.grid()
        ax_long_3.grid()
        ax_long_4.grid()
        ax_long_5.grid()
        ax_long_6.grid()
        ax_long_7.grid()
        if args.save_path is not None:
            fig_long.savefig(os.path.join(save_fig_path,str(T_0)+'_x.png'), bbox_inches='tight')




        if args.save_path is None:
            plt.show()



    def plot_y(self,motion_key = None):
        
        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        
        
        #Plot gust data        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_y"],color = "blue")
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        #True data over entire timespan
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vy"],color = "blue",label="True",linewidth = 2)
        ax_long_7.plot(self.data["time"],self.data["blimp_roll"],color="blue",label="True",linewidth = 2)

        #True data in prediction interval
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = 2*self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        t,v = self.get_data_in_time_period("blimp_lin_vy",t0,tend)
        ax_long_4.plot(t,v,color = "white")
        t,roll = self.get_data_in_time_period("blimp_roll",t0,tend)
        ax_long_7.plot(t,roll,color = "white")

        #NN raw prediction data
        t_nn,v_nn,ang_nn = self.extract_nn_blimp_response(motion_key=motion_key)
        ax_long_4.plot(t_nn,v_nn,color = "lime",linewidth = 2,label="NN Raw")
        ax_long_7.plot(t_nn,ang_nn,color = "lime",linewidth = 2,label="NN Raw")

        #Smoothed NN pred data
        smoothed_v_nn, smoothed_ang_nn = self.calculate_smoothed_prediction(v_nn,ang_nn)
        ax_long_4.plot(t_nn,smoothed_v_nn,color = "black",label="NN Smoothed")
        ax_long_7.plot(t_nn,smoothed_ang_nn,color = "black",label="NN Smoothed")

        #NN corrected prediction data
#        t_cor,v_cor,ang_cor = self.calculate_corrected_prediction(smoothed_v_nn,smoothed_ang_nn,motion_key = motion_key)
#        ax_long_4.plot(t_cor,v_cor,color = "cyan",label="NN Corrected")
#        ax_long_7.plot(t_cor,ang_cor,color = "cyan",label="NN Corrected")

        #NN multi predict
        t_mp,v_mp,ang_mp = self.generate_multi_predict(motion_key = "y")
        ax_long_4.plot(t_mp,v_mp,color = "orange",linewidth = 2,label = "NN Multi Step")
        ax_long_7.plot(t_mp,ang_mp,color = "orange",linewidth = 2,label = "NN Multi Step")
        
        #Plot other data
        ax_long_3.plot(self.data["time"],self.data["blimp_py"],color = "blue")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ay"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vx"],color="blue",linewidth = 2) 

        
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*3*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*5*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*4*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*5*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        
        #add labels
        ax_long_1.set_ylabel("gust v_y \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_y \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_y \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_y \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp roll vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp roll \n[rad]")

        #set title and legend
        ax_long_1.set_title("Lateral gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
        ax_long_4.legend()
        ax_long_7.legend()
        #activate grid
        ax_long_1.grid()
        ax_long_2.grid()
        ax_long_3.grid()
        ax_long_4.grid()
        ax_long_5.grid()
        ax_long_6.grid()
        ax_long_7.grid()
        if args.save_path is not None:
            fig_long.savefig(os.path.join(save_fig_path,str(T_0)+'_y.png'), bbox_inches='tight')
        if args.save_path is None:
            plt.show()

    

    def plot_z(self):
        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_z"],color = "blue")
        #plot data
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        ax_long_3.plot(self.data["time"],self.data["blimp_pz"],color = "blue")
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vz"],color = "blue")
    
        
        #Polyfit data
        t_pf,v_pf,ang_pf,c_v,c_ang = self.extract_polyfit_blimp_response()
        ax_long_4.plot(t_pf,v_pf,color = "white",linewidth = 2)
        ax_long_7.plot(t_pf,ang_pf,color = "white",linewidth = 2)
        # print("cx_pf:",cx_pf)

        #NN data
        t_nn,v_nn,ang_nn = self.extract_nn_blimp_response()
        # print("cx_nn:",cx_nn)
        ax_long_4.plot(t_nn,v_nn,color = "lime",linewidth = 2)
        ax_long_7.plot(t_nn,ang_nn,color = "lime",linewidth = 2)
        # ax_lat_4.plot(t_obs,vy_obs,linestyle = "dotted",color = "yellow")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_az"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vz"],color="blue",linewidth = 2) 
        ax_long_7.plot(self.data["time"],self.data["blimp_yaw"],color="blue",linewidth = 2)
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        #add labels
        ax_long_1.set_ylabel("gust v_z \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_z \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_z \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_z \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp yaw vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp yaw \n[rad]")
        #set title
        ax_long_1.set_title("Vertical gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
        #activate grid
        ax_long_1.grid()
        ax_long_2.grid()
        ax_long_3.grid()
        ax_long_4.grid()
        ax_long_5.grid()
        ax_long_6.grid()
        ax_long_7.grid()
        if args.save_path is not None:
            fig_long.savefig(os.path.join(save_fig_path,str(T_0)+'_z.png'), bbox_inches='tight')
        if args.save_path is None:
            plt.show()

    def plot(self):
        if self.motion_dir == "x":
            self.plot_x()
        elif self.motion_dir == "y":
            self.plot_y()
        elif self.motion_dir == "z":
            self.plot_z()
        elif self.motion_dir == "xy":
            self.plot_x(motion_key="x")
            self.plot_y(motion_key="y")
        return

    
class PredictionGenerator():
    def __init__(self,CONFIG_PATH,MODEL_PATH,IGNORE_ROLL_MOMENT,SHUFFLE,X_RAW,LOAD_CHECKPOINT):
        #Load config
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f)
        
        #Load device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available

        #Define model
        self.model = CausalTCN(self.config).to(device)
        if not LOAD_CHECKPOINT:
            self.model.load_state_dict(torch.load(MODEL_PATH))
        else:
            if self.config["training"]["optimizer"] == "adam":
                optimizer = torch.optim.Adam(self.model.parameters(),
                                     lr=self.config["training"]["lr"],
                                     weight_decay=self.config["training"]["weight_decay"])
                checkpoint = torch.load(MODEL_PATH)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                epoch = checkpoint['epoch']
                loss = checkpoint['loss']
        self.model.eval()
        
            


        self.n = Normalizer(self.config)
        self.ignore_roll_moment = IGNORE_ROLL_MOMENT
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available
        self.shuffle = SHUFFLE
        self.x_raw = X_RAW

        return

    def remove_roll_moment(x):
        return x[:, :-1]
        
    def generate_prediction(self):
        # Configure dataset
        if self.ignore_roll_moment:
            x_transforms = (self.n.normalize_x, self.remove_roll_moment, np.transpose)
        else:
            x_transforms = (self.n.normalize_x, np.transpose)
        data_test = PlotBlimpResponseDataset(self.config,self.x_raw,
                                    x_transforms)

        # Configure dataloader
        dataloader_test = DataLoader(data_test, batch_size=1, shuffle=self.shuffle)
        # Load a datapoint
        iterator = iter(dataloader_test)
        x = next(iterator)

        # Move data to device
        x =  x.float().to(self.device)

        # Get prediction
        with torch.no_grad():
            # Compute prediction
            pred = self.model(x)

        x = x.cpu().numpy()
        x = np.squeeze(x)
        x = np.transpose(x)
        if self.ignore_roll_moment:
            x = self.n.unnormalize_x(np.hstack((x, np.zeros((len(x), 1)))))
        else:
            x = self.n.unnormalize_x(x)

        
        pred = pred.cpu().numpy()
        pred = np.squeeze(pred)
        pred = self.n.unnormalize_y(pred)
        # print("pred =",pred)
        
        return pred
    
class PlotBlimpResponseDataset(Dataset):
    def __init__(self, config,x_raw, x_transform=None):
        self.config = config
        self.x_raw = x_raw
        self.x_transform = x_transform

    def __len__(self):
        return 1
        # return len([f for f in os.listdir(self.y_dir) if os.path.isfile(os.path.join(self.y_dir, f))])

    def __getitem__(self, idx):
        # Load and process feature (x)
        x = self.x_raw
        if not len(x) == self.config["dataset_info"]["sequence_length"]:
            print(f"{idx}.csv",len(x))
        if self.x_transform:
            try:
                for t in self.x_transform:  # Multiple transform functions
                    x = t(x)
            except TypeError:  # Only one transform function
                x = self.x_transform(x)
        return x


if __name__ == '__main__':
    plotter = PlotData(CONFIG_PATH,RUN_PATH,PLOT_REQUEST,T_0,T_MPC,DEG,DT,CUT_OFF_FREQ,LOAD_MODE,LOAD_FEATURE_PATH,LOAD_LABEL_PATH,LOAD_CHECKPOINT,MODEL_PATH,IGNORE_ROLL_MOMENT,TARGET,CORRECT_OFFSET,MULTI_T_MPC,MULTI_DT)
    plotter.plot()
    pass
