from utils.time_series_data import Normalizer
from networks.residual_block_tcn import CausalTCN 
from geometry_msgs.msg import TransformStamped, Vector3Stamped, PoseStamped
import numpy as np
from tf.transformations import euler_from_quaternion,quaternion_from_euler
import tf2_geometry_msgs

from mpl_toolkits.mplot3d import Axes3D 
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from torch.utils.data import Dataset, DataLoader
import torch

import yaml
from utils.code_snippets import extract_keys,get_feature_idx
import pandas as pd
from scipy import signal
from scipy.interpolate import BPoly




create_compare_data_dt = 0.2
CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v0.30.yaml"
MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/models/model_v0.30.pth"
LOAD_CHECKPOINT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_440.csv"

MPC_FREQ = 5 #hz
DT_MPC = 0.1 #s time step used for internal integration in MPC
N_MPC = 98 #number of prediction steps used in the mpc
T_MPC = DT_MPC*N_MPC


TARGET = "docking_port"

MOTION_KEY = "y"

MS_STEPS = 4
SAMPLE_IDX = 5 #idx of starting timestep t = sample_idx*(1/MPC_FREQ))



class CompareData():
    def __init__(self):
        self.init_gust_status = None
        self.t_ms = None
        self.v_x_ms = None
        self.v_y_ms = None
        self.ang_x_ms = None
        self.ang_y_ms = None
        self.t_c = None
        self.v_x_c = None
        self.v_y_c = None
        self.ang_x_c = None
        self.ang_y_c = None
        self.t_true = None
        self.v_x_true = None
        self.v_y_true = None
        self.ang_x_true = None
        self.ang_y_true = None
        self.obs_init = None
        return


        

class Analysis():
    def __init__(self,TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MPC_FREQ,MOTION_KEY,MS_STEPS):
        
        #Load parameters
        self.target = TARGET
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f) 
        self.model_path = MODEL_PATH
        self.mpc_freq = MPC_FREQ
        # self.dt_mpc = DT_MPC
        # self.n_mpc = N_MPC
        # self.t_mpc = self.dt_mpc*self.n_mpc
        # self.multi_t_mpc = MULTI_T_MPC
        # self.multi_dt = MULTI_DT
        self.run_path = RUN_PATH
        self.model_path = MODEL_PATH
        self.ms_steps = MS_STEPS
        self.motion_key = MOTION_KEY
        self.motion_dir = self.get_motion_direction()
        if self.motion_dir == "x": self.angle_name = "pitch"
        elif self.motion_dir == "y": self.angle_name = "roll"
        elif self.motion_dir == "z": self.angle_name = "yaw"
        elif self.motion_dir == "xy": self.angle_name = ["pitch","roll"]
        else: raise KeyError("Direction of Motion could not be detected")
        print("Detected direction of motion:",self.motion_dir)
            

        #Read pandas data but only after observation period has passed so that predictions are just bad because not enough data had been collected
        #Calc number of timesteps required by the multi-step prediction
        # self.num_idx_in_multi_step_period = int(np.ceil((self.multi_t_mpc*self.config["dataset_info"]["dt"])))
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
        #Clean data
        self.data["time"] = self.data["time"]-self.data["time"].iloc[0]
        self.data["blimp_lin_vx"] = self.data["blimp_lin_vx"]-self.data["blimp_lin_vx"][0]
        self.x_raw = self.extract_features(t=0)
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,False,False,self.x_raw,LOAD_CHECKPOINT)
       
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
    


    def extract_features(self,t=0, return_pd = False):
        t_vec = self.data["time"].to_numpy()
        idx_t0 = np.argmax(t_vec>=t)
        data_clipped = self.data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        if return_pd:
            x = data_clipped
        else:
            x = data_clipped[features_list].to_numpy()
        return x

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


    
    def integrate_b_over_a(self,dt,a,b,b0):
        b_int = np.zeros(np.shape(a))
        b_int[0] = b0
        for i in range(1,len(b)):
            b_int[i] = self.one_step_first_order_euler(dt,b[i-1],b_int[i-1])
        return b_int

    def one_step_first_order_euler(self,h,y_dot,y0):
        return  h*y_dot + y0


    def predict_const(self,t0,v0,ang0):
        
        # idx_stop = idx_start + int(np.rint(self.multi_t_mpc*freq_log))
        num_ele =  int(np.rint(self.ms_steps*(self.config["dataset_info"]["sequence_length"]) + 1))
        t = t0+np.arange(0,num_ele)*self.config["dataset_info"]["dt"]
        v = np.array(len(t)*[v0])
        ang = np.array(len(t)*[ang0])
        return t,v,ang
    
    def calc_diff(self,x_h,x):
        x_dot = np.zeros(np.size(x))
        x_filtered = np.zeros(np.size(x))
        h = np.mean(np.diff(x_h))
        for i in range(2,len(x)-2,1):
            x_dot[i] = (-x[i+2] + 8*x[i+1] - 8*x[i-1] + x[i-2]) / (12*h)
        return x_dot
    
    def diff_smoothing(self,x_h,x):
        '''
        padding in the beginning and end of x will be done with 0s.
        Error is of 4th order
        '''
        x_dot = self.calc_diff(x_h,x)
        # x_dot_filtered = butter_lowpass_filter(x_dot, cut_off_freq, fs, order=1)
        x_dot_filtered = signal.savgol_filter(x_dot, window_length=11, polyorder=3, mode="nearest")
        return x_dot_filtered
    

    
    def extract_true_enu_values(self,idx_start_extract,motion_key = None):
        freq_log = int(np.rint(1/self.config["dataset_info"]["dt"]))

        idx_start = idx_start_extract# + self.config["dataset_info"]["sequence_length"]
        # idx_stop = idx_start + int(np.rint(self.multi_t_mpc*freq_log))
        idx_stop = idx_start + int(np.rint(self.ms_steps*(self.config["dataset_info"]["sequence_length"]) + 1))


        # print("len(self.data)",len(self.data),"idx_stop",idx_stop)

        t = self.data["time"].iloc[idx_start:idx_stop]
        if motion_key == "x":
            ang = self.data["blimp_pitch"].iloc[idx_start:idx_stop]
            v = self.data["blimp_lin_vx"].iloc[idx_start:idx_stop]
        if  motion_key == "y":
            ang = self.data["blimp_roll"].iloc[idx_start:idx_stop]
            v = self.data["blimp_lin_vy"].iloc[idx_start:idx_stop]
        if  motion_key == "z":
            ang = self.data["blimp_yaw"].iloc[idx_start:idx_stop]
            v = self.data["blimp_lin_vz"].iloc[idx_start:idx_stop]
        return t,v,ang
    
    def calc_sample_init_t(self):
        """
        Function extracts the times and associated idx in the data at which the MPC
        starts a new cycle. The function considers the frequency of the MPC execution
        and the frequency with which the dataset was recorded
        """
        t = self.data["time"].to_numpy()
        freq_log = int(np.rint(1/self.config["dataset_info"]["dt"]))
        idx_stride = int(np.rint(freq_log/self.mpc_freq)) #stride of idx defining the number of idx between two executions of MPC (start point of MPC cycle)
        #Discard the last entries to make sure that there is enough time left for the prediction within the recorded time
        discard_idx = int(self.ms_steps*np.ceil((self.config["dataset_info"]["sequence_length"])/idx_stride))
        #Consider observation time period
        observation_idx = int(np.ceil((self.config["dataset_info"]["sequence_length"])/idx_stride))
        idx_start_extract = np.arange(0,len(t),idx_stride)[observation_idx+1:-discard_idx-self.ms_steps]
        t_start_extract = t[idx_start_extract]
        return t_start_extract,idx_start_extract
    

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
        v_dot_features = self.diff_smoothing(t_features,x["blimp_lin_v"+motion_key].to_numpy())
        ang_dot_features = self.diff_smoothing(t_features,x["blimp_"+ang_name].to_numpy())
        v_dot =  self.diff_smoothing(t,v)
        ang_dot =  self.diff_smoothing(t,ang)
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
    
    def generate_multi_predict(self,motion_key=None,t = None): 
        x_raw_save = self.x_raw
        if motion_key == "x": ang_name = "pitch"
        if motion_key == "y": ang_name = "roll"


        # print("\033[93m Multi step prediction: Currently using obs vx,pitch,vy,roll for generating pred vx,vy,roll,pitch")
        x_raw = self.extract_features(return_pd=True,t=t-self.config["dataset_info"]["sequence_length"]*self.config["dataset_info"]["dt"])
        x_raw_return = x_raw
        #Init variables
        # print("motion_key = ",motion_key)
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
        for i in range(self.ms_steps):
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

            # print(i,"loop completed")
        #Put prediction generator in original state
        self.prediction_generator.x_raw = x_raw_save
        return t_return,v_return,ang_return,x_raw_return

    def calculate_raw_prediction(self,x_raw,motion_key = None):
        self.prediction_generator.x_raw = x_raw
        pred = np.transpose(self.prediction_generator.generate_prediction())
        if self.motion_dir == "xy":
            # print("Asuuming that there is vx, vy, roll, pitch in the prediction")
            v = pred[:,:2]
            ang = pred[:,2:]
            if motion_key == "x":
                v=v[:,0]
                ang=ang[:,1]
                # print("vx,pitch used")
            elif motion_key == "y":
                v=v[:,1]
                ang=ang[:,0]
                # print("vy,roll used")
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
    
    def create_analysis_sample_set(self):
        t_start_extract,idx_start_extract = self.calc_sample_init_t()
        self.sample_set = 0*[CompareData()]
        for i in range(len(idx_start_extract)):
            sample_set_tmp = CompareData()
            #Store gust status at the beginning of the (multi-step) prediction horizon
            sample_set_tmp.init_gust_status = self.data["gust_status"].iloc[idx_start_extract[i]]
            #Extract features and generate multistep prediction
            t_ms,v_x_ms,ang_x_ms,x_raw_init = self.generate_multi_predict(motion_key = "x",t=t_start_extract[i])
            t_ms,v_y_ms,ang_y_ms,x_raw_init = self.generate_multi_predict(motion_key = "y",t=t_start_extract[i])
            #Extract true data
            t_true,v_x_true,ang_x_true = self.extract_true_enu_values(idx_start_extract[i],motion_key = "x")
            t_true,v_y_true,ang_y_true = self.extract_true_enu_values(idx_start_extract[i],motion_key = "y")
            #Extract const model data
            t_c,v_x_c,ang_x_c = self.predict_const(t_start_extract[i],self.data["blimp_lin_vx"].iloc[idx_start_extract[i]],self.data["blimp_pitch"].iloc[idx_start_extract[i]])
            t_c,v_y_c,ang_y_c = self.predict_const(t_start_extract[i],self.data["blimp_lin_vy"].iloc[idx_start_extract[i]],self.data["blimp_roll"].iloc[idx_start_extract[i]])
            #Store extracted data
            sample_set_tmp.t_true = t_true
            sample_set_tmp.v_x_true = v_x_true
            sample_set_tmp.v_y_true = v_y_true
            sample_set_tmp.ang_x_true = ang_x_true
            sample_set_tmp.ang_y_true = ang_y_true
            sample_set_tmp.t_ms = t_ms
            sample_set_tmp.v_x_ms = v_x_ms
            sample_set_tmp.v_y_ms = v_y_ms
            sample_set_tmp.ang_x_ms = ang_x_ms
            sample_set_tmp.ang_y_ms = ang_y_ms
            sample_set_tmp.t_c = t_c
            sample_set_tmp.v_x_c = v_x_c
            sample_set_tmp.v_y_c = v_y_c
            sample_set_tmp.ang_x_c = ang_x_c
            sample_set_tmp.ang_y_c = ang_y_c
            sample_set_tmp.obs_init = x_raw_init
            self.sample_set.append(sample_set_tmp)
            # print("len(sample_set.t_true) =",len(sample_set_tmp.t_true))
            # print("len(sample_set.t_ms) =",len(sample_set_tmp.t_ms))
            # print("len(sample_set.t_c) =",len(sample_set_tmp.t_c))
            # print("----")
        return
    
    def plot_sample(self,sample_idx,motion_key = None):
        print("plotting sample",sample_idx)
        s = self.sample_set[sample_idx]
        if motion_key == "x":
            fig,(ax_1,ax_2) = plt.subplots(2,1)
            ax_1.plot(s.obs_init["time"],s.obs_init["blimp_lin_vx"],label = "obs.")
            ax_1.plot(s.t_ms,s.v_x_ms,color = "blue",label ="NN vel.")
            ax_1.plot(s.t_c,s.v_x_c,color = "red",label ="const vel. ")
            ax_1.plot(s.t_true,s.v_x_true,color = "cyan",label ="true")
            ax_1.set_ylabel("vx [m/s]")
            ax_1.grid()
            ax_1.set_title("Comparsion longitudinal"+"\nNumber of multi steps: "+str(self.ms_steps)+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
            ax_1.legend()

            ax_2.plot(s.obs_init["time"],s.obs_init["blimp_pitch"],label = "obs.")
            ax_2.plot(s.t_ms,s.ang_x_ms,color = "blue",label ="NN vel.")
            ax_2.plot(s.t_c,s.ang_x_c,color = "red",label ="const vel. ")
            ax_2.plot(s.t_true,s.ang_x_true,color = "cyan",label ="true")
            ax_2.set_ylabel("pitch [rad]")
            ax_2.grid()
            plt.show()    
        if motion_key == "y":
            fig,(ax_1,ax_2) = plt.subplots(2,1)
            ax_1.plot(s.obs_init["time"],s.obs_init["blimp_lin_vy"],label = "obs.")
            ax_1.plot(s.t_ms,s.v_y_ms,color = "blue",label ="NN vel.")
            ax_1.plot(s.t_c,s.v_y_c,color = "red",label ="const vel. ")
            ax_1.plot(s.t_true,s.v_y_true,color = "cyan",label ="true")
            ax_1.set_ylabel("vy [m/s]")
            ax_1.grid()
            ax_1.set_title("Comparsion lateral"+"\nNumber of multi steps: "+str(self.ms_steps)+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
            ax_1.legend()
            
            ax_2.plot(s.obs_init["time"],s.obs_init["blimp_roll"],label = "obs.")
            ax_2.plot(s.t_ms,s.ang_y_ms,color = "blue",label ="NN vel.")
            ax_2.plot(s.t_c,s.ang_y_c,color = "red",label ="const vel. ")
            ax_2.plot(s.t_true,s.ang_y_true,color = "cyan",label ="true")
            ax_2.set_ylabel("roll [rad]")
            ax_2.grid()
            plt.show()                

    def calc_sample_errors(self,sample_idx,motion_key = None):
        s = self.sample_set[sample_idx]         
        if motion_key == "x":
            err_ms_v = np.mean(np.abs(s.v_x_ms-s.v_x_true))
            err_c_v = np.mean(np.abs(s.v_x_c-s.v_x_true))   
            err_ms_ang = np.mean(np.abs(s.ang_x_ms-s.ang_x_true))
            err_c_ang = np.mean(np.abs(s.ang_x_c-s.ang_x_true))
        
        if motion_key == "y":
            err_ms_v = np.mean(np.abs(s.v_y_ms-s.v_y_true))
            err_c_v = np.mean(np.abs(s.v_y_c-s.v_y_true))   
            err_ms_ang = np.mean(np.abs(s.ang_y_ms-s.ang_y_true))
            err_c_ang = np.mean(np.abs(s.ang_y_c-s.ang_y_true))

        return err_ms_v,err_c_v,err_ms_ang,err_c_ang

   
    
    def calc_errors_over_time(self,motion_key = None):
        t = []
        e_ms_v = []
        e_c_v = []
        e_ms_ang = []
        e_c_ang = []
        for i in range(len(self.sample_set)):
            s = self.sample_set[i] 
            t.append(s.t_c[0])
            err_ms_v,err_c_v,err_ms_ang,err_c_ang = self.calc_sample_errors(i,motion_key=motion_key)
            e_ms_v.append(err_ms_v)
            e_c_v.append(err_c_v)
            e_ms_ang.append(err_ms_ang)
            e_c_ang.append(err_c_ang)
        return np.array(t),np.array(e_ms_v),np.array(e_c_v), np.array(e_ms_ang),np.array(e_c_ang)
    
    def plot_errors_over_time(self):
        t,e_ms_v,e_c_v,e_ms_ang,e_c_ang = self.calc_errors_over_time(motion_key=self.motion_key)
        fig,(ax_0,ax_1,ax_2) = plt.subplots(3,1)

        gust_status = [item.init_gust_status for item in self.sample_set]
        ax_0.plot(t,gust_status)
        ax_1.plot(t,e_ms_v,label="NN vel.",color="blue")
        ax_1.plot(t,e_c_v,label="const vel.",color="red")
        ax_1.legend()
        ax_2.plot(t,e_ms_ang,label="NN",color="blue")
        ax_2.plot(t,e_c_ang,label="const",color="red")
        ax_0.set_title("\nMean absolute error per logged timestep in prediction horizon"+
                       "\nDirection of Motion: "+self.motion_key+
                       "\nMulti steps:"+str(self.ms_steps)+
                       "\nPrediction horizon: "+str(self.ms_steps*self.config["dataset_info"]["sequence_length"]*self.config["dataset_info"]["dt"])+"s"+
                       "\n"+self.run_path+
                       "\n"+self.model_path
                       )
        ax_0.set_ylabel("gust status [-]")
        ax_1.set_ylabel("error v [m/s]")
        ax_2.set_ylabel("error ang [rad]")
        ax_0.grid()
        ax_1.grid()
        ax_2.grid()
        plt.show()
            


        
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
    analysis = Analysis(TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MPC_FREQ,MOTION_KEY,MS_STEPS)
    analysis.create_analysis_sample_set()
    analysis.calc_sample_errors(SAMPLE_IDX,motion_key=MOTION_KEY)
    # analysis.plot_sample(SAMPLE_IDX,motion_key=MOTION_KEY)

    analysis.plot_errors_over_time()





