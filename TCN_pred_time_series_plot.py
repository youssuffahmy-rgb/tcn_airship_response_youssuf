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
from tf.transformations import euler_from_quaternion,quaternion_from_euler,quaternion_inverse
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



CONFIG_PATH = "/home/pgoldschmid/data_recording/multi_rotor_airship_docking/tcn_airship_response/config/config_v3.0.yaml"
MODEL_PATH = "/home/pgoldschmid/data_recording/multi_rotor_airship_docking/tcn_airship_response/models/model_v3.0.pth"

LOAD_CHECKPOINT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_11.csv"
# RUN_PATH = "/mnt/data_3/tcn_training_data/run_10/episode_1.csv"


T_0 = 2.2 #s
T_MPC = 3 #s
DT = 0.1 #s

MS_STEPS = 2


TARGET = "docking_port"


if args.time is not None:
    T_0 = float(args.time)
    save_fig_path = args.save_path
    print("T_O =",T_0)
    print("save_fig_path =",save_fig_path)
if args.save_path is not None:
    plt.rcParams["figure.figsize"] = (20, 11)


class PlotData():
    def __init__(self,CONFIG_PATH,RUN_PATH,T_0,T_MPC,DT,LOAD_CHECKPOINT,MODEL_PATH,TARGET,MS_STEPS):
        
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f)
        #Store values in class
        self.t_0 = T_0
        self.t_mpc = T_MPC
        self.dt = DT
        self.run_path = RUN_PATH
        self.target = TARGET
        self.ms_steps = MS_STEPS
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
        self.data["blimp_px"] = self.data["blimp_px"]-self.data["blimp_px"][0]
        self.data["blimp_py"] = self.data["blimp_py"]-self.data["blimp_py"][0]
        self.data["blimp_pz"] = self.data["blimp_pz"]-self.data["blimp_pz"][0]

        #Run functions to generate derivatives
        lin_a = self.diff_smoothing(self.data["time"].to_numpy(),self.data[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy())
        self.data["blimp_lin_ax"] = lin_a[:,0]
        self.data["blimp_lin_ay"] = lin_a[:,1]
        self.data["blimp_lin_az"] = lin_a[:,2]
        ang_dot = self.diff_smoothing(self.data["time"].to_numpy(),self.data[["blimp_roll","blimp_pitch","blimp_yaw"]].to_numpy())

        self.data["blimp_ang_vx"] = ang_dot[:,0]
        self.data["blimp_ang_vy"] = ang_dot[:,1]
        self.data["blimp_ang_vz"] = ang_dot[:,2]
        self.x_raw= self.extract_features(0)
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
        if "z" in combined:
            motion_dir += "z"
    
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
        # t.transform.translation.x = row["dp_transform_px"]
        # t.transform.translation.y = row["dp_transform_py"]
        # t.transform.translation.z = row["dp_transform_pz"]

        t.transform.translation.x = 0
        t.transform.translation.y = 0
        t.transform.translation.z = 0
        q = quaternion_inverse([row["dp_transform_qx"],row["dp_transform_qy"],row["dp_transform_qz"],row["dp_transform_qw"]])
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        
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

        #Determine the orientation in quaternion
        q = np.array([p.pose.orientation.x,p.pose.orientation.y,p.pose.orientation.z,p.pose.orientation.w])
        roll,pitch,yaw = euler_from_quaternion(q)
        euler = [roll,pitch,yaw]

        #Fix the angular range of the roll angle which is 180 deg off (probably due to the odom sensor being mounted
        # rotated by 180 deg, however, the pose data is displayed in world frame)
        euler_t = euler
        if euler[0] > 0:
            euler_t[0] = euler[0] + np.pi
        elif euler[0] < 0:
            euler_t[0] = euler[0] - np.pi
        qt = quaternion_from_euler(euler_t[0],euler_t[1],euler_t[2])
        roll_t,pitch_t,yaw_t = euler_from_quaternion(qt)


        pt = p
        return pt.pose.orientation.x,pt.pose.orientation.y,pt.pose.orientation.z,pt.pose.orientation.w,roll_t,pitch_t,yaw_t


    def calc_diff(self,x_h,x):
        x_dot = np.zeros(np.shape(x))
        h = np.mean(np.diff(x_h))
        for i in range(2,len(x[0,:])-2,1):
            x_dot[0,i] = (-x[0,i+2] + 8*x[0,i+1] - 8*x[0,i-1] + x[0,i-2]) / (12*h)
            x_dot[1,i] = (-x[1,i+2] + 8*x[1,i+1] - 8*x[1,i-1] + x[1,i-2]) / (12*h)
            x_dot[2,i] = (-x[2,i+2] + 8*x[2,i+1] - 8*x[2,i-1] + x[2,i-2]) / (12*h)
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

    def extract_features(self,idx_start_extract, return_pd = False):
        #Functions returns the features with "sequence length" many entries. The features are selected starting with time t. Either a pandas data frame is returned or a numpy array, depending on the input parameter return_pd
        t_vec = self.data["time"].to_numpy()
        idx_t0 = idx_start_extract
        data_clipped = self.data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        if return_pd:
            x = data_clipped
        else:
            x = data_clipped[features_list].to_numpy()
        return x


    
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
    
    def calculate_corrected_prediction(self,v,ang,pd_features = None):
        if pd_features is None:
            raise ValueError("Requiring the features as pd")
        else:
            x = pd_features
            t_features = x["time"].to_numpy()
        t = np.arange(len(v[0,:]))*self.config["dataset_info"]["dt"]
        v_dot_features = self.diff_smoothing(t_features,x[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy().T)
        ang_dot_features = self.diff_smoothing(t_features,x[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy().T)
        v_dot =  self.diff_smoothing(t,v)
        ang_dot =  self.diff_smoothing(t,ang)

        #Fit a polyomial of degree 3 in such a way that it bridges 
        #the gap from end of observations until somewhere in the predictions.
        #The first order derivative is used to obtain kink-free connection points.
        #Define number of fade in time steps

        n_k_fade_in = 15
        t_fade_in = np.arange(n_k_fade_in)*self.config["dataset_info"]["dt"]

        t0 = 0
        t1 = t_fade_in[-1]

        v0 =   x[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1,:]
        ang0 = x[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy()[-1,:]
        vdot0 = v_dot_features[-1,:]
        angdot0 = ang_dot_features[-1,:]
        v1 = v[:,n_k_fade_in]
        ang1 = ang[:,n_k_fade_in]
        vdot1 = v_dot[:,n_k_fade_in]
        angdot1 = ang_dot[:,n_k_fade_in]
        bp_v = np.hstack((BPoly.from_derivatives([t0,t1], [[v0[0],vdot0[0]], [v1[0],vdot1[0]]]),BPoly.from_derivatives([t0,t1], [[v0[1],vdot0[1]], [v1[1],vdot1[1]]]),BPoly.from_derivatives([t0,t1], [[v0[2],vdot0[2]], [v1[2],vdot1[2]]])))
        bp_ang = np.hstack((BPoly.from_derivatives([t0,t1], [[ang0[0],angdot0[0]], [ang1[0],angdot1[0]]]),BPoly.from_derivatives([t0,t1], [[ang0[1],angdot0[1]], [ang1[1],angdot1[1]]]),BPoly.from_derivatives([t0,t1], [[ang0[2],angdot0[2]], [ang1[2],angdot1[2]]])))
        fade_in_v = np.vstack((bp_v[0](t_fade_in),bp_v[1](t_fade_in),bp_v[2](t_fade_in)))
        fade_in_ang = np.vstack((bp_ang[0](t_fade_in),bp_ang[1](t_fade_in),bp_ang[2](t_fade_in)))
        # fade_in_ang = bp_ang[:,t_fade_in]
        #Replace first values with fade in polynomial values
        v_cor = v
        ang_cor = ang
        v_cor[:,0:n_k_fade_in] = fade_in_v
        ang_cor[:,0:n_k_fade_in] = fade_in_ang      
        return t+t_features[-1],v_cor,ang_cor
    
    def generate_multi_predict(self,idx_start_extract): 
        try:
            x_raw = self.extract_features(idx_start_extract=idx_start_extract-self.config["dataset_info"]["sequence_length"],return_pd=True )
            # x_raw.to_csv("tcn_x_raw.csv")
            print("idx_start =",idx_start_extract-self.config["dataset_info"]["sequence_length"])
        except:
            # if not status:
                return [],[],[]
        x_raw_return = x_raw

        #Init variables
        t_return = np.array([x_raw["time"].to_numpy()[-1]])

        v_return = np.array([x_raw[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1]]).T
        ang_return = np.array([x_raw[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy()[-1]]).T

        #Initialize with 0 values
        t_return = np.hstack((t_return,np.zeros(self.config["dataset_info"]["sequence_length"])))
        v_return = np.hstack((v_return,np.zeros((3,self.config["dataset_info"]["sequence_length"]))))
        ang_return = np.hstack((ang_return,np.zeros((3,self.config["dataset_info"]["sequence_length"]))))

        #Build initial observation
        t = np.array(x_raw["time"].to_numpy())
        v_x = np.array(x_raw["blimp_lin_vx"].to_numpy()) 
        v_y = np.array(x_raw["blimp_lin_vy"].to_numpy())
        v_z = np.array(x_raw["blimp_lin_vz"].to_numpy())
        ang_x = np.array(x_raw["blimp_pitch"].to_numpy())
        ang_y = np.array(x_raw["blimp_roll"].to_numpy())
        ang_z = np.array(x_raw["blimp_yaw"].to_numpy())
 
        #CONSIDER ORDER OF ANGLES!!!
        x_raw_pd = pd.DataFrame.from_dict({"time":t,"blimp_lin_vx":v_x,"blimp_pitch":ang_x,"blimp_lin_vy":v_y,"blimp_roll":ang_y,"blimp_lin_vz":v_z,"blimp_yaw":ang_z})


        #Iterate through different prediction cycles
        for i in range(self.ms_steps):
            #Get predictions
            v_raw,ang_raw = self.calculate_raw_prediction(x_raw_pd.drop("time",axis=1).to_numpy())
            #Possibly check axis
            v_smoothed,ang_smoothed = self.calculate_smoothed_prediction(v_raw,ang_raw)

            t,v,ang = self.calculate_corrected_prediction(v_smoothed,ang_smoothed,pd_features=x_raw_pd)

            # v = v_smoothed
            # ang = ang_smoothed
            # print("remove helper code")

            #Arange prediction to form new observations
            x_raw_pd = pd.DataFrame.from_dict({"time":t,"blimp_lin_vx":v[0,:],"blimp_pitch":ang[0,:],"blimp_lin_vy":v[1,:],"blimp_roll":ang[1,:],"blimp_lin_vz":v[2,:],"blimp_yaw":ang[2,:]})
            #save values
            if i == 0:

                t_return[1:] = t
                v_return[:,1:] = v
                ang_return[:,1:] = ang
            else:
                t_return = np.hstack((t_return,t))
                v_return = np.hstack((v_return,v))
                ang_return = np.hstack((ang_return,ang))
        

        return t_return,v_return,ang_return

    def calculate_raw_prediction(self,x_raw):
        self.prediction_generator.x_raw = x_raw
        pred = np.transpose(self.prediction_generator.generate_prediction())
            # print("Assuming that there is vx, vy, vz,roll, pitch,yaw in the prediction")
        v = pred[:,:3].T
        ang = pred[:,3:].T
        
        #swap x,y angles
        ang = ang[[1,0,2],:]

        return v,ang
    


    
    def extract_nn_blimp_response(self,motion_key = None):
        t = self.data["time"].to_numpy()
        # idx_start_extract = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        idx_add = (int(T_0/self.config["dataset_info"]["dt"]))
        idx_start_extract = self.config["dataset_info"]["sequence_length"]+idx_add
        print("idx_start_extract",idx_start_extract)
        x_raw = self.extract_features(idx_start_extract=idx_start_extract-self.config["dataset_info"]["sequence_length"],return_pd=True )
        t = np.array(x_raw["time"].to_numpy())
        v_x = np.array(x_raw["blimp_lin_vx"].to_numpy()) 
        v_y = np.array(x_raw["blimp_lin_vy"].to_numpy())
        v_z = np.array(x_raw["blimp_lin_vz"].to_numpy())
        ang_x = np.array(x_raw["blimp_pitch"].to_numpy())
        ang_y = np.array(x_raw["blimp_roll"].to_numpy())
        ang_z = np.array(x_raw["blimp_yaw"].to_numpy())
 
        #CONSIDER ORDER OF ANGLES!!!
        x_raw_pd = pd.DataFrame.from_dict({"time":t,"blimp_lin_vx":v_x,"blimp_pitch":ang_x,"blimp_lin_vy":v_y,"blimp_roll":ang_y,"blimp_lin_vz":v_z,"blimp_yaw":ang_z})

        self.prediction_generator.x_raw = x_raw_pd.drop("time",axis=1).to_numpy()
        t_pred = np.arange(self.config["dataset_info"]["sequence_length"])*self.dt
        pred = np.transpose(self.prediction_generator.generate_prediction())
        v = pred[:,:3].T
        ang = pred[:,3:].T
        
        #swap x,y angles
        ang = ang[[1,0,2],:]
        return t_pred+self.data["time"][idx_start_extract],v,ang 

    
    def color_plot_background(self,ax,x0,x_end,facecolor,alpha,linecolor = "white",linestyle = "dashed",label = ""):

        ylim = ax.get_ylim()
        if not label == "":
            ax.axvspan(x0,x_end, facecolor=facecolor, alpha=alpha,label = label)
        else:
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

    def plot_combined(self,motion_key=None):

        plt.rcParams['text.usetex'] = True
        fig_long,(ax_long_1,ax_long_2) = plt.subplots(2,1,figsize=(8,6))
        
        
        
        #Plot gust data        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_x"],label = r"Wind gust $v_x$",color = "blue")
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_y"],label = r"Wind gust $v_y$",color = "red")
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_z"],label = r"Wind gust $v_z$",color = "orange")

        #True data over entire timespan
        ax_long_2.plot(self.data["time"],self.data["blimp_lin_vx"],linestyle = "dotted",color = "blue",  label="True $v_x$",linewidth = 2)
        ax_long_2.plot(self.data["time"],self.data["blimp_lin_vy"],linestyle = "dotted",color = "red",   label="True $v_y$",linewidth = 2)
        ax_long_2.plot(self.data["time"],self.data["blimp_lin_vz"],linestyle = "dotted",color = "orange",label="True $v_z$",linewidth = 2)

        #True data in prediction interval
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = 2*self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        t,vx = self.get_data_in_time_period("blimp_lin_vx",t0,tend)
        t,vy = self.get_data_in_time_period("blimp_lin_vy",t0,tend)
        t,vz = self.get_data_in_time_period("blimp_lin_vz",t0,tend)
        ax_long_2.plot(t,vx,linestyle = "dotted",color = "blue")
        ax_long_2.plot(t,vy,linestyle = "dotted",color = "red")
        ax_long_2.plot(t,vz,linestyle = "dotted",color = "orange")


        #NN multi predict
        #TODO add selection of starting idx by user
        idx_add = (int(T_0/self.config["dataset_info"]["dt"]))
        t_mp,v_mp,ang_mp = self.generate_multi_predict(self.config["dataset_info"]["sequence_length"]+idx_add)
        ax_long_2.plot(t_mp,v_mp[0,:],color = "darkblue",linewidth = 2,  label = "TCN $v_x$")
        ax_long_2.plot(t_mp,v_mp[1,:],color = "darkred",linewidth = 2,   label = "TCN $v_y$")
        ax_long_2.plot(t_mp,v_mp[2,:],color = "darkorange",linewidth = 2,label = "TCN $v_z$")
        

        
        #Add background coloring
        self.color_plot_background(ax_long_2,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Observation")
        self.color_plot_background(ax_long_2,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        for i in range(1,self.ms_steps+1):
            if i == 1:
                self.color_plot_background(ax_long_2,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Recursive prediction")
            else:
                self.color_plot_background(ax_long_2,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)

        #add labels
        ax_long_1.set_ylabel("Wind gust velocity \n[m/s]")
        ax_long_2.set_ylabel("Blimp velocity \n[m/s]")
        ax_long_2.set_xlabel("t [s]")


        #set title and legends
        ax_long_1.set_title("Wind Gust")
        ax_long_2.set_title("Predicted Effect of the Wind Gust on the Blimp")
        ax_long_1.legend(ncols=1, loc='upper right')#,bbox_to_anchor=(0, 1) fontsize='small')
        # ax_long_1.legend()
        ax_long_2.legend(ncols=3, loc='lower right')
        
        #activate grid
        ax_long_1.grid()
        ax_long_2.grid()
        plt.savefig("wind_gust_prediction.svg",bbox_inches="tight")

        if args.save_path is not None:
            fig_long.savefig(os.path.join(save_fig_path,str(T_0)+'_x.png'), bbox_inches='tight')




        if args.save_path is None:
            plt.show()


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
        ax_long_4.plot(t_nn,v_nn[0,:],color = "lime",linewidth = 2,label="NN Raw")
        ax_long_7.plot(t_nn,ang_nn[0,:],color = "lime",linewidth = 2,label="NN Raw")

        #Smoothed NN pred data
        smoothed_v_nn, smoothed_ang_nn = self.calculate_smoothed_prediction(v_nn,ang_nn)
        ax_long_4.plot(t_nn,smoothed_v_nn[0,:],color = "black",label="NN Smoothed")
        ax_long_7.plot(t_nn,smoothed_ang_nn[0,:],color = "black",label="NN Smoothed")

        #NN corrected prediction data
#        t_cor,v_cor,ang_cor = self.calculate_corrected_prediction(smoothed_v_nn,smoothed_ang_nn,motion_key = motion_key)
#        ax_long_4.plot(t_cor,v_cor,color = "cyan",label="NN Corrected")
#        ax_long_7.plot(t_cor,ang_cor,color = "cyan",label="NN Corrected")

        #NN multi predict
        #TODO add selection of starting idx by user
        idx_add = T_0*(int(1/self.config["dataset_info"]["dt"]))
        t_mp,v_mp,ang_mp = self.generate_multi_predict(self.config["dataset_info"]["sequence_length"]+idx_add)
        ax_long_4.plot(t_mp,v_mp[0,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        ax_long_7.plot(t_mp,ang_mp[0,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        
        #Plot other data
        ax_long_3.plot(self.data["time"],self.data["blimp_px"],color = "blue")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ax"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vy"],color="blue",linewidth = 2) 

        
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        for i in range(1,self.ms_steps+1):
            if i == 1:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
            else:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)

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
        ax_long_4.set_zorder(1)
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
        ax_long_4.plot(t_nn,v_nn[1,:],color = "lime",linewidth = 2,label="NN Raw")
        ax_long_7.plot(t_nn,ang_nn[1,:],color = "lime",linewidth = 2,label="NN Raw")

        #Smoothed NN pred data
        smoothed_v_nn, smoothed_ang_nn = self.calculate_smoothed_prediction(v_nn,ang_nn)
        ax_long_4.plot(t_nn,smoothed_v_nn[1,:],color = "black",label="NN Smoothed")
        ax_long_7.plot(t_nn,smoothed_ang_nn[1,:],color = "black",label="NN Smoothed")

        #NN corrected prediction data
#        t_cor,v_cor,ang_cor = self.calculate_corrected_prediction(smoothed_v_nn,smoothed_ang_nn,motion_key = motion_key)
#        ax_long_4.plot(t_cor,v_cor,color = "cyan",label="NN Corrected")
#        ax_long_7.plot(t_cor,ang_cor,color = "cyan",label="NN Corrected")

        #NN multi predict
        idx_add = T_0*(int(1/self.config["dataset_info"]["dt"]))
        t_mp,v_mp,ang_mp = self.generate_multi_predict(self.config["dataset_info"]["sequence_length"]+idx_add)

        ax_long_4.plot(t_mp,v_mp[1,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        ax_long_7.plot(t_mp,ang_mp[1,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        
        #Plot other data
        ax_long_3.plot(self.data["time"],self.data["blimp_py"],color = "blue")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ay"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vx"],color="blue",linewidth = 2) 

        
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        for i in range(1,self.ms_steps+1):
            if i == 1:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
            else:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)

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
        ax_long_4.set_zorder(1)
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

    def plot_z(self,motion_key = None):
        
        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        
        
        #Plot gust data        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_z"],color = "blue")
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        #True data over entire timespan
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vz"],color = "blue",label="True",linewidth = 2)
        ax_long_7.plot(self.data["time"],self.data["blimp_yaw"],color="blue",label="True",linewidth = 2)

        #True data in prediction interval
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = 2*self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        t,v = self.get_data_in_time_period("blimp_lin_vz",t0,tend)
        ax_long_4.plot(t,v,color = "white")
        t,roll = self.get_data_in_time_period("blimp_yaw",t0,tend)
        ax_long_7.plot(t,roll,color = "white")

        #NN raw prediction data
        t_nn,v_nn,ang_nn = self.extract_nn_blimp_response(motion_key=motion_key)
        ax_long_4.plot(t_nn,v_nn[2,:],color = "lime",linewidth = 2,label="NN Raw")
        ax_long_7.plot(t_nn,ang_nn[2,:],color = "lime",linewidth = 2,label="NN Raw")

        #Smoothed NN pred data
        smoothed_v_nn, smoothed_ang_nn = self.calculate_smoothed_prediction(v_nn,ang_nn)
        ax_long_4.plot(t_nn,smoothed_v_nn[2,:],color = "black",label="NN Smoothed")
        ax_long_7.plot(t_nn,smoothed_ang_nn[2,:],color = "black",label="NN Smoothed")

        #NN corrected prediction data
#        t_cor,v_cor,ang_cor = self.calculate_corrected_prediction(smoothed_v_nn,smoothed_ang_nn,motion_key = motion_key)
#        ax_long_4.plot(t_cor,v_cor,color = "cyan",label="NN Corrected")
#        ax_long_7.plot(t_cor,ang_cor,color = "cyan",label="NN Corrected")

        #NN multi predict
        idx_add = T_0*(int(1/self.config["dataset_info"]["dt"]))
        t_mp,v_mp,ang_mp = self.generate_multi_predict(self.config["dataset_info"]["sequence_length"]+idx_add)
        ax_long_4.plot(t_mp,v_mp[2,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        ax_long_7.plot(t_mp,ang_mp[2,:],color = "orange",linewidth = 2,label = "NN Multi Step")
        
        #Plot other data
        ax_long_3.plot(self.data["time"],self.data["blimp_py"],color = "blue")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ay"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vx"],color="blue",linewidth = 2) 

        
    #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5,label = "Obs. period")
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*2*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.4,label="Prediction period")
        for i in range(1,self.ms_steps+1):
            if i == 1:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2,label = "Multi Step pred. period")
            else:
                self.color_plot_background(ax_long_4,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
                self.color_plot_background(ax_long_7,self.t_0+self.dt*i*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*(i+1)*self.config["dataset_info"]["sequence_length"],facecolor="indigo",alpha=0.2)
        #add labels
        ax_long_1.set_ylabel("gust v_z \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_z \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_z \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_z \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp yaw vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp yaw \n[rad]")

        #set title and legend
        ax_long_1.set_title("Vertical gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
        ax_long_4.legend()
        ax_long_4.set_zorder(1)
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
            fig_long.savefig(os.path.join(save_fig_path,str(T_0)+'_z.png'), bbox_inches='tight')
        if args.save_path is None:
            plt.show()


    

    def plot(self):
        self.plot_combined()
        # self.plot_x(motion_key="x")
        # self.plot_y(motion_key="y")
        # self.plot_z(motion_key="z")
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
    plotter = PlotData(CONFIG_PATH,RUN_PATH,T_0,T_MPC,DT,LOAD_CHECKPOINT,MODEL_PATH,TARGET,MS_STEPS)
    plotter.plot()
    pass
