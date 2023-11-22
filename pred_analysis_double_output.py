from utils.data import Normalizer
from networks.tcn import TCN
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


parser = argparse.ArgumentParser(description="Script for plotting data")
parser.add_argument("-p","--save_path", help="Path to the save directory",default=None)
parser.add_argument("-t","--time", help="Observation start time for plotting",default=None)


args = parser.parse_args()



CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v0.13.yaml"
MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/models/model_v0.13.pth"
# MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/checkpoints/latest_checkpoint_v0.13.pth"

MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/models/model_v2.13.pth"
CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/config/config_v2.13.yaml"
# CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_4/tcn/config/config_v4.13.yaml"
# MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_4/tcn/checkpoints/latest_checkpoint_v4.13.pth"
LOAD_CHECKPOINT = False
IGNORE_ROLL_MOMENT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_440.csv"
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
        else: raise KeyError("Direction of Motion could not be detected")
        print("Detected direction of motion:",self.motion_dir)
        #Import required data data
        self.data = pd.read_csv(RUN_PATH)
        self.data["time"] = self.data["time"]-self.data["time"][0]
        self.data["blimp_px"] = self.data["blimp_px"]-self.data["blimp_px"][0]
        self.data["blimp_py"] = self.data["blimp_py"]-self.data["blimp_py"][0]
        self.data["blimp_pz"] = self.data["blimp_pz"]-self.data["blimp_pz"][0]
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



        #Run functions to generate derivatives
        self.data["blimp_lin_ax"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vx"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_lin_ay"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vy"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_lin_az"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_lin_vz"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vx"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_roll"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vy"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_pitch"].to_numpy(),0,self.cut_off_freq)
        self.data["blimp_ang_vz"] = self.diff_smoothing(self.data["time"].to_numpy(),self.data["blimp_yaw"].to_numpy(),0,self.cut_off_freq)
        self.x_raw = self.extract_features()
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,IGNORE_ROLL_MOMENT,False,self.x_raw,LOAD_CHECKPOINT)
        return
    
    def get_motion_direction(self):
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        combined = '\t'.join(features_list)
        motion_dir = None
        if "x" in combined:
            motion_dir = "x"
        elif "y" in combined:
            motion_dir = "y"
        elif "x" in combined and "y" in combined:
            raise NotImplementedError("Currently the plot script can only handle separate treatment of long. and lateral movement.")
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


    def diff_smoothing(self,x_h,x,x_dot0,cut_off_freq):
        cut_off_ang_freq = 2*np.pi * cut_off_freq
        x_dot_filtered = np.zeros(np.size(x))
        x_dot_filtered[0] = x_dot0
        for i in range(1,len(x)):
            dt_sample = x_h[i]-x_h[i-1]
            x_dot_filtered[i] = np.exp(-cut_off_ang_freq*dt_sample)*x_dot_filtered[i-1] + (1 - np.exp(-cut_off_ang_freq*dt_sample)) * (x[i] - x[i-1]) / dt_sample
        return x_dot_filtered

    def extract_features(self):
        if self.load_mode == "RUN":
            t = self.data["time"].to_numpy()
            idx_t0 = np.argmax(t>=self.t_0)
            data_clipped = self.data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
            features_list = extract_keys(self.config["normalization"]["training_data_range"])
            x = data_clipped[features_list].to_numpy()
        elif self.load_mode == "DATASET":
            x = pd.read_csv(self.load_feature_path).drop("t",axis = 1).to_numpy()
        return x
    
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

    def generate_multi_predict(self):   
        assert self.multi_dt <= self.t_mpc, "Choose smaller value for MULTI_DT (MULTI_DT < T_MPC)"
        #Copy data
        x_raw = deepcopy(self.x_raw)
        #Calculate number of discrete steps used to generate new observation values
        n_idx = int(np.ceil(self.multi_dt/self.dt))
        #Calculate number of required prediction cycles
        n_predict = int(np.rint(self.multi_t_mpc/(self.multi_dt)))
        print("n_predict =",n_predict)
        #Calculate prediction time vector
        t_pred = np.arange(n_idx)*self.dt
        #Init variables
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        t_return = np.array([self.data["time"][idx_mpc_t0]])
        v_return = np.array([x_raw[-1,0]])
        ang_return = np.array([x_raw[-1,-1]])
        #Iterate through different prediction cycles
        for i in range(n_predict):
            #Get prediction
            self.prediction_generator.x_raw = x_raw
            c_v,c_ang = self.prediction_generator.generate_prediction()
            v_obs = self.evaluate_polynomial(c_v,t_pred,v_return[-1])
            ang_obs = self.evaluate_polynomial(c_ang,t_pred,ang_return[-1])
            #Attach new values to feature vector
            x_raw = np.vstack((x_raw,np.transpose(np.vstack((v_obs,ang_obs)))))
            #Select last n_observation_values elements to bring feature vector to the correct length
            x_raw = x_raw[n_idx:,:]
            #save values
            t_return = np.hstack((t_return,t_pred+t_return[-1]))
            v_return = np.hstack((v_return,v_obs))
            ang_return = np.hstack((ang_return,ang_obs))
        #Put prediction generator in original state
        self.prediction_generator.x_raw = self.x_raw
        return t_return,v_return,ang_return

    def evaluate_polynomial(self,c,x,y0):
        return c[0]*x**3 +c[1]*x**2 + c[2]*x + y0

    
    def extract_nn_blimp_response(self):
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        t_pred = np.arange(int(self.t_mpc*(1/self.dt)))*self.dt
        c_v,c_ang = self.prediction_generator.generate_prediction()
        if self.correct_offset:
            v = c_v[0]*t_pred**3 + c_v[1]*t_pred**2 + c_v[2]*t_pred**1 
            ang = c_ang[0]*t_pred**3 + c_ang[1]*t_pred**2 + c_ang[2]*t_pred**1
            print("NN velocity prediction calculated with last entry in first observation vector")
            print("NN angle prediction calculated with last entry in last observation vector")
            v = v + self.x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_lin_v"+self.motion_dir)]
            ang = ang + self.x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_"+self.angle_name)]
        else:
            v = c_v[0]*t_pred**3 + c_v[1]*t_pred**2 + c_v[2]*t_pred**1 + c_v[3]
            ang = c_ang[0]*t_pred**3 + c_ang[1]*t_pred**2 + c_ang[2]*t_pred**1 + c_ang[3]
       
        return t_pred+self.data["time"][idx_mpc_t0],v,ang,c_v,c_ang 
      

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




    def plot_x(self):


        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        
        
        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_x"],color = "blue")
        #plot data
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        ax_long_3.plot(self.data["time"],self.data["blimp_px"],color = "blue")
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vx"],color = "blue")
    
        
        # #Polyfit data
        # t_pf,v_pf,ang_pf,c_v,c_ang = self.extract_polyfit_blimp_response()
        # ax_long_4.plot(t_pf,v_pf,color = "white",linewidth = 2)
        # ax_long_7.plot(t_pf,ang_pf,color = "white",linewidth = 2)
        # # print("cx_pf:",cx_pf)

        #NN data
        t_nn,v_nn,ang_nn,c_v_nn,c_ang_nn = self.extract_nn_blimp_response()
        # print("cx_nn:",cx_nn)
        ax_long_4.plot(t_nn,v_nn,color = "lime",linewidth = 2)
        ax_long_7.plot(t_nn,ang_nn,color = "lime",linewidth = 2)
        #NN multi predict
        t_mp,v_mp,ang_mp = self.generate_multi_predict()
        ax_long_4.plot(t_mp,v_mp,color = "orange",linewidth = 2)
        ax_long_7.plot(t_mp,ang_mp,color = "orange",linewidth = 2)
        # ax_lat_4.plot(t_obs,vy_obs,linestyle = "dotted",color = "yellow")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ax"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vy"],color="blue",linewidth = 2) 
        ax_long_7.plot(self.data["time"],self.data["blimp_pitch"],color="blue",linewidth = 2)
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        # self.color_plot_background(ax_long_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        # self.color_plot_background(ax_long_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+1*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+1*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+3*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+3*self.t_mpc,facecolor="indigo",alpha=0.4)
        #add labels
        ax_long_1.set_ylabel("gust v_x \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_x \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_x \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_x \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp pitch vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp pitch \n[rad]")
        #set title
        ax_long_1.set_title("Longitudinal gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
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



    def plot_y(self):
        
        

        fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
        
        
        
        ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_y"],color = "blue")
        #plot data
        ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

        ax_long_3.plot(self.data["time"],self.data["blimp_py"],color = "blue")
        ax_long_4.plot(self.data["time"],self.data["blimp_lin_vy"],color = "blue")
    
        
        #Get selected rows
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0 + self.multi_t_mpc
        t,v = self.get_data_in_time_period("blimp_lin_vy",t0,tend)
        ax_long_4.plot(t,v,color = "white")
        t,roll = self.get_data_in_time_period("blimp_roll",t0,tend)
        ax_long_7.plot(t,roll,color = "white")

        # print("cx_pf:",cx_pf)

        #NN data
        t_nn,v_nn,ang_nn,c_v_nn,c_ang_nn = self.extract_nn_blimp_response()
        # print("cx_nn:",cx_nn)
        ax_long_4.plot(t_nn,v_nn,color = "lime",linewidth = 2)
        ax_long_7.plot(t_nn,ang_nn,color = "lime",linewidth = 2)
        #NN multi predict
        t_mp,v_mp,ang_mp = self.generate_multi_predict()
        ax_long_4.plot(t_mp,v_mp,color = "orange",linewidth = 2)
        ax_long_7.plot(t_mp,ang_mp,color = "orange",linewidth = 2)
        # ax_lat_4.plot(t_obs,vy_obs,linestyle = "dotted",color = "yellow")
        ax_long_5.plot(self.data["time"],self.data["blimp_lin_ay"],color="blue",linewidth = 2)
        ax_long_6.plot(self.data["time"],self.data["blimp_ang_vx"],color="blue",linewidth = 2) 
        ax_long_7.plot(self.data["time"],self.data["blimp_roll"],color="blue",linewidth = 2)
        # #Polyfit data
        # t_pf,v_pf,ang_pf,c_v,c_ang = self.extract_polyfit_blimp_response()
        # ax_long_4.plot(t_pf,v_pf,color = "white",linewidth = 2)
        # ax_long_7.plot(t_pf,ang_pf,color = "white",linewidth = 2)
        #Get selected rows
        t0 = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0
        tend = self.config["dataset_info"]["sequence_length"]*self.dt + self.t_0 + self.multi_t_mpc
        t,v = self.get_data_in_time_period("blimp_lin_vy",t0,tend)
        ax_long_4.plot(t,v,color = "white")
        t,roll = self.get_data_in_time_period("blimp_roll",t0,tend)
        ax_long_7.plot(t,roll,color = "white")
        #Add background coloring
        self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        # self.color_plot_background(ax_long_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        # self.color_plot_background(ax_long_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+1*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+1*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+3*self.t_mpc,facecolor="indigo",alpha=0.4)
        self.color_plot_background(ax_long_7,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+2*self.t_mpc,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+3*self.t_mpc,facecolor="indigo",alpha=0.4)



        #add labels
        ax_long_1.set_ylabel("gust v_y \n[m/s]")
        ax_long_2.set_ylabel("gust status \n[-]")
        ax_long_3.set_ylabel("blimp p_y \n[m]")
        ax_long_4.set_ylabel("blimp lin. v_x \n[m/s]")
        ax_long_5.set_ylabel("reconstructed\nblimp lin. a_y \n[m/s**2]")
        ax_long_6.set_ylabel("reconstructed\nblimp roll vel.\n[rad/s]" )
        ax_long_7.set_xlabel("time [s]")
        ax_long_7.set_ylabel("blimp roll \n[rad]")
        #set title
        ax_long_1.set_title("Lateral gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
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
        t_nn,v_nn,ang_nn,c_v_nn,c_ang_nn = self.extract_nn_blimp_response()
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
        return

    
class PredictionGenerator():
    def __init__(self,CONFIG_PATH,MODEL_PATH,IGNORE_ROLL_MOMENT,SHUFFLE,X_RAW,LOAD_CHECKPOINT):
        #Load config
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f)
        
        #Load device
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # Use GPU if available

        #Define model
        self.model = TCN(self.config).to(device)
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
        pred = self.n.unnormalize_y(pred)
        pred = np.squeeze(pred)
        # print("pred =",pred)
        cv_pred = pred[0:3]
        cang_pred = pred[3:7]
        return cv_pred,cang_pred
    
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
