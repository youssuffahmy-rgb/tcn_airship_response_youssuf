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
from utils.code_snippets import get_feature_idx



parser = argparse.ArgumentParser(description="Script for plotting data")
parser.add_argument("-p","--save_path", help="Path to the save directory",default=None)
parser.add_argument("-t","--time", help="Observation start time for plotting",default=None)


args = parser.parse_args()



# CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v2.10.yaml"
# MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/models/model_v2.10.pth"
MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/models/model_v2.9.pth"
CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/config/config_v2.9.yaml"
# MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/checkpoints/latest_checkpoint_v2.10.pth"
LOAD_CHECKPOINT = False
IGNORE_ROLL_MOMENT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_120.csv"
PLOT_REQUEST = ["lat","long","vert"]
LOAD_MODE = "RUN" #"RUN" - load temporal sequence from specified run; "DATASET" - load temporal sequence from dataset
# LOAD_FEATURE_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/extracted_dataset_v4_latlon/train/x/10.csv"
# LOAD_LABEL_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/extracted_dataset_v4_latlon/train/y/10.csv"
LOAD_FEATURE_PATH = "test"
LOAD_LABEL_PATH = "test"
FEATURES_LIST = ["blimp_lin_vx","blimp_lin_ax","blimp_ang_vx","blimp_pitch","blimp_lin_vy","blimp_lin_ay","blimp_ang_vy","blimp_roll","blimp_lin_vz","blimp_lin_az","blimp_ang_vz","blimp_yaw"]
T_0 = 1
T_MPC = 3
DEG = 3
DT = 0.1 #s
CUT_OFF_FREQ = 0.3 #hz

TARGET = "docking_port"


if args.time is not None:
    T_0 = float(args.time)
    save_fig_path = args.save_path
    print("T_O =",T_0)
    print("save_fig_path =",save_fig_path)
if args.save_path is not None:
    plt.rcParams["figure.figsize"] = (20, 11)


class PlotData():
    def __init__(self,CONFIG_PATH,RUN_PATH,PLOT_REQUEST,FEATURES_LIST,T_0,T_MPC,DEG,DT,CUT_OFF_FREQ,LOAD_MODE,LOAD_FEATURE_PATH,LOAD_LABEL_PATH,LOAD_CHECKPOINT,MODEL_PATH,IGNORE_ROLL_MOMENT,TARGET):
        
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f)
        #Store values in class
        self.t_0 = T_0
        self.t_mpc = T_MPC
        self.deg = DEG
        self.dt = DT
        self.cut_off_freq = CUT_OFF_FREQ
        self.features_list = FEATURES_LIST
        self.plot_request = PLOT_REQUEST
        self.run_path = RUN_PATH
        self.load_mode = LOAD_MODE
        self.load_feature_path = LOAD_FEATURE_PATH
        self.load_label_path = LOAD_LABEL_PATH
        self.target = TARGET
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
        x_raw = self.extract_features()
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,IGNORE_ROLL_MOMENT,False,x_raw,LOAD_CHECKPOINT)
        return
    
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
            x = data_clipped[self.features_list].to_numpy()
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
        c_x,tx,vx = self.calc_poly_fit(self.data["time"].to_numpy(),self.data["blimp_lin_vx"].to_numpy(),self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt,self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt+self.t_mpc,self.deg)
        c_y,ty,vy = self.calc_poly_fit(self.data["time"].to_numpy(),self.data["blimp_lin_vy"].to_numpy(),self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt,self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt+self.t_mpc,self.deg)
        c_z,tz,vz = self.calc_poly_fit(self.data["time"].to_numpy(),self.data["blimp_lin_vz"].to_numpy(),self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt,self.t_0+self.config["dataset_info"]["sequence_length"]*self.dt+self.t_mpc,self.deg)
        
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        px0 = self.data["blimp_px"][idx_mpc_t0]
        py0 = self.data["blimp_py"][idx_mpc_t0]
        pz0 = self.data["blimp_pz"][idx_mpc_t0]

        
        px = self.integrate_b_over_a(self.dt,tx,vx,px0)
        py = self.integrate_b_over_a(self.dt,ty,vy,py0)
        pz = self.integrate_b_over_a(self.dt,tz,vz,pz0)
        return tx,px,vx,py,vy,pz,vz,c_x,c_y,c_z
    
    def extract_dataset_blimp_response(self):
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        t_pred = np.arange(int(self.t_mpc*(1/self.dt)))*self.dt
        px0 = self.data["blimp_px"][idx_mpc_t0]
        py0 = self.data["blimp_py"][idx_mpc_t0]
        pz0 = self.data["blimp_pz"][idx_mpc_t0]

        #Load params
        c = pd.read_csv(self.load_label_path).iloc[10].to_numpy()
        cx = c[0:4]
        cy = c[4:8]
        cz = c[8:]
        vx = cx[0]*t_pred**3 + cx[1]*t_pred**2 + cx[2]*t_pred**1 + cx[3]
        vy = cy[0]*t_pred**3 + cy[1]*t_pred**2 + cy[2]*t_pred**1 + cy[3]
        vz = cz[0]*t_pred**3 + cz[1]*t_pred**2 + cz[2]*t_pred**1 + cz[3]
        px = self.integrate_b_over_a(self.dt,t_pred,vx,px0)
        py = self.integrate_b_over_a(self.dt,t_pred,vy,py0)
        pz = self.integrate_b_over_a(self.dt,t_pred,vz,pz0)
        return t_pred+self.data["time"][idx_mpc_t0],px,vx,py,vy,pz,vz,cx,cy,cz


    
    def extract_nn_blimp_response(self):
        t = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        px0 = self.data["blimp_px"][idx_mpc_t0]
        py0 = self.data["blimp_py"][idx_mpc_t0]
        pz0 = self.data["blimp_pz"][idx_mpc_t0]
        t_pred = np.arange(int(self.t_mpc*(1/self.dt)))*self.dt
        cx,cy,cz = self.prediction_generator.generate_prediction()


        vx_0 = self.prediction_generator.x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_lin_vx")]
        vy_0 = self.prediction_generator.x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_lin_vy")]
        vz_0 = self.prediction_generator.x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_lin_vz")]


        vx = cx[0]*t_pred**3 + cx[1]*t_pred**2 + cx[2]*t_pred**1 + vx_0
        vy = cy[0]*t_pred**3 + cy[1]*t_pred**2 + cy[2]*t_pred**1 + vy_0
        vz = cz[0]*t_pred**3 + cz[1]*t_pred**2 + cz[2]*t_pred**1 + vz_0
        px = self.integrate_b_over_a(self.dt,t_pred,vx,px0)
        py = self.integrate_b_over_a(self.dt,t_pred,vy,py0)
        pz = self.integrate_b_over_a(self.dt,t_pred,vz,pz0)
        return t_pred+self.data["time"][idx_mpc_t0],px,vx,py,vy,pz,vz,cx,cy,cz
    
    def extract_observation_period(self):
        t = self.data["time"].to_numpy()
        idx_obs_begin = np.argmax(t>=self.t_0) 
        idx_obs_end = np.argmax(t>=self.t_0) + self.config["dataset_info"]["sequence_length"]
        data_clipped = self.data.iloc[idx_obs_begin:idx_obs_end]
        return data_clipped["time"],data_clipped["blimp_lin_vx"],data_clipped["blimp_lin_vy"],data_clipped["blimp_lin_vz"]


    def integrate_b_over_a(self,dt,a,b,b0):
        b_int = np.zeros(np.shape(a))
        b_int[0] = b0
        for i in range(1,len(b)):
            b_int[i] = self.one_step_first_order_euler(dt,b[i-1],b_int[i-1])
        return b_int
    
    def one_step_first_order_euler(self,h,y_dot,y0):
        return  h*y_dot + y0
    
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
    
    def color_plot_background(self,ax,x0,x_end,facecolor,alpha):

        ylim = ax.get_ylim()    
        ax.axvspan(x0,x_end, facecolor=facecolor, alpha=alpha)
        return

    
    def plot(self):
        if "trajectory" in self.plot_request:
        #Figure with 3D plot of flight trajectory and max wind gust direction vector
            ax3D = plt.figure(1).add_subplot(111,projection="3d")
            ax3D.plot3D(self.data["blimp_px"],self.data["blimp_py"],self.data["blimp_pz"])
            ax3D.set_xlabel("x [m]")
            ax3D.set_ylabel("y [m]")
            ax3D.set_zlabel("z [m]")
            ax3D.set_title("Relative Blimp Trajectory "+self.run_path)
            ax3D.elev = 20
            ax3D.azim = 45

            #Find moment in which wind gust hits blimp
            pre_gust_duration = self.data["pre_gust_duration"][10]
            #Find index in time 
            t = self.data["time"].to_numpy()
            idx_gust = np.argmax(t>pre_gust_duration)
            px_arrow = self.data["blimp_px"][idx_gust]
            py_arrow = self.data["blimp_py"][idx_gust]
            pz_arrow = self.data["blimp_pz"][idx_gust]

            ax3D.quiver(px_arrow,py_arrow,pz_arrow,self.data["max_abs_gust_velocity"][10]*self.data["norm_gust_dir_x"][10],self.data["max_abs_gust_velocity"][10]*self.data["norm_gust_dir_y"][10],self.data["max_abs_gust_velocity"][10]*self.data["norm_gust_dir_z"][10],color ="red")


        if "long" in self.plot_request:
            fig_long,(ax_long_1,ax_long_2,ax_long_3,ax_long_4,ax_long_5,ax_long_6,ax_long_7) = plt.subplots(7,1)
            ax_long_1.plot(self.data["time"],self.data["cur_gust_vel_x"],color = "blue")
            #plot data
            ax_long_2.plot(self.data["time"],self.data["gust_status"],color = "blue")

            ax_long_3.plot(self.data["time"],self.data["blimp_px"],color = "blue")
            ax_long_4.plot(self.data["time"],self.data["blimp_lin_vx"],color = "blue")
        
            
            #Polyfit data
            t_pf,px_pf,vx_pf,_,_,_,_,cx_pf,_,_ = self.extract_polyfit_blimp_response()
            ax_long_3.plot(t_pf,px_pf,color = "white",linewidth = 2)
            ax_long_4.plot(t_pf,vx_pf,color = "white",linewidth = 2)
            print("cx_pf:",cx_pf)

            #NN data
            t_nn,px_nn,vx_nn,_,_,_,_,cx_nn,_,_ = self.extract_nn_blimp_response()
            t_obs,_,vy_obs,_ = self.extract_observation_period()
            print("cx_nn:",cx_nn)
            if self.load_mode == "DATASET":
                t_ds,px_ds,vx_ds,_,_,_,_,cx_ds,_,_ = self.extract_dataset_blimp_response()
                print("cx_ds:",cx_ds)
                ax_long_3.plot(t_ds,px_ds,color = "cyan")
                ax_long_4.plot(t_ds,vx_ds,color = "cyan")
            ax_long_3.plot(t_nn,px_nn,color = "lime",linewidth = 2)
            ax_long_4.plot(t_nn,vx_nn,color = "lime",linewidth = 2)
            # ax_lat_4.plot(t_obs,vy_obs,linestyle = "dotted",color = "yellow")
            ax_long_5.plot(self.data["time"],self.data["blimp_lin_ax"],color="blue",linewidth = 2)
            ax_long_6.plot(self.data["time"],self.data["blimp_ang_vy"],color="blue",linewidth = 2) 
            ax_long_7.plot(self.data["time"],self.data["blimp_pitch"],color="blue",linewidth = 2)
            #Add background coloring
            self.color_plot_background(ax_long_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_long_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_long_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_long_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_long_3,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
            self.color_plot_background(ax_long_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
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



        if "lat" in self.plot_request:
            fig_lat,(ax_lat_1,ax_lat_2,ax_lat_3,ax_lat_4,ax_lat_5,ax_lat_6,ax_lat_7) = plt.subplots(7,1)
            ax_lat_1.plot(self.data["time"],self.data["cur_gust_vel_y"],color = "blue",linewidth = 2)
            #plot data
            ax_lat_2.plot(self.data["time"],self.data["gust_status"],color = "blue",linewidth = 2)
            ax_lat_3.plot(self.data["time"],self.data["blimp_py"],color = "blue",linewidth = 2)
            ax_lat_4.plot(self.data["time"],self.data["blimp_lin_vy"],color = "blue",linewidth = 2)
            
            #Polyfit data
            t_pf,_,_,py_pf,vy_pf,_,_,_,c_pf,_ = self.extract_polyfit_blimp_response()
            ax_lat_3.plot(t_pf,py_pf,color = "white",linewidth = 2)
            ax_lat_4.plot(t_pf,vy_pf,color = "white",linewidth = 2)
            print("cy_pf:",c_pf)

            #NN data
            t_nn,_,_,py_nn,vy_nn,_,_,_,cy_nn,_ = self.extract_nn_blimp_response()
            t_obs,_,vy_obs,_ = self.extract_observation_period()
            print("cy_nn:",cy_nn)
            if self.load_mode == "DATASET":
                t_ds,_,_,py_ds,vy_ds,_,_,_,cy_ds,_ = self.extract_dataset_blimp_response()
                print("cy_ds:",cy_ds)
                ax_lat_3.plot(t_ds,py_ds,color = "cyan")
                ax_lat_4.plot(t_ds,vy_ds,color = "cyan")



            ax_lat_3.plot(t_nn,py_nn,color = "lime",linewidth = 2)
            ax_lat_4.plot(t_nn,vy_nn,color = "lime",linewidth = 2)
            # ax_lat_4.plot(t_obs,vy_obs,linestyle = "dotted",color = "yellow")
            ax_lat_5.plot(self.data["time"],self.data["blimp_lin_ay"],color="blue",linewidth = 2)
            ax_lat_6.plot(self.data["time"],self.data["blimp_ang_vx"],color="blue",linewidth = 2) 
            ax_lat_7.plot(self.data["time"],self.data["blimp_roll"],color="blue",linewidth = 2)
            #Add background coloring
            self.color_plot_background(ax_lat_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_lat_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_lat_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_lat_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_lat_3,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
            self.color_plot_background(ax_lat_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
         
            #set limit values
            # ax_lat_4.set_ylim(self.config["normalization"]["training_data_range"]["blimp_lin_vy"])
            # ax_lat_5.set_ylim(self.config["normalization"]["training_data_range"]["blimp_lin_ay"])
            # ax_lat_6.set_ylim(self.config["normalization"]["training_data_range"]["blimp_ang_vy"])
            # ax_lat_6.set_ylim(self.config["normalization"]["training_data_range"]["blimp_roll"])

            #add labels
            ax_lat_1.set_ylabel("gust v_y \n[m/s]")
            ax_lat_2.set_ylabel("gust status \n[-]")
            ax_lat_3.set_ylabel("blimp p_y \n[m]")
            ax_lat_4.set_ylabel("blimp lin. v_y \n[m/s]")
            ax_lat_5.set_ylabel("reconstructed\nblimp lin. a_y \n[m/s**2]")
            ax_lat_6.set_ylabel("reconstructed\nblimp roll vel.\n[rad/s]" )
            ax_lat_7.set_xlabel("time [s]")
            ax_lat_7.set_ylabel("blimp pitch \n[rad]")
            #set title
            ax_lat_1.set_title("Lateral gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
            #activate grid
            ax_lat_1.grid()
            ax_lat_2.grid()
            ax_lat_3.grid()
            ax_lat_4.grid()
            ax_lat_5.grid()
            ax_lat_6.grid()
            ax_lat_7.grid()

            if args.save_path is not None:
                fig_lat.savefig(os.path.join(save_fig_path,str(T_0)+'_y.png'), bbox_inches='tight')
        

        if "vert" in self.plot_request:
            fig_vert,(ax_vert_1,ax_vert_2,ax_vert_3,ax_vert_4,ax_vert_5,ax_vert_6,ax_vert_7) = plt.subplots(7,1)
            ax_vert_1.plot(self.data["time"],self.data["cur_gust_vel_z"],color = "blue",linewidth = 2)
            #plot data
            ax_vert_2.plot(self.data["time"],self.data["gust_status"],color = "blue",linewidth = 2)
            ax_vert_3.plot(self.data["time"],self.data["blimp_pz"],color = "blue",linewidth = 2)
            ax_vert_4.plot(self.data["time"],self.data["blimp_lin_vz"],color = "blue",linewidth = 2)
            
            #Polyfit data
            t_pf,_,_,_,_,pz_pf,vz_pf,_,_,cz_pf = self.extract_polyfit_blimp_response()
            ax_vert_3.plot(t_pf,pz_pf,color = "white",linewidth = 2)
            ax_vert_4.plot(t_pf,vz_pf,color = "white",linewidth = 2)
            print("cz_pf:",cz_pf)

            #NN data
            t_nn,_,_,_,_,pz_nn,vz_nn,_,_,cz_nn = self.extract_nn_blimp_response()
            t_obs,_,vy_obs,_ = self.extract_observation_period()
            print("cz_nn:",cz_nn)
            if self.load_mode == "DATASET":
                t_ds,_,_,_,_,pz_ds,vz_ds,_,_,cz_ds = self.extract_dataset_blimp_response()
                print("cz_ds:",cz_ds)
                ax_vert_3.plot(t_ds,pz_ds,color = "cyan")
                ax_vert_4.plot(t_ds,vz_ds,color = "cyan")

            ax_vert_3.plot(t_nn,pz_nn,color = "lime",linewidth = 2)
            ax_vert_4.plot(t_nn,vz_nn,color = "lime",linewidth = 2)
            ax_vert_5.plot(self.data["time"],self.data["blimp_lin_az"],color="blue",linewidth = 2)
            ax_vert_6.plot(self.data["time"],self.data["blimp_ang_vz"],color="blue",linewidth = 2)
            ax_vert_7.plot(self.data["time"],self.data["blimp_yaw"],color="blue",linewidth = 2)

            #Add background coloring
            self.color_plot_background(ax_vert_4,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_vert_5,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_vert_6,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_vert_7,self.t_0,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],facecolor="yellow",alpha=0.5)
            self.color_plot_background(ax_vert_3,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
            self.color_plot_background(ax_vert_4,self.t_0+self.dt*self.config["dataset_info"]["sequence_length"],self.t_0+self.dt*self.config["dataset_info"]["sequence_length"]+self.t_mpc,facecolor="indigo",alpha=0.8)
         

            #add labels
            ax_vert_1.set_ylabel("gust v_z \n[m/s]")
            ax_vert_2.set_ylabel("gust status \n[-]")
            ax_vert_3.set_ylabel("blimp p_z \n[m]")
            ax_vert_4.set_ylabel("blimp lin. v_z \n[m/s]")
            ax_vert_5.set_ylabel("reconstructed\nblimp lin. a_z \n[m/s**2]")
            ax_vert_6.set_ylabel("reconstructed\nblimp yaw vel.\n[rad/s]" )
            ax_vert_7.set_xlabel("time [s]")
            ax_vert_7.set_ylabel("blimp yaw \n[rad]")
            #set title
            ax_vert_1.set_title("Vertical gust response "+"t="+str(self.t_0)+"\n"+self.run_path)
            #activate grid
            ax_vert_1.grid()
            ax_vert_2.grid()
            ax_vert_3.grid()
            ax_vert_4.grid()
            ax_vert_5.grid()
            ax_vert_6.grid()
            ax_vert_7.grid()
            if args.save_path is not None:
                fig_vert.savefig(os.path.join(save_fig_path,str(T_0)+'_z.png'), bbox_inches='tight')
        if args.save_path is None:
            plt.show()


    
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
        cx_pred = pred[0:4]
        cy_pred = pred[4:8]
        cz_pred = pred[8:]
        return cx_pred,cy_pred,cz_pred
    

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
    plotter = PlotData(CONFIG_PATH,RUN_PATH,PLOT_REQUEST,FEATURES_LIST,T_0,T_MPC,DEG,DT,CUT_OFF_FREQ,LOAD_MODE,LOAD_FEATURE_PATH,LOAD_LABEL_PATH,LOAD_CHECKPOINT,MODEL_PATH,IGNORE_ROLL_MOMENT,TARGET)
    plotter.plot()
    pass
