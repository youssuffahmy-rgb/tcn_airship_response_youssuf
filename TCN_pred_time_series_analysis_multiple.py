from utils.time_series_data import Normalizer
from networks.residual_block_tcn import CausalTCN 
from geometry_msgs.msg import TransformStamped, Vector3Stamped, PoseStamped
import numpy as np
from tf.transformations import euler_from_quaternion,quaternion_from_euler,quaternion_inverse
import tf2_geometry_msgs
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch
import yaml
from utils.code_snippets import extract_keys
import pandas as pd
from scipy import signal
from scipy.interpolate import BPoly
from utils.code_snippets import print_progress_bar





CONFIG_PATH = "config/config_v3.0.yaml"
MODEL_PATH = "models/model_v3.0.pth"
RUN_PATH = "/mnt/data_3/gust_response_data/evaulation_10" #specify here the path to you training data files

EPISODE_MIN_IDX = 0
EPISODE_MAX_IDX = 30

DT_MPC = 0.1 #s time step used for internal integration in MPC
N_MPC = 15 #number of prediction steps used in the mpc
T_MPC = DT_MPC*N_MPC #prediction horizon


T_0 = 2.5



TARGET = "docking_port"


MS_STEPS = 2



class CompareData():
    def __init__(self):
        self.init_gust_status = None
        self.t_ms = None
        self.v_x_ms = None
        self.v_y_ms = None
        self.v_z_ms = None
        self.ang_x_ms = None
        self.ang_y_ms = None
        self.ang_z_ms = None
        self.t_c = None
        self.v_x_c = None
        self.v_y_c = None
        self.v_z_c = None
        self.ang_x_c = None
        self.ang_y_c = None
        self.ang_z_c = None
        self.t_true = None
        self.v_x_true = None
        self.v_y_true = None
        self.v_z_true = None
        self.ang_x_true = None
        self.ang_y_true = None
        self.ang_z_true = None
        self.obs_init = None
        return


        

class Analysis():
    def __init__(self,TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MS_STEPS):
        
        #Load parameters
        self.target = TARGET
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f) 
        self.model_path = MODEL_PATH
        self.run_path = RUN_PATH
        self.model_path = MODEL_PATH
        self.ms_steps = MS_STEPS
            

        #Read pandas data but only after observation period has passed so that predictions are just bad because not enough data had been collected
        #Calc number of timesteps required by the multi-step prediction
        # self.num_idx_in_multi_step_period = int(np.ceil((self.multi_t_mpc*self.config["dataset_info"]["dt"])))
        self.data_list = []
        for i in range(EPISODE_MIN_IDX,EPISODE_MAX_IDX):
            data = pd.read_csv(RUN_PATH+"/episode_"+str(i)+".csv")

        

            if self.target == "docking_port":
                data["blimp_lin_vx"],data["blimp_lin_vy"],data["blimp_lin_vz"] = zip(*data.apply(lambda row : self.transform_vel(row),axis=1))
                data["dp_qx"],data["dp_qy"], data["dp_qz"], data["dp_qw"],data["dp_roll"],data["dp_pitch"], data["dp_yaw"] = zip(*data.apply(lambda row : self.transform_orientation(row),axis=1))
                data["blimp_px"] = data["dp_px"]
                data["blimp_py"] = data["dp_py"]
                data["blimp_pz"] = data["dp_pz"]
                data["blimp_qx"] = data["dp_qx"]
                data["blimp_qy"] = data["dp_qy"]
                data["blimp_qz"] = data["dp_qz"]
                data["blimp_qw"] = data["dp_qw"]
                data["blimp_roll"]  = data["dp_roll"]
                data["blimp_pitch"] = data["dp_pitch"]
                data["blimp_yaw"]   = data["dp_yaw"]
            #Clean data
            data["time"] = data["time"]-data["time"].iloc[0]
            #self.data["blimp_lin_vx"] = self.data["blimp_lin_vx"]-self.data["blimp_lin_vx"][0]
            self.data_list.append(data)

        self.x_raw = self.extract_features(self.data_list[0],idx_start_extract=0)
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,False,False,self.x_raw,False)
       
        return

    

    def extract_features(self,data,idx_start_extract, return_pd = False):
        #Functions returns the features with "sequence length" many entries. The features are selected starting with time t. Either a pandas data frame is returned or a numpy array, depending on the input parameter return_pd
        t_vec = data["time"].to_numpy()
        idx_t0 = idx_start_extract
        data_clipped = data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
        if return_pd:
            x = data_clipped
        else:
            x = data_clipped[features_list].to_numpy()
        return x

    def transform_vel(self,row):
        "Function transforms the velocity from the body fixed frame in which the velocity is measured to the global coordinate frame."
        v = Vector3Stamped()
        v.vector.x = row["dp_lin_vx"]
        v.vector.y = row["dp_lin_vy"]
        v.vector.z = row["dp_lin_vz"]

        t = TransformStamped()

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
        "Function transforms the roll angle to a value range from -pi to +pi."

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
        v_c_x = np.array(len(t)*[v0[0]])
        v_c_y = np.array(len(t)*[v0[1]])
        v_c_z = np.array(len(t)*[v0[2]])
        v = np.hstack((v_c_x,v_c_y,v_c_z)).T

        ang_c_x = np.array(len(t)*[ang0[0]])
        ang_c_y = np.array(len(t)*[ang0[1]])
        ang_c_z = np.array(len(t)*[ang0[2]])
        ang = np.hstack((ang_c_x,ang_c_y,ang_c_z)).T
        return t,v,ang
    
    
        
    def extract_true_enu_values(self,data,idx_start_extract,N):

        idx_start = idx_start_extract# + self.config["dataset_info"]["sequence_length"]
        idx_stop = idx_start + int(np.rint(self.ms_steps*(self.config["dataset_info"]["sequence_length"])+1))



        t = data["time"].iloc[idx_start:idx_stop].to_numpy()


        v = np.vstack((  data["blimp_lin_vx"].iloc[idx_start:idx_stop],data["blimp_lin_vy"].iloc[idx_start:idx_stop],data["blimp_lin_vz"].iloc[idx_start:idx_stop]))
        ang = np.vstack((data["blimp_roll"].iloc[idx_start:idx_stop],  data["blimp_pitch"].iloc[idx_start:idx_stop], data["blimp_yaw"].iloc[idx_start:idx_stop]))
        return t,v,ang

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
        x_dot_filtered = signal.savgol_filter(x_dot, window_length=11, polyorder=3, mode="nearest")
        return x_dot_filtered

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

        v0 = x[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1,:]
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
    
    def generate_multi_predict(self,data,idx_start_extract): 
        try:
            x_raw = self.extract_features(data,idx_start_extract=idx_start_extract-self.config["dataset_info"]["sequence_length"],return_pd=True )
        except:
            # if not status:
                return [],[],[],[],False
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
        

        return t_return,v_return,ang_return,x_raw_return

    def calculate_raw_prediction(self,x_raw):
        self.prediction_generator.x_raw = x_raw
        pred = np.transpose(self.prediction_generator.generate_prediction())
        v = pred[:,:3].T
        ang = pred[:,3:].T
        
        #swap x,y angles
        ang = ang[[1,0,2],:]

        return v,ang
    


    def create_analysis_sample_set_from_multiple_episodes(self):
        #Initialize error arrays
        rolling_mse_ms_v_list = []
        rolling_mse_c_v_list = []
        rolling_mse_ms_ang_list = []
        rolling_mse_c_ang_list = []
        
        # print_progress_bar(0,len(self.data_list))
        for i in range(len(self.data_list)):
            self.x_raw = self.extract_features(self.data_list[i],idx_start_extract=0)
            #Create sample list for data set under investigation
            self.sample_set = 0*[CompareData()]
            self.create_analysis_sample_set(self.data_list[i])
            #Calculate the different errors for the sample set


            rolling_mse_ms_v,rolling_mse_c_v,rolling_mse_ms_ang,rolling_mse_c_ang = self.calculate_rolling_mean_squared_error(self.data_list[i])

            rolling_mse_ms_v_list.append(rolling_mse_ms_v)
            rolling_mse_c_v_list.append(rolling_mse_c_v)
            rolling_mse_ms_ang_list.append(rolling_mse_ms_ang)
            rolling_mse_c_ang_list.append(rolling_mse_c_ang)





            print_progress_bar(i,len(self.data_list))
        print_progress_bar(len(self.data_list),len(self.data_list))
        print("---")
        print("Results for",RUN_PATH)
        print("Mean values over",EPISODE_MAX_IDX-EPISODE_MIN_IDX,"episodes.")
        rolling_mse_ms_v_mean   = np.mean(np.array(rolling_mse_ms_v_list),axis=0)
        rolling_mse_c_v_mean    = np.mean(np.array(rolling_mse_c_v_list),axis=0)
        rolling_mse_ms_ang_mean = np.mean(np.array(rolling_mse_ms_ang_list),axis=0)
        rolling_mse_c_ang_mean  = np.mean(np.array(rolling_mse_c_ang_list),axis=0)

        print("Avg. RoMSE. TCN vel         Avg. RoMSE Const vel         Error improvement     ")
        print("------------------------------------------------------------------------------------")
        print(np.rint(rolling_mse_ms_v_mean[0]*10**4), "           ",np.rint(rolling_mse_c_v_mean[0]*10**4),"                ",np.rint(100*(rolling_mse_ms_v_mean[0]-rolling_mse_c_v_mean[0])/rolling_mse_c_v_mean[0]))
        print(np.rint(rolling_mse_ms_v_mean[1]*10**4), "           ",np.rint(rolling_mse_c_v_mean[1]*10**4),"                ",np.rint(100*(rolling_mse_ms_v_mean[1]-rolling_mse_c_v_mean[1])/rolling_mse_c_v_mean[1]))
        print(np.rint(rolling_mse_ms_v_mean[2]*10**4), "           ",np.rint(rolling_mse_c_v_mean[2]*10**4),"                ",np.rint(100*(rolling_mse_ms_v_mean[2]-rolling_mse_c_v_mean[2])/rolling_mse_c_v_mean[2]))

        # print("rolling_mse_ms_v_mean",rolling_mse_ms_v_mean)
        # print("rolling_mse_c_v_mean",rolling_mse_c_v_mean)
        # print("rolling_mse_ms_ang_mean",rolling_mse_ms_ang_mean)
        # print("rolling_mse_c_ang_mean",rolling_mse_c_ang_mean)





    def create_analysis_sample_set(self,data):
        N_ground_truth_data = int(len(data["time"].to_numpy()))
        idx_start_extract =       np.arange(self.config["dataset_info"]["sequence_length"],N_ground_truth_data - self.ms_steps*self.config["dataset_info"]["sequence_length"],1)
        t_start_extract = DT_MPC * idx_start_extract
        for i in range(len(idx_start_extract)):

            # print("i = ",i)
            sample_set_tmp = CompareData()
            #Store gust status at the beginning of the (multi-step) prediction horizon
            sample_set_tmp.init_gust_status = data["gust_status"].iloc[idx_start_extract[i]]
            #Extract features and generate multistep prediction
            t_ms,v_ms,ang_ms,x_raw_init = self.generate_multi_predict(data, idx_start_extract=idx_start_extract[i])
            
            #Extract true data
            t_true,v_true,ang_true = self.extract_true_enu_values(data,idx_start_extract[i],N_MPC)
            #Extract const model data

            v = np.vstack((data["blimp_lin_vx"].iloc[idx_start_extract[i]],data["blimp_lin_vy"].iloc[idx_start_extract[i]],data["blimp_lin_vz"].iloc[idx_start_extract[i]]))
            ang = np.vstack((data["blimp_roll"].iloc[idx_start_extract[i]], data["blimp_pitch"].iloc[idx_start_extract[i]],data["blimp_yaw"].iloc[idx_start_extract[i]]))

            t_c,v_c,ang_c = self.predict_const(t_start_extract[i],v,ang)
 


            sample_set_tmp.t_true = t_true
            sample_set_tmp.v_x_true =   v_true[0,:]
            sample_set_tmp.v_y_true =   v_true[1,:]
            sample_set_tmp.v_z_true =   v_true[2,:]
            sample_set_tmp.ang_x_true = ang_true[0,:]
            sample_set_tmp.ang_y_true = ang_true[1,:]
            sample_set_tmp.ang_z_true = ang_true[2,:]
            sample_set_tmp.t_ms = t_ms
            sample_set_tmp.v_x_ms = v_ms[0,:]
            sample_set_tmp.v_y_ms = v_ms[1,:]
            sample_set_tmp.v_z_ms = v_ms[2,:]
            #Consider swapped angles
            sample_set_tmp.ang_x_ms = ang_ms[1,:]
            sample_set_tmp.ang_y_ms = ang_ms[0,:]
            sample_set_tmp.ang_z_ms = ang_ms[2,:]
            sample_set_tmp.t_c = t_c
            sample_set_tmp.v_x_c = v_c[0,:]
            sample_set_tmp.v_y_c = v_c[1,:]
            sample_set_tmp.v_z_c = v_c[2,:]
            sample_set_tmp.ang_x_c = ang_c[0,:]
            sample_set_tmp.ang_y_c = ang_c[1,:]
            sample_set_tmp.ang_z_c = ang_c[2,:]
            sample_set_tmp.obs_init = x_raw_init
            self.sample_set.append(sample_set_tmp)


    def plot_sample(self,sample_idx,motion_key = None):
        print("plotting sample",sample_idx)
        s = self.sample_set[sample_idx]
        t_obs = s.obs_init["time"].to_numpy()
        if motion_key == "x":
            fig,(ax_1,ax_2) = plt.subplots(2,1)
            ax_1.plot(t_obs, s.obs_init["blimp_lin_vx"].to_numpy(), label = "obs.")
            ax_1.plot(s.t_ms,s.v_x_ms,color = "blue",label ="NN vel.")
            ax_1.plot(s.t_c,s.v_x_c,color = "red",label ="const vel. ")
            ax_1.plot(s.t_true,s.v_x_true,color = "cyan",label ="true")
            ax_1.set_ylabel("vx [m/s]")
            ax_1.grid()
            ax_1.set_title("Comparsion longitudinal"+"\nNumber of multi steps: "+str(self.ms_steps)+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
            ax_1.legend()

            ax_2.plot(t_obs, s.obs_init["blimp_roll"].to_numpy(), label = "obs.")
            ax_2.plot(s.t_ms,s.ang_x_ms,color = "blue",label ="NN vel.")
            ax_2.plot(s.t_c,s.ang_x_c,color = "red",label ="const vel. ")
            ax_2.plot(s.t_true,s.ang_x_true,color = "cyan",label ="true")
            ax_2.set_ylabel("pitch [rad]")
            ax_2.grid()
            plt.show()
        if motion_key == "y":
            fig,(ax_1,ax_2) = plt.subplots(2,1)
            ax_1.plot(t_obs, s.obs_init["blimp_lin_vy"].to_numpy(), label = "obs.")
            ax_1.plot(s.t_ms,s.v_y_ms,color = "blue",label ="NN vel.")
            ax_1.plot(s.t_c,s.v_y_c,color = "red",label ="const vel. ")
            ax_1.plot(s.t_true,s.v_y_true,color = "cyan",label ="true")
            ax_1.set_ylabel("vy [m/s]")
            ax_1.grid()
            ax_1.set_title("Comparsion lateral"+"\nNumber of multi steps: "+str(self.ms_steps)+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
            ax_1.legend()

            ax_2.plot(t_obs, s.obs_init["blimp_pitch"].to_numpy(), label = "obs.")
            ax_2.plot(s.t_ms,s.ang_y_ms,color = "blue",label ="NN vel.")
            ax_2.plot(s.t_c,s.ang_y_c,color = "red",label ="const vel. ")
            ax_2.plot(s.t_true,s.ang_y_true,color = "cyan",label ="true")
            ax_2.set_ylabel("roll [rad]")
            ax_2.grid()
            plt.show()
        if motion_key == "z":
            fig,(ax_1,ax_2) = plt.subplots(2,1)
            ax_1.plot(t_obs, s.obs_init["blimp_lin_vz"].to_numpy(), label = "obs.")
            ax_1.plot(s.t_ms,s.v_z_ms,color = "blue",label ="NN vel.")
            ax_1.plot(s.t_c,s.v_z_c,color = "red",label ="const vel. ")
            ax_1.plot(s.t_true,s.v_z_true,color = "cyan",label ="true")
            ax_1.set_ylabel("vz [m/s]")
            ax_1.grid()
            ax_1.set_title("Comparsion vertical"+"\nNumber of multi steps: "+str(self.ms_steps)+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
            ax_1.legend()

            ax_2.plot(t_obs, s.obs_init["blimp_yaw"].to_numpy(), label = "obs.")
            ax_2.plot(s.t_ms,s.ang_z_ms,color = "blue",label ="NN vel.")
            ax_2.plot(s.t_c,s.ang_z_c,color = "red",label ="const vel. ")
            ax_2.plot(s.t_true,s.ang_z_true,color = "cyan",label ="true")
            ax_2.set_ylabel("yaw [rad]")
            ax_2.grid()
            plt.show()


    def calc_mse_of_sample(self,sample_idx):
        s = self.sample_set[sample_idx]         
        mse_err_ms_v_x =   np.mean((s.v_x_ms[:N_MPC]-s.v_x_true[:N_MPC]) ** 2) 
        mse_err_c_v_x =    np.mean((s.v_x_c[:N_MPC]-s.v_x_true[:N_MPC]) ** 2) 
        mse_err_ms_ang_x = np.mean((s.ang_x_ms[:N_MPC]-s.ang_x_true[:N_MPC]) ** 2) 
        mse_err_c_ang_x =  np.mean((s.ang_x_c[:N_MPC]-s.ang_x_true[:N_MPC]) ** 2) 
        mse_err_ms_v_y =   np.mean((s.v_y_ms[:N_MPC]-s.v_y_true[:N_MPC]) ** 2) 
        mse_err_c_v_y =    np.mean((s.v_y_c[:N_MPC]-s.v_y_true[:N_MPC]) ** 2) 
        mse_err_ms_ang_y = np.mean((s.ang_y_ms[:N_MPC]-s.ang_y_true[:N_MPC]) ** 2) 
        mse_err_c_ang_y =  np.mean((s.ang_y_c[:N_MPC]-s.ang_y_true[:N_MPC]) ** 2) 
        mse_err_ms_v_z =   np.mean((s.v_z_ms[:N_MPC]-s.v_z_true[:N_MPC]) ** 2) 
        mse_err_c_v_z =    np.mean((s.v_z_c[:N_MPC]-s.v_z_true[:N_MPC]) ** 2) 
        mse_err_ms_ang_z = np.mean((s.ang_z_ms[:N_MPC]-s.ang_z_true[:N_MPC]) ** 2) 
        mse_err_c_ang_z =  np.mean((s.ang_z_c[:N_MPC]-s.ang_z_true[:N_MPC]) ** 2) 

        mse_err_ms_v =     np.array([mse_err_ms_v_x,mse_err_ms_v_y,mse_err_ms_v_z])
        mse_err_c_v =      np.array([mse_err_c_v_x,mse_err_c_v_y,mse_err_c_v_z])
        mse_err_ms_ang =   np.array([mse_err_ms_ang_x,mse_err_ms_ang_y,mse_err_ms_ang_z])
        mse_err_c_ang =    np.array([mse_err_c_ang_x,mse_err_c_ang_y,mse_err_c_ang_z])

        return mse_err_ms_v,mse_err_c_v,mse_err_ms_ang,mse_err_c_ang
    
    def calc_mean_squared_errors_of_sample_set(self):
        t = []
        e_ms_v = []
        e_c_v = []
        e_ms_ang = []
        e_c_ang = []
        for i in range(len(self.sample_set)):
            s = self.sample_set[i] 
            t.append(s.t_c[0])
            err_ms_v,err_c_v,err_ms_ang,err_c_ang = self.calc_mse_of_sample(i)
            #Add vector to list
            e_ms_v.append(err_ms_v)
            e_c_v.append(err_c_v)
            e_ms_ang.append(err_ms_ang)
            e_c_ang.append(err_c_ang)

        return np.array(t),np.array(e_ms_v),np.array(e_c_v), np.array(e_ms_ang),np.array(e_c_ang)

    def calculate_rolling_mean_squared_error(self,data):
        T = len(data["time"].to_numpy()) 
        K = self.config["dataset_info"]["sequence_length"]

        W = T - K - N_MPC

        t,mse_err_ms_v,mse_err_c_v,mse_err_ms_ang,mse_err_c_ang = self.calc_mean_squared_errors_of_sample_set()



        rolling_mse_ms_v = (1/(W))*np.sum(mse_err_ms_v,axis=0)
        rolling_mse_c_v = (1/(W))*np.sum(mse_err_c_v,axis=0)
        rolling_mse_ms_ang = (1/(W))*np.sum(mse_err_ms_ang,axis=0)
        rolling_mse_c_ang = (1/(W))*np.sum(mse_err_c_ang,axis=0)

        return rolling_mse_ms_v,rolling_mse_c_v,rolling_mse_ms_ang,rolling_mse_c_ang


        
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

    def __getitem__(self, idx):
        # Load and process feature (x)
        x = self.x_raw
        if not len(x) == self.config["dataset_info"]["sequence_length"]:
            print(f"File {idx}.csv has a feature length of",len(x), "instead of the required number of entries",self.config["dataset_info"]["sequence_length"])
        if self.x_transform:
            try:
                for t in self.x_transform:  # Multiple transform functions
                    x = t(x)
            except TypeError:  # Only one transform function
                x = self.x_transform(x)
        return x


if __name__ == '__main__':
    analysis = Analysis(TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MS_STEPS)
    analysis.create_analysis_sample_set_from_multiple_episodes()

    # Plot one sample per episode for visual inspection (motion_key: "x", "y", or "z")
    PLOT_EPISODE_IDX = 0   # which episode to visualise
    PLOT_SAMPLE_IDX  = 50  # which prediction window within that episode
    PLOT_AXIS        = "x" # "x" = longitudinal, "y" = lateral, "z" = vertical
    analysis.x_raw = analysis.extract_features(analysis.data_list[PLOT_EPISODE_IDX], idx_start_extract=0)
    analysis.create_analysis_sample_set(analysis.data_list[PLOT_EPISODE_IDX])
    analysis.plot_sample(PLOT_SAMPLE_IDX, motion_key=PLOT_AXIS)
    plt.show()

