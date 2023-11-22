from utils.data import Normalizer
from networks.tcn import TCN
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



create_compare_data_dt = 0.2
# CONFIG_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/config/config_v0.13.yaml"
# MODEL_PATH = "/home/pgoldschmid/src/tcn-updrafts-estimator/models/model_v0.13.pth"
MODEL_PATH =   "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/models/model_v2.13.pth"
CONFIG_PATH =  "/home/pgoldschmid/src/multiple_tcn/tcn_2/tcn/config/config_v2.13.yaml"
LOAD_CHECKPOINT = False
RUN_PATH = "/home/pgoldschmid/src/gust_analysis_sample_generation/data/run_10/episode_440.csv"

MPC_FREQ = 5 #hz
DT_MPC = 0.2 #s time step used for internal integration in MPC
N_MPC = 15 #number of prediction steps used in the mpc
T_MPC = DT_MPC*N_MPC

MULTI_T_MPC = 3*T_MPC #s
MULTI_DT = T_MPC #s

TARGET = "docking_port"




class CompareData():
    def __init__(self):
        self.init_gust_status = None
        self.t_ms = None
        self.v_ms = None
        self.ang_ms = None
        self.t_c = None
        self.v_c = None
        self.ang_c = None
        self.t_true = None
        self.v_true = None
        self.ang_true = None
        return


        

class Analysis():
    def __init__(self,TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MPC_FREQ,DT_MPC,N_MPC,MULTI_T_MPC,MULTI_DT):
        
        #Load parameters
        self.target = TARGET
        with open(CONFIG_PATH) as f:
            self.config = yaml.safe_load(f) 
        self.model_path = MODEL_PATH
        self.mpc_freq = MPC_FREQ
        self.dt_mpc = DT_MPC
        self.n_mpc = N_MPC
        self.t_mpc = self.dt_mpc*self.n_mpc
        self.multi_t_mpc = MULTI_T_MPC
        self.multi_dt = MULTI_DT
        self.motion_dir = self.get_motion_direction()
        if self.motion_dir == "x": self.angle_name = "pitch"
        elif self.motion_dir == "y": self.angle_name = "roll"
        elif self.motion_dir == "z": self.angle_name = "yaw"
        else: raise KeyError("Direction of Motion could not be detected")
        print("Detected direction of motion:",self.motion_dir)
            

        #Read pandas data but only after observation period has passed so that predictions are just bad because not enough data had been collected
        #Calc number of timesteps required by the multi-step prediction
        self.num_idx_in_multi_step_period = int(np.ceil((self.multi_t_mpc*self.config["dataset_info"]["dt"])))
        self.data = pd.read_csv(RUN_PATH)

        #Clean data
        self.data["time"] = self.data["time"]-self.data["time"].iloc[0]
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
        self.x_raw = self.extract_features(t=0)
        self.prediction_generator = PredictionGenerator(CONFIG_PATH,MODEL_PATH,False,False,self.x_raw,LOAD_CHECKPOINT)
       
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
    


    def extract_features(self,t=0):
        t_vec = self.data["time"].to_numpy()
        idx_t0 = np.argmax(t_vec>=t)
        data_clipped = self.data.iloc[idx_t0:idx_t0+self.config["dataset_info"]["sequence_length"]]
        features_list = extract_keys(self.config["normalization"]["training_data_range"])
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
        # t = t0+self.config["dataset_info"]["sequence_length"]*self.config["dataset_info"]["dt"] +np.arange(0,np.rint(self.multi_t_mpc*(1/self.config["dataset_info"]["dt"])))*self.config["dataset_info"]["dt"]
        t = t0+np.arange(0,np.rint(self.multi_t_mpc*(1/self.config["dataset_info"]["dt"])))*self.config["dataset_info"]["dt"]
        v = np.array(len(t)*[v0])
        ang = np.array(len(t)*[ang0])
        return t,v,ang
    

    
    def extract_true_enu_values(self,idx_start_extract):
        freq_log = int(np.rint(1/self.config["dataset_info"]["dt"]))

        idx_start = idx_start_extract# + self.config["dataset_info"]["sequence_length"]
        idx_stop = idx_start + int(np.rint(self.multi_t_mpc*freq_log))
        # print("len(self.data)",len(self.data),"idx_stop",idx_stop)

        t = self.data["time"].iloc[idx_start:idx_stop]
        if self.motion_dir == "x":
            ang = self.data["blimp_pitch"].iloc[idx_start:idx_stop]
            v = self.data["blimp_lin_vx"].iloc[idx_start:idx_stop]
        if  self.motion_dir == "y":
            ang = self.data["blimp_roll"].iloc[idx_start:idx_stop]
            v = self.data["blimp_lin_vy"].iloc[idx_start:idx_stop]
        if  self.motion_dir == "z":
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
        discard_idx = int(np.ceil((self.config["dataset_info"]["sequence_length"])/idx_stride))
        idx_start_extract = np.arange(0,len(t),idx_stride)[discard_idx:-discard_idx]
        t_start_extract = t[idx_start_extract]
        return t_start_extract,idx_start_extract
    

    def generate_multi_predict(self,t):   
        assert self.multi_dt <= self.t_mpc, "Choose smaller value for MULTI_DT (MULTI_DT < T_MPC)"
        
        #Copy data
        #Calculate number of discrete steps used to generate new observation values
        n_idx = int(np.ceil(self.multi_dt/self.config["dataset_info"]["dt"]))
        #Calculate number of required prediction cycles
        n_predict = int(np.rint(self.multi_t_mpc/(self.multi_dt)))
        #Calculate prediction time vector
        t_pred = np.arange(n_idx)*self.config["dataset_info"]["dt"]
        #Init variables
        t_vec = self.data["time"].to_numpy()
        idx_mpc_t0 = np.argmax(t_vec>=t) #+ self.config["dataset_info"]["sequence_length"]
        t_return = np.array([self.data["time"][idx_mpc_t0]])
        x_raw = self.extract_features(t-self.config["dataset_info"]["sequence_length"]*self.config["dataset_info"]["dt"])
        v_return = np.array([x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_lin_v"+self.motion_dir)]])
        ang_return = np.array([x_raw[-1,get_feature_idx(self.config["normalization"]["training_data_range"],"blimp_"+self.angle_name)]])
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
        return t_return[1:],v_return[1:],ang_return[1:]
    
    def evaluate_polynomial(self,c,x,y0):
        return c[0]*x**3 +c[1]*x**2 + c[2]*x + y0
    
    def create_analysis_sample_set(self):
        t_start_extract,idx_start_extract = self.calc_sample_init_t()
        self.sample_set = 0*[CompareData()]
        for i in range(len(idx_start_extract)):
            sample_set_tmp = CompareData()
            #Store gust status at the beginning of the (multi-step) prediction horizon
            sample_set_tmp.init_gust_status = self.data["gust_status"].iloc[idx_start_extract[i]]
            #Extract features and generate multistep prediction
            t_ms,v_ms,ang_ms = self.generate_multi_predict(t_start_extract[i])
            #Extract true data
            t_true,v_true,ang_true = self.extract_true_enu_values(idx_start_extract[i])
            #Extract const model data
            t_c,v_c,ang_c = self.predict_const(t_start_extract[i],self.data["blimp_lin_v"+self.motion_dir].iloc[idx_start_extract[i]],self.data["blimp_"+self.angle_name].iloc[idx_start_extract[i]])
            #Store extracted data
            sample_set_tmp.t_true = t_true
            sample_set_tmp.v_true = v_true
            sample_set_tmp.ang_true = ang_true
            sample_set_tmp.t_ms = t_ms
            sample_set_tmp.v_ms = v_ms
            sample_set_tmp.ang_ms = ang_ms
            sample_set_tmp.t_c = t_c
            sample_set_tmp.v_c = v_c
            sample_set_tmp.ang_c = ang_c
            self.sample_set.append(sample_set_tmp)
            # print("len(sample_set.t_true) =",len(sample_set_tmp.t_true))
            # print("len(sample_set.t_ms) =",len(sample_set_tmp.t_ms))
            # print("len(sample_set.t_c) =",len(sample_set_tmp.t_c))
            # print("----")
        return
    
    def plot_sample(self,sample_idx):
        s = self.sample_set[sample_idx]
    
        fig,(ax_1,ax_2) = plt.subplots(2,1)
        ax_1.plot(s.t_ms,s.v_ms,color = "blue",label ="NN vel.")
        ax_1.plot(s.t_c,s.v_c,color = "red",label ="const vel. ")
        ax_1.plot(s.t_true,s.v_true,color = "cyan",label ="true")
        ax_1.set_ylabel("v"+self.motion_dir+" [m/s]")
        ax_1.grid()
        ax_1.set_title("Comparsion"+"\n"+RUN_PATH+"\nSample ID "+str(sample_idx))
        ax_1.legend()

        ax_2.plot(s.t_ms,s.ang_ms,color = "blue",label ="NN vel.")
        ax_2.plot(s.t_c,s.ang_c,color = "red",label ="const vel. ")
        ax_2.plot(s.t_true,s.ang_true,color = "cyan",label ="true")
        ax_2.set_ylabel(self.angle_name+" [rad]")
        ax_2.grid()
        plt.show()    

    def calc_sample_errors(self,sample_idx):
        s = self.sample_set[sample_idx] 

        err_ms_v = np.mean(np.abs(s.v_ms-s.v_true))
        err_c_v = np.mean(np.abs(s.v_c-s.v_true))

        err_ms_ang = np.mean(np.abs(s.ang_ms-s.ang_true))
        err_c_ang = np.mean(np.abs(s.ang_c-s.ang_true))
        
        return err_ms_v,err_c_v,err_ms_ang,err_c_ang

   
    
    def calc_errors_over_time(self):
        t = []
        e_ms_v = []
        e_c_v = []
        e_ms_ang = []
        e_c_ang = []
        for i in range(len(self.sample_set)):
            s = self.sample_set[i] 
            t.append(s.t_c[0])
            err_ms_v,err_c_v,err_ms_ang,err_c_ang = self.calc_sample_errors(i)
            e_ms_v.append(err_ms_v)
            e_c_v.append(err_c_v)
            e_ms_ang.append(err_ms_ang)
            e_c_ang.append(err_c_ang)
        return np.array(t),np.array(e_ms_v),np.array(e_c_v), np.array(e_ms_ang),np.array(e_c_ang)
    
    def plot_errors_over_time(self):
        t,e_ms_v,e_c_v,e_ms_ang,e_c_ang = self.calc_errors_over_time()
        fig,(ax_0,ax_1,ax_2) = plt.subplots(3,1)

        gust_status = [item.init_gust_status for item in self.sample_set]
        ax_0.plot(t,gust_status)
        ax_1.plot(t,e_ms_v,label="NN vel.",color="blue")
        ax_1.plot(t,e_c_v,label="const vel.",color="red")
        ax_1.legend()
        ax_2.plot(t,e_ms_ang,label="NN",color="blue")
        ax_2.plot(t,e_c_ang,label="const",color="red")
        ax_0.set_title("Mean absolute error per logged timestep in prediction horizon\nstarting at different times for NN vel. model and const vel. model")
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
    analysis = Analysis(TARGET,CONFIG_PATH,MODEL_PATH,RUN_PATH,MPC_FREQ,DT_MPC,N_MPC,MULTI_T_MPC,MULTI_DT)
    analysis.create_analysis_sample_set()
    # analysis.calc_sample_errors(15)
    # analysis.plot_sample(17)
    # analysis.calc_overall_error(FRAME_ID)
    analysis.plot_errors_over_time()





