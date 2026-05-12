#!/usr/bin/env python3
"""
Generates an animated GIF showing the TCN prediction window sliding through an episode.
Run from: /root/src/multi_rotor_airship_docking/tcn_airship_response/

Output: tcn_prediction.gif  (in the current directory)
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
import torch
import os
import warnings
from PIL import Image
from scipy import signal
from scipy.interpolate import BPoly
from tf.transformations import euler_from_quaternion, quaternion_inverse
from geometry_msgs.msg import TransformStamped, Vector3Stamped
import tf2_geometry_msgs
from torch.utils.data import Dataset, DataLoader
from utils.time_series_data import Normalizer
from networks.residual_block_tcn import CausalTCN

warnings.filterwarnings('ignore')

# ── Settings ───────────────────────────────────────────────────────────────────
CONFIG_PATH  = "config/config_v3.0.yaml"
MODEL_PATH   = "models/model_v3.0.pth"
EPISODE_DIR = "/mnt/data_3/gust_response_data/evaulation_10"  # folder with episode_N.csv files
EPISODE_IDX  = 29                                                # which episode to animate
OUTPUT_GIF   = "tcn_prediction.gif"

MS_STEPS     = 2    # recursive prediction steps
FRAME_STEP   = 5    # data rows between frames (increase to reduce GIF size)
FPS          = 5    # GIF playback speed (200 ms/frame, matches original TCN.gif)
# ──────────────────────────────────────────────────────────────────────────────


# ── Load config ────────────────────────────────────────────────────────────────
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)
SEQ_LEN = config["dataset_info"]["sequence_length"]
DT      = config["dataset_info"]["dt"]


# ── Load and preprocess episode ────────────────────────────────────────────────
def transform_vel(row):
    v = Vector3Stamped()
    v.vector.x, v.vector.y, v.vector.z = row["dp_lin_vx"], row["dp_lin_vy"], row["dp_lin_vz"]
    t = TransformStamped()
    t.transform.translation.x = t.transform.translation.y = t.transform.translation.z = 0
    q = quaternion_inverse([row["dp_transform_qx"], row["dp_transform_qy"],
                            row["dp_transform_qz"], row["dp_transform_qw"]])
    t.transform.rotation.x, t.transform.rotation.y = q[0], q[1]
    t.transform.rotation.z, t.transform.rotation.w = q[2], q[3]
    vt = tf2_geometry_msgs.do_transform_vector3(v, t)
    return vt.vector.x, vt.vector.y, vt.vector.z

data = pd.read_csv(os.path.join(EPISODE_DIR, f"episode_{EPISODE_IDX}.csv"))
data["blimp_lin_vx"], data["blimp_lin_vy"], data["blimp_lin_vz"] = \
    zip(*data.apply(transform_vel, axis=1))
# blimp_roll/pitch/yaw are already correctly transformed in the CSV
# (dp_roll stores raw ≈±π; blimp_roll stores the compensated small-angle value)
data["time"] = data["time"] - data["time"].iloc[0]

t_all   = data["time"].to_numpy()
vx_all  = data["blimp_lin_vx"].to_numpy()
vy_all  = data["blimp_lin_vy"].to_numpy()
vz_all  = data["blimp_lin_vz"].to_numpy()
gx_all  = data["cur_gust_vel_x"].to_numpy()
gy_all  = data["cur_gust_vel_y"].to_numpy()
gz_all  = data["cur_gust_vel_z"].to_numpy()
status_all = data["gust_status"].to_numpy()


# ── Load TCN model ─────────────────────────────────────────────────────────────
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model  = CausalTCN(config).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model.eval()
normalizer = Normalizer(config)

features = ["blimp_lin_vx", "blimp_pitch", "blimp_lin_vy",
            "blimp_roll",   "blimp_lin_vz", "blimp_yaw"]

def predict(x_raw_np):
    """Run one forward pass and return (v [3,SEQ_LEN], ang [3,SEQ_LEN])."""
    x = normalizer.normalize_x(x_raw_np)
    x = torch.tensor(x.T, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x).cpu().numpy().squeeze()
    pred = normalizer.unnormalize_y(pred)  # shape: (6, SEQ_LEN)
    v   = pred[:3, :].copy()
    ang = pred[3:, :][[1, 0, 2], :].copy()   # swap pitch/roll to match convention
    return v, ang

def smooth(arr):
    return signal.savgol_filter(arr, window_length=11, polyorder=3, mode="nearest")

def corrected_pred(v, ang, x_pd):
    t_feat = x_pd["time"].to_numpy()
    t      = np.arange(v.shape[1]) * DT

    def _diff(th, x):
        d = np.zeros_like(x)
        h = np.mean(np.diff(th))
        for i in range(2, x.shape[1]-2):
            d[:, i] = (-x[:, i+2] + 8*x[:, i+1] - 8*x[:, i-1] + x[:, i-2]) / (12*h)
        return signal.savgol_filter(d, 11, 3, mode="nearest")

    vdf   = _diff(t_feat, x_pd[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy().T)
    adf   = _diff(t_feat, x_pd[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy().T)
    vd    = _diff(t, v)
    ad    = _diff(t, ang)

    n = 15
    tf = np.arange(n) * DT
    v0  = x_pd[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1]
    a0  = x_pd[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy()[-1]

    for axis in range(3):
        # Use zero initial slope to match original: calc_diff leaves boundary timesteps as 0,
        # so the original's accidental vdot0 indexing effectively gives ~0 initial derivative.
        bp_v   = BPoly.from_derivatives([0, tf[-1]], [[v0[axis], 0.0], [v[axis,n], vd[axis,n]]])
        bp_ang = BPoly.from_derivatives([0, tf[-1]], [[a0[axis], 0.0], [ang[axis,n], ad[axis,n]]])
        v[axis, :n]   = bp_v(tf)
        ang[axis, :n] = bp_ang(tf)

    return t + t_feat[-1], v, ang

def multi_predict(idx_start):
    x_pd = data.iloc[idx_start - SEQ_LEN : idx_start][features + ["time"]].copy()
    x_pd_loop = pd.DataFrame({
        "time": x_pd["time"].to_numpy(),
        "blimp_lin_vx": x_pd["blimp_lin_vx"].to_numpy(),
        "blimp_pitch":  x_pd["blimp_pitch"].to_numpy(),
        "blimp_lin_vy": x_pd["blimp_lin_vy"].to_numpy(),
        "blimp_roll":   x_pd["blimp_roll"].to_numpy(),
        "blimp_lin_vz": x_pd["blimp_lin_vz"].to_numpy(),
        "blimp_yaw":    x_pd["blimp_yaw"].to_numpy(),
    })
    t_ret = np.array([x_pd_loop["time"].to_numpy()[-1]])
    v_ret = np.array([x_pd_loop[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1]]).T
    t_ret = np.hstack([t_ret, np.zeros(SEQ_LEN)])
    v_ret = np.hstack([v_ret, np.zeros((3, SEQ_LEN))])

    for i in range(MS_STEPS):
        v_r, ang_r = predict(x_pd_loop.drop("time", axis=1).to_numpy())
        v_s, ang_s = smooth(v_r), smooth(ang_r)
        t_p, v_c, ang_c = corrected_pred(v_s, ang_s, x_pd_loop)
        x_pd_loop = pd.DataFrame({
            "time": t_p, "blimp_lin_vx": v_c[0], "blimp_pitch": ang_c[0],
            "blimp_lin_vy": v_c[1], "blimp_roll": ang_c[1],
            "blimp_lin_vz": v_c[2], "blimp_yaw": ang_c[2],
        })
        if i == 0:
            t_ret[1:] = t_p
            v_ret[:, 1:] = v_c
        else:
            t_ret = np.hstack([t_ret, t_p])
            v_ret = np.hstack([v_ret, v_c])

    return t_ret, v_ret, x_pd


# ── Frame generation ───────────────────────────────────────────────────────────
frames_dir = "/tmp/tcn_gif_frames"
os.makedirs(frames_dir, exist_ok=True)

# Only generate frames from after the first observation window to end of episode
frame_indices = range(SEQ_LEN, len(data) - MS_STEPS * SEQ_LEN + 1, FRAME_STEP)
print(f"Generating {len(frame_indices)} frames...")

for fi, idx in enumerate(frame_indices):
    try:
        t_pred, v_pred, x_obs = multi_predict(idx)
    except Exception as e:
        if fi == 0:
            raise RuntimeError(f"First frame failed — aborting so you can see the error: {e}") from e
        print(f"  [skip] frame {fi}: {e}")
        continue

    t_obs     = x_obs["time"].to_numpy()
    obs_start = t_obs[0]
    obs_end   = t_obs[-1]
    pred1_end = t_pred[SEQ_LEN]   # end of first TCN step
    pred2_end = t_pred[-1]        # end of recursive (second) step

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))

    # --- Top panel: wind gust (full episode, fixed axis) ---
    ax1.plot(t_all, gx_all, color="blue",   label=r"Wind gust $v_x$")
    ax1.plot(t_all, gy_all, color="red",    label=r"Wind gust $v_y$")
    ax1.plot(t_all, gz_all, color="orange", label=r"Wind gust $v_z$")
    ax1.set_ylabel("Wind gust velocity \n[m/s]")
    ax1.set_title("Wind Gust")
    ax1.legend(ncol=1, loc="upper right")
    ax1.grid(True)
    ax1.set_xlim(t_all[0], t_all[-1])

    # --- Bottom panel: true vs predicted velocity (full episode, fixed axis) ---
    ax2.plot(t_all, vx_all, color="blue",   linestyle="dotted", lw=2, label=r"True $v_x$")
    ax2.plot(t_all, vy_all, color="red",    linestyle="dotted", lw=2, label=r"True $v_y$")
    ax2.plot(t_all, vz_all, color="orange", linestyle="dotted", lw=2, label=r"True $v_z$")

    # White overlay hides true data inside the first prediction window
    mask = (t_all >= obs_end) & (t_all <= pred1_end)
    if mask.any():
        ax2.plot(t_all[mask], vx_all[mask], color="white")
        ax2.plot(t_all[mask], vy_all[mask], color="white")
        ax2.plot(t_all[mask], vz_all[mask], color="white")

    ax2.plot(t_pred, v_pred[0], color="darkblue",   lw=2, label=r"TCN $v_x$")
    ax2.plot(t_pred, v_pred[1], color="darkred",    lw=2, label=r"TCN $v_y$")
    ax2.plot(t_pred, v_pred[2], color="darkorange", lw=2, label=r"TCN $v_z$")

    # Three shading regions matching plot_combined()
    ax2.axvspan(obs_start, obs_end,   alpha=0.5, color="yellow", label="Observation")
    ax2.axvspan(obs_end,   pred1_end, alpha=0.4, color="indigo", label="Prediction period")
    ax2.axvspan(pred1_end, pred2_end, alpha=0.2, color="indigo", label="Recursive prediction")

    ax2.set_ylabel("Blimp velocity \n[m/s]")
    ax2.set_xlabel("t [s]")
    ax2.set_title("Predicted Effect of the Wind Gust on the Blimp")
    ax2.legend(ncol=3, loc="lower right")
    ax2.grid(True)
    ax2.set_xlim(t_all[0], t_all[-1])

    plt.tight_layout()
    plt.savefig(f"{frames_dir}/frame_{fi:04d}.png", dpi=80)
    plt.close(fig)

    if fi % 20 == 0:
        print(f"  frame {fi}/{len(frame_indices)}")

# ── Combine into GIF ───────────────────────────────────────────────────────────
print("Combining frames into GIF...")
frame_files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
if not frame_files:
    raise RuntimeError(f"No frames were saved to {frames_dir}. Check errors above.")
imgs = [Image.open(os.path.join(frames_dir, f)) for f in frame_files]
print(f"  {len(imgs)} frames found.")

duration_ms = int(1000 / FPS)
imgs[0].save(
    OUTPUT_GIF,
    save_all=True,
    append_images=imgs[1:],
    duration=duration_ms,
    loop=0,
)
print(f"Saved: {OUTPUT_GIF}  ({len(imgs)} frames, {FPS} fps)")
