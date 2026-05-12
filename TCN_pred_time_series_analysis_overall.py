#!/usr/bin/env python3
"""
Runs the TCN prediction analysis across all evaluation directories and generates
a multi-page PDF report containing a summary table and per-evaluation plots.

Run from: /root/src/multi_rotor_airship_docking/tcn_airship_response/
Output:   TCN_evaluation_report.pdf
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import yaml
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from scipy import signal
from scipy.interpolate import BPoly
from utils.time_series_data import Normalizer
from networks.residual_block_tcn import CausalTCN
from utils.code_snippets import extract_keys

# ── Settings ───────────────────────────────────────────────────────────────────
CONFIG_PATH    = "config/config_v3.0.yaml"
MODEL_PATH     = "models/model_v3.0.pth"
BASE_DATA_DIR  = "/mnt/data_3/gust_response_data"
EVAL_DIRS      = [os.path.join(BASE_DATA_DIR, f"evaulation_{i}") for i in range(1, 11)]
EPISODE_MIN    = 0
EPISODE_MAX    = 30          # exclusive — analyses episodes 0..29
PLOT_EPISODE   = 0           # which episode to use for the visual sample plot
PLOT_SAMPLE    = 50          # which prediction window within that episode
MS_STEPS       = 2
DT_MPC         = 0.1         # s — timestep used for const-vel baseline
N_MPC          = 15          # number of steps evaluated for RoMSE
OUTPUT_PDF     = "TCN_evaluation_report.pdf"
# ──────────────────────────────────────────────────────────────────────────────


# ── Core Analysis ──────────────────────────────────────────────────────────────
class TCNAnalysis:
    def __init__(self, config, model, normalizer, ms_steps):
        self.config  = config
        self.model   = model
        self.n       = normalizer
        self.device  = next(model.parameters()).device
        self.ms_steps = ms_steps
        self.seq_len  = config["dataset_info"]["sequence_length"]
        self.dt       = config["dataset_info"]["dt"]
        self.features = extract_keys(config["normalization"]["training_data_range"])

    # ── Data loading (pure NumPy, vectorised over all rows at once) ───────────
    @staticmethod
    def _rotate_by_quat_inv(vx, vy, vz, qx, qy, qz, qw):
        """Rotate vectors (vx,vy,vz) by the inverse (conjugate) of unit quaternion q."""
        # conjugate: q_inv = (-qx, -qy, -qz, qw)
        ix, iy, iz = -qx, -qy, -qz
        # Rodrigues: v' = v + 2w*(q×v) + 2*(q×(q×v))
        tx = 2 * (iy * vz - iz * vy)
        ty = 2 * (iz * vx - ix * vz)
        tz = 2 * (ix * vy - iy * vx)
        return (vx + qw * tx + iy * tz - iz * ty,
                vy + qw * ty + iz * tx - ix * tz,
                vz + qw * tz + ix * ty - iy * tx)

    @staticmethod
    def _euler_from_quat(qx, qy, qz, qw):
        """Return (roll, pitch, yaw) arrays from quaternion arrays [x,y,z,w]."""
        roll  = np.arctan2(2*(qw*qx + qy*qz), 1 - 2*(qx*qx + qy*qy))
        pitch = np.arcsin(np.clip(2*(qw*qy - qz*qx), -1, 1))
        yaw   = np.arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        return roll, pitch, yaw

    @staticmethod
    def _quat_from_euler(roll, pitch, yaw):
        """Return (qx,qy,qz,qw) arrays from ZYX Euler angle arrays."""
        cr, sr = np.cos(roll / 2),  np.sin(roll / 2)
        cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
        cy, sy = np.cos(yaw / 2),   np.sin(yaw / 2)
        qw = cr*cp*cy + sr*sp*sy
        qx = sr*cp*cy - cr*sp*sy
        qy = cr*sp*cy + sr*cp*sy
        qz = cr*cp*sy - sr*sp*cy
        return qx, qy, qz, qw

    def load_episode(self, path):
        data = pd.read_csv(path)

        # Velocity: rotate dp body-frame velocity into world frame using inverse
        # of the docking-port → world transform quaternion
        vx, vy, vz = self._rotate_by_quat_inv(
            data["dp_lin_vx"].to_numpy(), data["dp_lin_vy"].to_numpy(),
            data["dp_lin_vz"].to_numpy(),
            data["dp_transform_qx"].to_numpy(), data["dp_transform_qy"].to_numpy(),
            data["dp_transform_qz"].to_numpy(), data["dp_transform_qw"].to_numpy(),
        )
        data["blimp_lin_vx"], data["blimp_lin_vy"], data["blimp_lin_vz"] = vx, vy, vz

        # Orientation: raw dp_roll ≈ ±π due to sensor mounting rotation.
        # Correct by shifting roll ±π, re-encoding as quaternion, then back to Euler.
        qx = data["dp_qx"].to_numpy()
        qy = data["dp_qy"].to_numpy()
        qz = data["dp_qz"].to_numpy()
        qw = data["dp_qw"].to_numpy()
        roll, pitch, yaw = self._euler_from_quat(qx, qy, qz, qw)
        roll_corr = np.where(roll > 0, roll + np.pi, roll - np.pi)
        cqx, cqy, cqz, cqw = self._quat_from_euler(roll_corr, pitch, yaw)
        roll_out, pitch_out, yaw_out = self._euler_from_quat(cqx, cqy, cqz, cqw)

        data["blimp_roll"]  = roll_out
        data["blimp_pitch"] = pitch_out
        data["blimp_yaw"]   = yaw_out
        data["time"] = data["time"] - data["time"].iloc[0]
        return data

    # ── Prediction pipeline ────────────────────────────────────────────────────
    def _raw_predict(self, x_np):
        x = self.n.normalize_x(x_np)
        x = torch.tensor(x.T, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model(x).cpu().numpy().squeeze()
        pred = self.n.unnormalize_y(pred)   # (6, seq_len)
        v   = pred[:3, :]
        ang = pred[3:, :][[1, 0, 2], :]    # swap pitch/roll to match convention
        return v, ang

    @staticmethod
    def _smooth(arr):
        return signal.savgol_filter(arr, window_length=11, polyorder=3, mode="nearest")

    def _calc_diff(self, t_h, x):
        x_dot = np.zeros_like(x)
        h = np.mean(np.diff(t_h))
        for i in range(2, x.shape[1] - 2):
            x_dot[:, i] = (-x[:, i+2] + 8*x[:, i+1] - 8*x[:, i-1] + x[:, i-2]) / (12*h)
        return signal.savgol_filter(x_dot, 11, 3, mode="nearest")

    def _corrected_pred(self, v, ang, x_pd):
        t_feat = x_pd["time"].to_numpy()
        t      = np.arange(v.shape[1]) * self.dt
        vd     = self._calc_diff(t, v)
        ad     = self._calc_diff(t, ang)
        n      = 15
        tf     = np.arange(n) * self.dt
        v0     = x_pd[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1]
        a0     = x_pd[["blimp_pitch","blimp_roll","blimp_yaw"]].to_numpy()[-1]
        for ax in range(3):
            bp_v   = BPoly.from_derivatives([0, tf[-1]], [[v0[ax], 0.0], [v[ax, n], vd[ax, n]]])
            bp_ang = BPoly.from_derivatives([0, tf[-1]], [[a0[ax], 0.0], [ang[ax, n], ad[ax, n]]])
            v[ax, :n]   = bp_v(tf)
            ang[ax, :n] = bp_ang(tf)
        return t + t_feat[-1], v, ang

    def multi_step_predict(self, data, idx_start):
        x_pd = data.iloc[idx_start - self.seq_len : idx_start][self.features + ["time"]].copy()
        x_loop = pd.DataFrame({
            "time":         x_pd["time"].to_numpy(),
            "blimp_lin_vx": x_pd["blimp_lin_vx"].to_numpy(),
            "blimp_pitch":  x_pd["blimp_pitch"].to_numpy(),
            "blimp_lin_vy": x_pd["blimp_lin_vy"].to_numpy(),
            "blimp_roll":   x_pd["blimp_roll"].to_numpy(),
            "blimp_lin_vz": x_pd["blimp_lin_vz"].to_numpy(),
            "blimp_yaw":    x_pd["blimp_yaw"].to_numpy(),
        })
        t_ret = np.hstack([x_loop["time"].to_numpy()[-1], np.zeros(self.seq_len)])
        v_ret = np.hstack([x_loop[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].to_numpy()[-1:].T,
                           np.zeros((3, self.seq_len))])
        for i in range(self.ms_steps):
            v_r, ang_r = self._raw_predict(x_loop.drop("time", axis=1).to_numpy())
            v_s, ang_s = self._smooth(v_r), self._smooth(ang_r)
            t_p, v_c, ang_c = self._corrected_pred(v_s, ang_s, x_loop)
            x_loop = pd.DataFrame({
                "time":         t_p,
                "blimp_lin_vx": v_c[0], "blimp_pitch": ang_c[0],
                "blimp_lin_vy": v_c[1], "blimp_roll":  ang_c[1],
                "blimp_lin_vz": v_c[2], "blimp_yaw":   ang_c[2],
            })
            if i == 0:
                t_ret[1:] = t_p
                v_ret[:, 1:] = v_c
            else:
                t_ret = np.hstack([t_ret, t_p])
                v_ret = np.hstack([v_ret, v_c])
        return t_ret, v_ret, x_pd

    # ── Metrics ────────────────────────────────────────────────────────────────
    def _const_vel_pred(self, v0):
        n = self.ms_steps * self.seq_len + 1
        return np.tile(v0[:, None], n)

    def _romse_episode(self, data):
        T = len(data)
        indices = range(self.seq_len, T - self.ms_steps * self.seq_len)
        mse_tcn  = np.zeros((len(indices), 3))
        mse_const = np.zeros((len(indices), 3))
        for k, idx in enumerate(indices):
            try:
                _, v_ms, _ = self.multi_step_predict(data, idx)
            except Exception:
                continue
            t_true_start = idx
            t_true_stop  = min(idx + N_MPC, T)
            v_true = data[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].iloc[t_true_start:t_true_stop].to_numpy().T
            n_true = v_true.shape[1]
            if n_true < 1:
                continue
            v_ms_trim  = v_ms[:, :n_true]
            v0         = data[["blimp_lin_vx","blimp_lin_vy","blimp_lin_vz"]].iloc[idx].to_numpy()
            v_c        = self._const_vel_pred(v0)[:, :n_true]
            mse_tcn[k]  = np.mean((v_ms_trim - v_true) ** 2, axis=1)
            mse_const[k] = np.mean((v_c - v_true) ** 2, axis=1)
        return mse_tcn, mse_const

    def compute_romse(self, data_list):
        all_tcn, all_const = [], []
        for data in data_list:
            mse_tcn, mse_const = self._romse_episode(data)
            all_tcn.append(mse_tcn)
            all_const.append(mse_const)
        all_tcn   = np.vstack(all_tcn)
        all_const = np.vstack(all_const)
        W = all_tcn.shape[0]
        romse_tcn   = (1 / W) * np.sum(all_tcn,   axis=0)
        romse_const = (1 / W) * np.sum(all_const, axis=0)
        improvement = 100 * (romse_tcn - romse_const) / romse_const
        return romse_tcn, romse_const, improvement


# ── PDF helpers ────────────────────────────────────────────────────────────────
def _make_cover(pdf):
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("#1a1a2e")
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.set_facecolor("#1a1a2e")
    ax.text(0.5, 0.72, "TCN Gust Response Prediction", ha="center", va="center",
            fontsize=26, fontweight="bold", color="white", transform=ax.transAxes)
    ax.text(0.5, 0.60, "Evaluation Report", ha="center", va="center",
            fontsize=20, color="#a0c4ff", transform=ax.transAxes)
    ax.text(0.5, 0.46, f"Model:  {MODEL_PATH}", ha="center", va="center",
            fontsize=11, color="#cccccc", transform=ax.transAxes, family="monospace")
    ax.text(0.5, 0.40, f"Config: {CONFIG_PATH}", ha="center", va="center",
            fontsize=11, color="#cccccc", transform=ax.transAxes, family="monospace")
    ax.text(0.5, 0.34, f"Evaluations: {len(EVAL_DIRS)}  |  Episodes per eval: {EPISODE_MAX - EPISODE_MIN}  |  MS steps: {MS_STEPS}",
            ha="center", va="center", fontsize=11, color="#cccccc", transform=ax.transAxes)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _make_summary_table(pdf, results):
    """
    results: list of dicts with keys: label, romse_tcn [3], romse_const [3], improvement [3]
    """
    n = len(results)
    fig, ax = plt.subplots(figsize=(16, max(4, 0.55 * n + 3)))
    ax.axis("off")
    ax.set_title("Summary: Rolling Mean Squared Error (RoMSE × 10⁻⁴) — All Evaluations",
                 fontsize=14, fontweight="bold", pad=16)

    headers = [
        "Eval", "Dataset",
        "vₓ TCN", "vₓ Const", "vₓ Imp %",
        "v_y TCN", "v_y Const", "v_y Imp %",
        "v_z TCN", "v_z Const", "v_z Imp %",
    ]

    rows = []
    for r in results:
        tcn  = r["romse_tcn"]  * 1e4
        cst  = r["romse_const"] * 1e4
        imp  = r["improvement"]
        rows.append([
            r["label"],
            os.path.basename(r["path"]),
            f"{tcn[0]:.1f}", f"{cst[0]:.1f}", f"{imp[0]:+.1f}",
            f"{tcn[1]:.1f}", f"{cst[1]:.1f}", f"{imp[1]:+.1f}",
            f"{tcn[2]:.1f}", f"{cst[2]:.1f}", f"{imp[2]:+.1f}",
        ])

    col_widths = [0.04, 0.16,
                  0.07, 0.07, 0.07,
                  0.07, 0.07, 0.07,
                  0.07, 0.07, 0.07]

    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        loc="center",
        cellLoc="center",
        colWidths=col_widths,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Style header row
    for col in range(len(headers)):
        tbl[0, col].set_facecolor("#2c3e7a")
        tbl[0, col].set_text_props(color="white", fontweight="bold")

    # Colour-code improvement cells: green if negative (TCN better), red if positive
    imp_cols = [4, 7, 10]
    for row_idx, r in enumerate(results, start=1):
        imp = r["improvement"]
        for k, col in enumerate(imp_cols):
            val = imp[k]
            color = "#d4edda" if val < 0 else "#f8d7da"
            tbl[row_idx, col].set_facecolor(color)
        # Alternate row shading
        bg = "#f5f5f5" if row_idx % 2 == 0 else "white"
        for col in range(len(headers)):
            if col not in imp_cols:
                tbl[row_idx, col].set_facecolor(bg)

    ax.text(0.5, 0.02,
            "RoMSE values multiplied by 10⁴.  Improvement = 100 × (TCN − Const) / Const.  "
            "Green = TCN outperforms constant-velocity baseline.",
            ha="center", va="bottom", fontsize=8, color="grey", transform=ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _make_eval_page(pdf, label, run_path, data, analysis, romse_tcn, romse_const, improvement):
    """One page per evaluation: three axis subplots + metric text box."""
    try:
        _, v_ms, x_obs = analysis.multi_step_predict(data, PLOT_SAMPLE + analysis.seq_len)
    except Exception as e:
        print(f"  [skip visual for {label}]: {e}")
        return

    t_obs  = x_obs["time"].to_numpy()
    t_pred = np.arange(v_ms.shape[1]) * analysis.dt + t_obs[-1]

    axes_cfg = [
        ("blimp_lin_vx", "blimp_roll",  r"$v_x$ [m/s]", r"pitch [rad]",  0, "Longitudinal"),
        ("blimp_lin_vy", "blimp_pitch", r"$v_y$ [m/s]", r"roll [rad]",   1, "Lateral"),
        ("blimp_lin_vz", "blimp_yaw",   r"$v_z$ [m/s]", r"yaw [rad]",    2, "Vertical"),
    ]

    fig = plt.figure(figsize=(14, 11))
    fig.suptitle(f"{label} — {run_path}  |  Sample {PLOT_SAMPLE}  (ms_steps={MS_STEPS})",
                 fontsize=11, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(4, 2, figure=fig, hspace=0.55, wspace=0.35,
                           left=0.07, right=0.97, top=0.93, bottom=0.10)

    for row, (v_col, ang_col, v_lbl, ang_lbl, ax_idx, title) in enumerate(axes_cfg):
        ax_v   = fig.add_subplot(gs[row, 0])
        ax_ang = fig.add_subplot(gs[row, 1])

        v_obs_arr  = x_obs[v_col].to_numpy()
        ang_obs_arr = x_obs[ang_col].to_numpy()

        true_start = PLOT_SAMPLE + analysis.seq_len
        true_stop  = min(true_start + analysis.ms_steps * analysis.seq_len + 1, len(data))
        v_true   = data[v_col].iloc[true_start:true_stop].to_numpy()
        ang_true = data[ang_col].iloc[true_start:true_stop].to_numpy()
        t_true   = data["time"].iloc[true_start:true_stop].to_numpy()

        # velocity panel
        ax_v.plot(t_obs, v_obs_arr, color="steelblue", label="obs.")
        ax_v.plot(t_pred, v_ms[ax_idx], color="navy", label="TCN")
        ax_v.plot(t_true, v_true, color="cyan", linestyle="--", label="true")
        ax_v.axvline(t_obs[-1], color="orange", linewidth=1, linestyle=":")
        ax_v.set_ylabel(v_lbl, fontsize=9)
        ax_v.set_title(title, fontsize=9)
        ax_v.grid(True, alpha=0.4)
        ax_v.legend(fontsize=7, ncol=3)

        # angle panel
        ax_ang.plot(t_obs, ang_obs_arr, color="steelblue", label="obs.")
        ax_ang.plot(t_true, ang_true, color="cyan", linestyle="--", label="true")
        ax_ang.axvline(t_obs[-1], color="orange", linewidth=1, linestyle=":")
        ax_ang.set_ylabel(ang_lbl, fontsize=9)
        ax_ang.set_title(f"{title} (angle)", fontsize=9)
        ax_ang.grid(True, alpha=0.4)
        ax_ang.legend(fontsize=7, ncol=2)

    # Metric text box
    tcn  = romse_tcn  * 1e4
    cst  = romse_const * 1e4
    imp  = improvement
    metric_ax = fig.add_subplot(gs[3, :])
    metric_ax.axis("off")
    lines = [
        "RoMSE (×10⁻⁴) over {:d} episodes × all prediction windows   "
        "[TCN  |  Const  |  Improvement]".format(EPISODE_MAX - EPISODE_MIN),
        f"  vₓ:  {tcn[0]:6.1f}  |  {cst[0]:6.1f}  |  {imp[0]:+.1f}%",
        f"  v_y:  {tcn[1]:6.1f}  |  {cst[1]:6.1f}  |  {imp[1]:+.1f}%",
        f"  v_z:  {tcn[2]:6.1f}  |  {cst[2]:6.1f}  |  {imp[2]:+.1f}%",
    ]
    metric_ax.text(0.5, 0.6, "\n".join(lines), ha="center", va="center",
                   fontsize=10, family="monospace",
                   bbox=dict(boxstyle="round,pad=0.6", facecolor="#eef4ff",
                             edgecolor="#4a70c4", linewidth=1.5),
                   transform=metric_ax.transAxes)

    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _make_comparison_bar_chart(pdf, results):
    """Bar chart comparing TCN vs Const RoMSE across all evaluations for each axis."""
    axes_labels = [r"$v_x$", r"$v_y$", r"$v_z$"]
    colors_tcn   = ["#1f4e79", "#1f4e79", "#1f4e79"]
    colors_const = ["#c0c0c0", "#c0c0c0", "#c0c0c0"]

    eval_labels = [r["label"] for r in results]
    x = np.arange(len(results))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    fig.suptitle("TCN vs Constant-Velocity RoMSE (×10⁻⁴) — All Evaluations",
                 fontsize=13, fontweight="bold")

    for k, (ax, ax_lbl) in enumerate(zip(axes, axes_labels)):
        tcn_vals  = np.array([r["romse_tcn"][k]   * 1e4 for r in results])
        const_vals = np.array([r["romse_const"][k] * 1e4 for r in results])
        ax.bar(x - width/2, const_vals, width, label="Const vel.",
               color=colors_const[k], edgecolor="grey", alpha=0.85)
        ax.bar(x + width/2, tcn_vals,   width, label="TCN",
               color=colors_tcn[k],   edgecolor="#0a2d5e", alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(eval_labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("RoMSE × 10⁻⁴", fontsize=9)
        ax.set_title(ax_lbl, fontsize=12)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.4)
        ax.yaxis.set_tick_params(labelsize=8)

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _make_improvement_chart(pdf, results):
    """Horizontal bar chart of % improvement for each axis, all evaluations."""
    eval_labels = [r["label"] for r in results]
    axes_labels = [r"$v_x$", r"$v_y$", r"$v_z$"]
    palette     = ["#1f4e79", "#c0392b", "#27ae60"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    fig.suptitle("TCN Error Improvement over Constant-Velocity Baseline (%)",
                 fontsize=13, fontweight="bold")

    for k, (ax, ax_lbl, col) in enumerate(zip(axes, axes_labels, palette)):
        vals = np.array([r["improvement"][k] for r in results])
        colors = [col if v < 0 else "#e74c3c" for v in vals]
        ax.barh(eval_labels, vals, color=colors, edgecolor="grey", alpha=0.85)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Improvement (%)", fontsize=9)
        ax.set_title(ax_lbl, fontsize=12)
        ax.grid(axis="x", alpha=0.4)
        for i, v in enumerate(vals):
            ax.text(v + (1 if v >= 0 else -1), i, f"{v:+.1f}%",
                    va="center", ha="left" if v >= 0 else "right", fontsize=7)

    plt.tight_layout()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    # Load shared model once
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model  = CausalTCN(config).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    model.eval()
    normalizer = Normalizer(config)
    analysis   = TCNAnalysis(config, model, normalizer, MS_STEPS)

    results = []

    for i, run_path in enumerate(EVAL_DIRS, start=1):
        label = f"Eval {i}"
        print(f"\n[{i}/{len(EVAL_DIRS)}] {label}: {run_path}")

        if not os.path.isdir(run_path):
            print(f"  [skip] directory not found: {run_path}")
            continue

        # Load all episodes
        data_list = []
        for ep in range(EPISODE_MIN, EPISODE_MAX):
            ep_path = os.path.join(run_path, f"episode_{ep}.csv")
            if not os.path.exists(ep_path):
                print(f"  [skip ep {ep}] file not found")
                continue
            try:
                data_list.append(analysis.load_episode(ep_path))
            except Exception as e:
                print(f"  [skip ep {ep}] load error: {e}")

        if not data_list:
            print(f"  [skip] no episodes loaded")
            continue

        print(f"  Loaded {len(data_list)} episodes. Computing RoMSE...")
        romse_tcn, romse_const, improvement = analysis.compute_romse(data_list)

        scale = 1e4
        print(f"  vx:  TCN={romse_tcn[0]*scale:.1f}  Const={romse_const[0]*scale:.1f}  Imp={improvement[0]:+.1f}%")
        print(f"  vy:  TCN={romse_tcn[1]*scale:.1f}  Const={romse_const[1]*scale:.1f}  Imp={improvement[1]:+.1f}%")
        print(f"  vz:  TCN={romse_tcn[2]*scale:.1f}  Const={romse_const[2]*scale:.1f}  Imp={improvement[2]:+.1f}%")

        results.append({
            "label":       label,
            "path":        run_path,
            "data_list":   data_list,
            "romse_tcn":   romse_tcn,
            "romse_const": romse_const,
            "improvement": improvement,
        })

    if not results:
        print("No results collected — aborting PDF generation.")
        return

    print(f"\nGenerating PDF: {OUTPUT_PDF}")
    with PdfPages(OUTPUT_PDF) as pdf:
        _make_cover(pdf)
        _make_summary_table(pdf, results)
        _make_comparison_bar_chart(pdf, results)
        _make_improvement_chart(pdf, results)

        for r in results:
            print(f"  Plotting visual for {r['label']}...")
            # Use the episode designated for visual inspection
            plot_data = r["data_list"][min(PLOT_EPISODE, len(r["data_list"]) - 1)]
            _make_eval_page(pdf, r["label"], r["path"], plot_data, analysis,
                            r["romse_tcn"], r["romse_const"], r["improvement"])

        # PDF metadata
        d = pdf.infodict()
        d["Title"]   = "TCN Gust Response Prediction — Evaluation Report"
        d["Subject"] = "Multi-evaluation RoMSE analysis"

    print(f"\nDone. Report saved to: {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
