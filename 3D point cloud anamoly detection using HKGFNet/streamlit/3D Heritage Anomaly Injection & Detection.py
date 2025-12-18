import streamlit as st
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
import io
import os
import torch
import torch.nn as nn
import torch.optim as optim

st.set_page_config(page_title="3D Heritage Anomaly Detector", layout="wide")
st.title("🏛️ 3D Heritage Anomaly Injection & Detection (Autoencoder + Isolation Forest)")

label_dict = {
    0: 'arch', 1: 'column', 2: 'moulding', 3: 'floor', 4: 'door/window',
    5: 'wall', 6: 'stair', 7: 'vault', 8: 'roof', 9: 'other', 10: 'background'
}

DATASET_ROOT = "DATASETS/NPZ"
BUILDINGS = ["1_SC", "2_OSA", "3_SS", "4_CG", "5_CB"]
building = st.sidebar.selectbox("🏢 Select a building:", BUILDINGS)
npz_file_name = f"{building}_pointcloud_cache.npz"
npz_path = os.path.join(DATASET_ROOT, npz_file_name)

default_ml_points = 100_000
max_points = st.sidebar.number_input("Max points for ML anomaly detection (to avoid memory errors)",
    min_value=20_000, max_value=500_000, value=default_ml_points, step=10_000)

xyz, rgb, labels = None, None, None
if os.path.isfile(npz_path):
    dat = np.load(npz_path)
    xyz = dat["xyz"]
    rgb = dat["rgb"]
    labels = dat["labels"]
    st.success(f"✅ Loaded {xyz.shape[0]:,} points | {len(np.unique(labels))} classes from {npz_file_name}")
else:
    st.warning("Selected building .npz is missing. Upload file as fallback.")
    uploaded_file = st.sidebar.file_uploader("Or upload .npz or .ply", type=["npz", "ply"])
    if uploaded_file:
        if uploaded_file.name.endswith(".npz"):
            data = np.load(uploaded_file)
            xyz = data["xyz"]
            rgb = data["rgb"]
            labels = data["labels"]
            st.success(f"✅ Loaded {xyz.shape[0]:,} points | {len(np.unique(labels))} classes from uploaded {uploaded_file.name}")
        else:
            pcd = o3d.io.read_point_cloud(uploaded_file)
            xyz = np.asarray(pcd.points)
            rgb = (np.asarray(pcd.colors) * 255).astype(np.uint8)
            labels = np.zeros(len(xyz), dtype=int)
            st.success(f"✅ Loaded {xyz.shape[0]:,} points from uploaded PLY")

if xyz is not None and rgb is not None and labels is not None and len(xyz.shape) == 2 and xyz.shape[1] == 3:
    label_ids_available = sorted(list(set(labels)))
    target_label = st.sidebar.selectbox("🎯 Select Label to Modify",
        options=label_ids_available, format_func=lambda x: f"{x} - {label_dict.get(x, str(x))}")
    mask = labels == target_label
    xyz_label = xyz[mask]
    rgb_label = rgb[mask]
    st.sidebar.write(f"Points in '{label_dict.get(target_label, str(target_label))}': {xyz_label.shape[0]:,}")

    if xyz_label.shape[0] == 0:
        st.warning("No points found for selected label! Try another class.")
    else:
        mode = st.sidebar.selectbox("🧩 Anomaly Type", ["Noise", "Deletion", "ClusterShift"])
        severity = st.sidebar.slider("Anomaly Severity", 0.1, 1.0, 0.3, 0.1)
        model_choice = st.sidebar.selectbox("🤖 Detection Model", ["Isolation Forest", "Autoencoder", "Both"])

        def inject_anomaly(xyz_label, mode="Noise", severity=0.2):
            xyz_mod = xyz_label.copy()
            n = len(xyz_label)
            if mode == "Noise":
                xyz_mod += np.random.normal(scale=severity * 0.05, size=xyz_label.shape)
            elif mode == "Deletion":
                keep_n = int(n * (1 - severity))
                keep_n = max(keep_n, 1)
                xyz_mod = xyz_label[np.random.choice(n, keep_n, replace=False)]
            elif mode == "ClusterShift":
                shift = np.random.uniform(-severity, severity, 3)
                cluster_idx = np.random.choice(n, max(int(n * 0.3), 1), replace=False)
                xyz_mod[cluster_idx] += shift
            return xyz_mod

        xyz_anom = inject_anomaly(xyz_label, mode, severity)
        st.info(f"💥 Injected {mode} anomaly into '{label_dict.get(target_label, str(target_label))}' (severity={severity})")

        if xyz_anom.shape[0] != xyz_label.shape[0]:
            keep_mask = ~mask
            xyz_mod = np.concatenate([xyz[keep_mask], xyz_anom], axis=0)
            rgb_mod = np.concatenate([rgb[keep_mask], rgb_label[:xyz_anom.shape[0]]], axis=0)
            labels_mod = np.concatenate([labels[keep_mask], np.full(xyz_anom.shape[0], target_label)], axis=0)
        else:
            xyz_mod = xyz.copy()
            xyz_mod[mask] = xyz_anom
            rgb_mod = rgb.copy()
            labels_mod = labels.copy()

        # --- Memory-Safe Sampling for ML ---
        if xyz_mod.shape[0] > max_points:
            st.warning(f"Using random sample of {max_points} points for anomaly detection.")
            idx = np.random.choice(xyz_mod.shape[0], max_points, replace=False)
            xyz_ml = xyz_mod[idx].astype(np.float32)
            rgb_ml = rgb_mod[idx] if rgb_mod.shape[0] == xyz_mod.shape[0] else rgb_mod
            labels_ml = labels_mod[idx]
        else:
            xyz_ml = xyz_mod.astype(np.float32)
            rgb_ml = rgb_mod
            labels_ml = labels_mod

        # --- Detection Methods ---
        conf_iforest, conf_auto = None, None

        if model_choice in ["Isolation Forest", "Both"]:
            st.subheader("🔎 Isolation Forest Detection")
            iforest = IsolationForest(contamination=0.05, random_state=42)
            iforest.fit(xyz_ml)
            scores_if = iforest.decision_function(xyz_ml)
            conf_iforest = 1 - MinMaxScaler().fit_transform(scores_if.reshape(-1, 1)).flatten()
            st.write("✅ Isolation Forest completed.")

        if model_choice in ["Autoencoder", "Both"]:
            st.subheader("🧠 Autoencoder Training & Detection")
            class Autoencoder(nn.Module):
                def __init__(self):
                    super(Autoencoder, self).__init__()
                    self.encoder = nn.Sequential(
                        nn.Linear(3, 64), nn.ReLU(),
                        nn.Linear(64, 32), nn.ReLU(),
                        nn.Linear(32, 8)
                    )
                    self.decoder = nn.Sequential(
                        nn.Linear(8, 32), nn.ReLU(),
                        nn.Linear(32, 64), nn.ReLU(),
                        nn.Linear(64, 3)
                    )
                def forward(self, x):
                    x = self.encoder(x)
                    x = self.decoder(x)
                    return x

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ae = Autoencoder().to(device)
            optimizer = optim.Adam(ae.parameters(), lr=0.001)
            loss_fn = nn.MSELoss()

            not_target_indices = np.where(labels != target_label)[0]
            if not_target_indices.size > max_points:
                train_idx = np.random.choice(not_target_indices, max_points, replace=False)
                X_train = torch.tensor(xyz[train_idx], dtype=torch.float32).to(device)
            else:
                X_train = torch.tensor(xyz[not_target_indices], dtype=torch.float32).to(device)

            for epoch in range(5):
                optimizer.zero_grad()
                recon = ae(X_train)
                loss = loss_fn(recon, X_train)
                loss.backward()
                optimizer.step()
            st.write(f"✅ Autoencoder trained (loss={loss.item():.6f})")

            # Only run AE on the sample set
            X_mod = torch.tensor(xyz_ml, dtype=torch.float32).to(device)
            ae.eval()
            with torch.no_grad():
                recon_mod = ae(X_mod)
            recon_error = ((X_mod - recon_mod) ** 2).mean(dim=1).cpu().numpy()
            conf_auto = MinMaxScaler().fit_transform(recon_error.reshape(-1, 1)).flatten()
            st.write("✅ Reconstruction-based confidence calculated.")

        if model_choice == "Both":
            combined_conf = (conf_iforest + conf_auto) / 2
        elif model_choice == "Isolation Forest":
            combined_conf = conf_iforest
        else:
            combined_conf = conf_auto

        # --- Results Table ---
        st.subheader("📋 Model Confidence Scores")
        out_df = pd.DataFrame({
            "x": xyz_ml[:, 0],
            "y": xyz_ml[:, 1],
            "z": xyz_ml[:, 2],
            "label": labels_ml,
            "IsolationForest": conf_iforest if conf_iforest is not None else np.zeros_like(combined_conf),
            "Autoencoder": conf_auto if conf_auto is not None else np.zeros_like(combined_conf),
            "Hybrid": combined_conf
        })
        st.dataframe(out_df)

        # --- Visualization ---
        st.subheader("📊 Confidence Heatmap Visualization")
        fig = plt.figure(figsize=(10, 6))
        ax = fig.add_subplot(111, projection='3d')
        plot_N = min(25000, xyz_ml.shape[0])
        idx_vis = np.random.choice(xyz_ml.shape[0], plot_N, replace=False)
        p = ax.scatter(
            xyz_ml[idx_vis, 0],
            xyz_ml[idx_vis, 1],
            xyz_ml[idx_vis, 2],
            s=0.5,
            c=combined_conf[idx_vis],
            cmap='plasma'
        )
        plt.colorbar(p, label='Anomaly Confidence (1 = High)')
        ax.set_title(f"{model_choice} Confidence Heatmap for '{label_dict.get(target_label, str(target_label))}'")
        st.pyplot(fig)

        # --- Export Results ---
        pcd_mod = o3d.geometry.PointCloud()
        pcd_mod.points = o3d.utility.Vector3dVector(xyz_mod)
        pcd_mod.colors = o3d.utility.Vector3dVector((rgb_mod if 'rgb_mod' in locals() else rgb) / 255.0)
        ply_path = "modified_with_anomaly.ply"
        o3d.io.write_point_cloud(ply_path, pcd_mod)

        # Download metrics CSV
        df_export = pd.DataFrame({
            "x": xyz_mod[:, 0], "y": xyz_mod[:, 1], "z": xyz_mod[:, 2],
            "label": labels_mod
        })
        csv_buffer = io.StringIO()
        df_export.to_csv(csv_buffer, index=False)
        csv_bytes = csv_buffer.getvalue().encode()

        st.download_button("📥 Download Modified PLY", data=open(ply_path, "rb"), file_name="modified_with_anomaly.ply")
        st.download_button("📊 Download Confidence CSV", data=csv_bytes, file_name="confidence_scores.csv")
else:
    st.info("👈 Select a building with valid point cloud data to begin anomaly detection.")
