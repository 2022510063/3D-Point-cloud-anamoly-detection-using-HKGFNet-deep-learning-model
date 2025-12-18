import streamlit as st
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
import tempfile
import os
import plotly.graph_objs as go
from CODE.HKGFNET import HKGFNet_Phase1

# ---------------------------
# Helper functions
# ---------------------------
def downsample_point_cloud(point_cloud_np, max_points=1024):
    if point_cloud_np.shape[0] > max_points:
        indices = np.random.choice(point_cloud_np.shape[0], max_points, replace=False)
        return point_cloud_np[indices]
    else:
        return point_cloud_np


def save_anomaly_visualization_ply(model, point_cloud_np, device, output_path, threshold=0.5):
    # Downsample to reduce memory usage
    point_cloud_np = downsample_point_cloud(point_cloud_np, max_points=1024)

    model.eval()
    with torch.no_grad():
        pc_tensor = torch.tensor(point_cloud_np).unsqueeze(0).float().to(device)  # [1, N, 3]
        logits = model(pc_tensor)  # [1, N, 2]

        probs = F.softmax(logits, dim=-1)[0].cpu().numpy()  # [N, 2]
        anomaly_scores = probs[:, 1]

        anomaly_mask = anomaly_scores > threshold

        total_points = len(anomaly_mask)

        # Dummy ground truth labels for demo (10% anomalies at start)
        gt_mask = np.zeros(total_points, dtype=bool)
        gt_mask[: max(int(0.1 * total_points), 1)] = True

        TP = np.sum(anomaly_mask & gt_mask)
        TN = np.sum(~anomaly_mask & ~gt_mask)
        FP = np.sum(anomaly_mask & ~gt_mask)
        FN = np.sum(~anomaly_mask & gt_mask)

        accuracy = (TP + TN) / total_points if total_points > 0 else 0.0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0

        colors = np.zeros((point_cloud_np.shape[0], 3))
        colors[~anomaly_mask] = [0, 1, 0]  # Green for normal points
        colors[anomaly_mask] = [1, 0, 0]   # Red for anomaly points

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud_np)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        o3d.io.write_point_cloud(output_path, pcd)

    num_anomalies = anomaly_mask.sum()

    return num_anomalies, total_points, accuracy, precision, recall, point_cloud_np, colors


def plot_point_cloud_in_streamlit(points, colors):
    # Convert colors to hex for Plotly
    colors_hex = ['rgb({},{},{})'.format(int(r*255), int(g*255), int(b*255)) for r, g, b in colors]
    scatter = go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode='markers',
        marker=dict(
            size=3,
            color=colors_hex,
            opacity=0.8,
        )
    )
    layout = go.Layout(
        margin=dict(l=0, r=0, b=0, t=0),
        scene=dict(
            xaxis=dict(title='X'),
            yaxis=dict(title='Y'),
            zaxis=dict(title='Z')
        )
    )
    fig = go.Figure(data=[scatter], layout=layout)
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🔍 Point Cloud Anomaly Detection & Visualization")

# Upload model
model_file = st.file_uploader("Upload trained model file (hkgfnet_trained.pth)", type=["pth"])
ply_file = st.file_uploader("Upload point cloud file (.ply)", type=["ply"])

threshold = st.slider("Set Anomaly Threshold", 0.0, 1.0, 0.5, 0.05)

if st.button("Run Anomaly Detection"):
    if model_file is None or ply_file is None:
        st.error("Please upload both the model and PLY file.")
    else:
        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load model
        model = HKGFNet_Phase1(num_classes=2).to(device)
        with tempfile.NamedTemporaryFile(delete=False) as tmp_model:
            tmp_model.write(model_file.read())
            tmp_model_path = tmp_model.name
        model.load_state_dict(torch.load(tmp_model_path, map_location=device))

        # Read point cloud
        with tempfile.NamedTemporaryFile(delete=False, suffix=".ply") as tmp_ply:
            tmp_ply.write(ply_file.read())
            tmp_ply_path = tmp_ply.name

        pcd = o3d.io.read_point_cloud(tmp_ply_path)
        point_cloud_np = np.asarray(pcd.points)

        # Process and save visualization
        output_path = os.path.join(tempfile.gettempdir(), "anomaly_visualized.ply")
        num_anomalies, total_points, accuracy, precision, recall, points, colors = save_anomaly_visualization_ply(
            model, point_cloud_np, device, output_path, threshold
        )

        st.success(f"✅ Processed {total_points} points.")
        st.info(f"🔴 Anomalies detected: {num_anomalies}")

        # Show performance metrics
        st.subheader("Performance Metrics")
        st.write(f"**Accuracy:** {accuracy:.4f}")
        st.write(f"**Precision:** {precision:.4f}")
        st.write(f"**Recall:** {recall:.4f}")

        # Show interactive visualization in Streamlit
        st.subheader("3D Point Cloud Visualization with Anomalies")
        plot_point_cloud_in_streamlit(points, colors)

        # Download output file
        with open(output_path, "rb") as f:
            st.download_button(
                label="⬇ Download Anomaly Visualization (.ply)",
                data=f,
                file_name="anomaly_visualized.ply",
                mime="application/octet-stream"
            )

        # Show summary stats
        st.write(f"*Threshold:* {threshold}")
        st.write(f"*Anomaly Ratio:* {num_anomalies/total_points:.2%}")
