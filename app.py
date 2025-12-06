import streamlit as st
import tempfile
import tensorflow as tf
import numpy as np
import cv2
import joblib
import os
import mediapipe as mp

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False)

def extract_keypoints(path):
    cap = cv2.VideoCapture(path)
    keypts_all = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(img_rgb)
        if res.pose_landmarks:
            keypts = np.array([[lm.x, lm.y, lm.z] for lm in res.pose_landmarks.landmark])
            keypts_all.append(keypts)
    cap.release()
    return np.array(keypts_all)

def calculate_angle(A, B, C):
    vba = A - B
    vbc = C - B

    dot_product = np.dot(vba,vbc)
    magnitude = np.linalg.norm(vba) * np.linalg.norm(vbc)
    cos_angle = dot_product / (magnitude + 1e-6)
    angle_rad = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    return np.degrees(angle_rad)

def extract_features(keypts_seq, type):
    if len(keypts_seq) == 0:
        return np.zeros(30)
    if type == 'pushup':
        try:
            left_elbow   = [calculate_angle(f[11], f[13], f[15]) for f in keypts_seq]
            right_elbow  = [calculate_angle(f[12], f[14], f[16]) for f in keypts_seq]
            left_shoulder  = [calculate_angle(f[13], f[11], f[23]) for f in keypts_seq]
            right_shoulder = [calculate_angle(f[14], f[12], f[24]) for f in keypts_seq]
            left_hip     = [calculate_angle(f[11], f[23], f[25]) for f in keypts_seq]
            right_hip    = [calculate_angle(f[12], f[24], f[26]) for f in keypts_seq]
        except Exception:
            return np.zeros(30)
        features = []
        angle_sequences = [left_elbow, right_elbow, left_shoulder, right_shoulder, left_hip, right_hip]
    elif type == 'pullup':
        try:
            left_elbow   = [calculate_angle(f[11], f[13], f[15]) for f in keypts_seq] 
            right_elbow  = [calculate_angle(f[12], f[14], f[16]) for f in keypts_seq] 
            left_shoulder  = [calculate_angle(f[23], f[11], f[13]) for f in keypts_seq] 
            right_shoulder = [calculate_angle(f[24], f[12], f[14]) for f in keypts_seq] 
            left_hip     = [calculate_angle(f[11], f[23], f[25]) for f in keypts_seq] 
            right_hip    = [calculate_angle(f[12], f[24], f[26]) for f in keypts_seq]
            left_knee = [calculate_angle(f[23], f[25], f[27]) for f in keypts_seq]
            right_knee = [calculate_angle(f[24], f[26], f[28]) for f in keypts_seq]
        except Exception:
            return np.zeros(30)
        features = []
        angle_sequences = [left_elbow, right_elbow, left_shoulder, right_shoulder, left_hip, right_hip, left_knee, right_knee] 
    elif type == 'plank':
        try:
            left_torso   = [calculate_angle(f[11], f[23], f[25]) for f in keypts_seq] 
            right_torso  = [calculate_angle(f[12], f[24], f[26]) for f in keypts_seq] 
            left_knee    = [calculate_angle(f[23], f[25], f[27]) for f in keypts_seq] 
            right_knee   = [calculate_angle(f[24], f[26], f[28]) for f in keypts_seq] 
            left_elbow   = [calculate_angle(f[13], f[11], f[23]) for f in keypts_seq] 
            right_elbow  = [calculate_angle(f[14], f[12], f[24]) for f in keypts_seq] 
        except Exception:
            return np.zeros(30)
        features = []
        angle_sequences = [left_torso, right_torso, left_knee, right_knee, left_elbow, right_elbow]
    elif type == 'squat':
        try:
            left_knee   = [calculate_angle(f[23], f[25], f[27]) for f in keypts_seq]
            right_knee  = [calculate_angle(f[24], f[26], f[28]) for f in keypts_seq]
            left_hip    = [calculate_angle(f[11], f[23], f[25]) for f in keypts_seq]
            right_hip   = [calculate_angle(f[12], f[24], f[26]) for f in keypts_seq]
            left_ankle  = [calculate_angle(f[25], f[27], f[31]) for f in keypts_seq]
            right_ankle = [calculate_angle(f[26], f[28], f[32]) for f in keypts_seq]
        except Exception:
            return np.zeros(30)
        features = []
        angle_sequences = [left_knee, right_knee, left_hip, right_hip, left_ankle, right_ankle]
    
    
    for seq in angle_sequences:
        features.extend([np.mean(seq), np.std(seq), np.min(seq), np.max(seq), np.ptp(seq)])

    return np.array(features)


def extract_features_video(path, type):
    keypts_all = extract_keypoints(path)
    return extract_features(keypts_all, type)

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("🏋️ Workout Performance Scoring App")

st.write("Upload a workout video and get an automatic score based on the selected workout type.")

# Workout option selector
workout_type = st.selectbox(
    "Choose workout type:",
    ("squat", "plank", "pullup", "pushup"),
)

# Load Scaler dan Model
output_dir = f"{workout_type}/models/{workout_type}-models"
scaler_loaded = joblib.load(os.path.join(output_dir, f"{workout_type}_scaler.pkl"))
autoencoder_loaded = tf.keras.models.load_model(os.path.join(output_dir, f"{workout_type}_autoencoder.keras"))
train_mse_vals_loaded  = np.load(os.path.join(output_dir, f"{workout_type}_train_mse_stats.npy"))

# File uploader
uploaded_file = st.file_uploader("Upload workout video (.mp4, .mov, .avi):", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    video_bytes = uploaded_file.read()
    st.video(video_bytes)

    if st.button("Process & Score Video"):
        with st.spinner("Processing video, please wait..."):

            suffix = "." + uploaded_file.type.split("/")[-1]
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            temp_file.write(video_bytes)
            temp_file.close()
            video_path = temp_file.name

            feat = extract_features_video(video_path, workout_type)

            if np.allclose(feat, 0):
                score = 5.0  
            else:
                feat_scaled = scaler_loaded.transform(feat.reshape(1, -1))
                reconstruction = autoencoder_loaded.predict(feat_scaled, verbose=0)
                mse = np.mean(np.square(feat_scaled - reconstruction))
                low, high = np.percentile(train_mse_vals_loaded, [5, 95])
                max_mse = high * 3 
                
                if mse <= low:
                    score = 100
                elif mse >= max_mse:
                    score = 5
                else:
                    score = 100 - 95 * (mse - low) / (max_mse - low)
                
                score = float(np.clip(score, 5, 100))

        st.success("Video processed successfully!")
        st.metric("🏆 Workout Score", f"{score:.2f}/100")
