import cv2
import mediapipe as mp
import pandas as pd
import os

# ==========================
# MediaPipe Pose
# ==========================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

data = []

# ==========================
# Folder Video
# ==========================
folders = {
    "Correct": "videos/correct",
    "Incorrect": "videos/incorrect"
}

# ==========================
# Process Videos
# ==========================
for label, folder in folders.items():

    for filename in os.listdir(folder):

        if not filename.endswith(".mp4"):
            continue

        video_path = os.path.join(folder, filename)

        print(f"Processing: {video_path}")

        cap = cv2.VideoCapture(video_path)

        frame_no = 0

        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            frame_no += 1

            # Ambil 1 frame setiap 30 frame
            if frame_no % 30 != 0:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            results = pose.process(rgb)

            if results.pose_landmarks:

                lm = results.pose_landmarks.landmark

                # LEFT BODY LANDMARKS
                shoulder = lm[11]
                elbow = lm[13]
                wrist = lm[15]

                hip = lm[23]
                knee = lm[25]
                ankle = lm[27]

                ear = lm[7]

                data.append([
                    filename,
                    frame_no,

                    shoulder.x,
                    shoulder.y,

                    elbow.x,
                    elbow.y,

                    wrist.x,
                    wrist.y,

                    hip.x,
                    hip.y,

                    knee.x,
                    knee.y,

                    ankle.x,
                    ankle.y,

                    ear.x,
                    ear.y,

                    label
                ])

        cap.release()

# ==========================
# DataFrame
# ==========================
df = pd.DataFrame(
    data,
    columns=[
        "video",
        "frame",

        "shoulder_x",
        "shoulder_y",

        "elbow_x",
        "elbow_y",

        "wrist_x",
        "wrist_y",

        "hip_x",
        "hip_y",

        "knee_x",
        "knee_y",

        "ankle_x",
        "ankle_y",

        "ear_x",
        "ear_y",

        "label"
    ]
)

# ==========================
# Save CSV
# ==========================
os.makedirs("output", exist_ok=True)

df.to_csv(
    "output/pilates_dataset_v2.csv",
    index=False
)

print("\nDataset berhasil dibuat!")
print(f"Jumlah data: {len(df)}")
print("File: output/pilates_dataset_v2.csv")