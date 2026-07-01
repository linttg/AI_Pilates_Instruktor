import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os

# ==========================
# MEDIAPIPE
# ==========================
mp_pose = mp.solutions.pose

# ==========================
# ANGLE FUNCTION
# ==========================
def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(
        c[1] - b[1],
        c[0] - b[0]
    ) - np.arctan2(
        a[1] - b[1],
        a[0] - b[0]
    )

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# ==========================
# FOLDERS
# ==========================
folders = {
    "Pelvic_Curl": 0,
    "Single_Leg_Stretch": 1,
    "Leg_Circle": 2,
    "The_100": 3,
    "Plank_Leg_Lift": 4
}

dataset = []

# ==========================
# EXTRACT
# ==========================
with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    for movement, label in folders.items():

        folder_path = f"videos/{movement}"

        for video_name in os.listdir(folder_path):

            if not video_name.endswith(".mp4"):
                continue

            video_path = os.path.join(
                folder_path,
                video_name
            )

            print("Processing:", video_path)

            cap = cv2.VideoCapture(video_path)

            frame_count = 0

            while cap.isOpened():

                success, frame = cap.read()

                if not success:
                    break

                frame_count += 1

                # ambil tiap 10 frame
                if frame_count % 10 != 0:
                    continue

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                results = pose.process(rgb)

                if not results.pose_landmarks:
                    continue

                lm = results.pose_landmarks.landmark

                shoulder = [lm[11].x, lm[11].y]
                elbow = [lm[13].x, lm[13].y]
                wrist = [lm[15].x, lm[15].y]

                hip = [lm[23].x, lm[23].y]
                knee = [lm[25].x, lm[25].y]
                ankle = [lm[27].x, lm[27].y]

                ear = [lm[7].x, lm[7].y]

                hip_angle = calculate_angle(
                    shoulder,
                    hip,
                    knee
                )

                knee_angle = calculate_angle(
                    hip,
                    knee,
                    ankle
                )

                elbow_angle = calculate_angle(
                    shoulder,
                    elbow,
                    wrist
                )

                neck_angle = calculate_angle(
                    shoulder,
                    ear,
                    [ear[0], shoulder[1]]
                )

                dataset.append([
                    hip_angle,
                    knee_angle,
                    elbow_angle,
                    neck_angle,
                    label
                ])

            cap.release()

# ==========================
# SAVE CSV
# ==========================
df = pd.DataFrame(
    dataset,
    columns=[
        "hip_angle",
        "knee_angle",
        "elbow_angle",
        "neck_angle",
        "movement"
    ]
)

df.to_csv(
    "output/pilates_movement_dataset.csv",
    index=False
)

print("\nDataset berhasil dibuat!")
print("Jumlah data:", len(df))
print("File: output/pilates_movement_dataset.csv")