import pandas as pd
import numpy as np

# ==========================
# Fungsi Hitung Sudut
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

    angle = np.abs(
        radians * 180.0 / np.pi
    )

    if angle > 180:
        angle = 360 - angle

    return angle


# ==========================
# Load Dataset
# ==========================
df = pd.read_csv(
    "output/pilates_dataset_v2.csv"
)

results = []

# ==========================
# Generate Angles
# ==========================
for _, row in df.iterrows():

    shoulder = [
        row["shoulder_x"],
        row["shoulder_y"]
    ]

    elbow = [
        row["elbow_x"],
        row["elbow_y"]
    ]

    wrist = [
        row["wrist_x"],
        row["wrist_y"]
    ]

    hip = [
        row["hip_x"],
        row["hip_y"]
    ]

    knee = [
        row["knee_x"],
        row["knee_y"]
    ]

    ankle = [
        row["ankle_x"],
        row["ankle_y"]
    ]

    ear = [
        row["ear_x"],
        row["ear_y"]
    ]

    # Hip Angle
    hip_angle = calculate_angle(
        shoulder,
        hip,
        knee
    )

    # Knee Angle
    knee_angle = calculate_angle(
        hip,
        knee,
        ankle
    )

    # Elbow Angle
    elbow_angle = calculate_angle(
        shoulder,
        elbow,
        wrist
    )

    # Neck Angle
    neck_angle = calculate_angle(
        ear,
        shoulder,
        hip
    )

    results.append([
        hip_angle,
        knee_angle,
        elbow_angle,
        neck_angle,
        row["label"]
    ])

# ==========================
# Save Final Dataset
# ==========================
angles_df = pd.DataFrame(
    results,
    columns=[
        "hip_angle",
        "knee_angle",
        "elbow_angle",
        "neck_angle",
        "label"
    ]
)

angles_df.to_csv(
    "output/pilates_angles.csv",
    index=False
)

print("Dataset angle berhasil dibuat!")
print(angles_df.head())
print(angles_df.shape)