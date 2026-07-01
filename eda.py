import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# LOAD DATA
# ==========================
df = pd.read_csv(
    "output/pilates_movement_dataset.csv"
)

# ==========================
# HIP ANGLE DISTRIBUTION
# ==========================
plt.figure(figsize=(8,4))

plt.hist(
    df["hip_angle"],
    bins=30
)

plt.title(
    "Distribution of Hip Angle"
)

plt.xlabel(
    "Hip Angle (Degrees)"
)

plt.ylabel(
    "Frequency"
)

plt.tight_layout()

plt.savefig(
    "output/hip_angle.png"
)

plt.close()

# ==========================
# KNEE ANGLE DISTRIBUTION
# ==========================
plt.figure(figsize=(8,4))

plt.hist(
    df["knee_angle"],
    bins=30
)

plt.title(
    "Distribution of Knee Angle"
)

plt.xlabel(
    "Knee Angle (Degrees)"
)

plt.ylabel(
    "Frequency"
)

plt.tight_layout()

plt.savefig(
    "output/knee_angle.png"
)

plt.close()

# ==========================
# CLASS DISTRIBUTION
# ==========================

movement_map = {
    0: "Pelvic Curl",
    1: "Single Leg Stretch",
    2: "Leg Circle",
    3: "The 100",
    4: "Plank Leg Lift"
}

class_counts = (
    df["movement"]
    .value_counts()
    .sort_index()
)

class_counts.index = [
    movement_map[i]
    for i in class_counts.index
]

plt.figure(figsize=(10,4))

class_counts.plot(
    kind="bar"
)

plt.title(
    "Movement Class Distribution"
)

plt.xlabel(
    "Movement Class"
)

plt.ylabel(
    "Number of Samples"
)

plt.xticks(
    rotation=20,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    "output/class_distribution.png"
)

plt.close()

# ==========================
# FEATURE CORRELATION HEATMAP
# ==========================
plt.figure(figsize=(8,6))

sns.heatmap(
    df[
        [
            "hip_angle",
            "knee_angle",
            "elbow_angle",
            "neck_angle"
        ]
    ].corr(),
    annot=True,
    cmap="Blues"
)

plt.title(
    "Feature Correlation Heatmap"
)

plt.tight_layout()

plt.savefig(
    "output/heatmap.png"
)

plt.close()

print("EDA Finished")