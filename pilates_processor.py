import cv2
import mediapipe as mp
import numpy as np
import joblib

model = joblib.load(
    "output/pilates_movement_model.pkl"
)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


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


movement_names = {
    0: "Pelvic Curl",
    1: "Single Leg Stretch",
    2: "Leg Circle",
    3: "The 100",
    4: "Plank Leg Lift"
}


def analyze_pose(results):

    if not results.pose_landmarks:
        return None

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

    features = np.array([
        [
            hip_angle,
            knee_angle,
            elbow_angle,
            neck_angle
        ]
    ])

    movement_id = int(
        model.predict(features)[0]
    )

    movement = movement_names[
        movement_id
    ]

    status = "CORRECT"
    feedback = "Good posture"

    if movement == "Pelvic Curl":

        if hip_angle < 150:
            status = "INCORRECT"
            feedback = "Raise your hips higher"

    elif movement == "Single Leg Stretch":

        if knee_angle < 140:
            status = "INCORRECT"
            feedback = "Extend your leg more"

    elif movement == "Leg Circle":

        if knee_angle < 160:
            status = "INCORRECT"
            feedback = "Keep leg straight"

    elif movement == "The 100":

        if elbow_angle < 140:
            status = "INCORRECT"
            feedback = "Keep arms extended"

    elif movement == "Plank Leg Lift":

        if hip_angle < 160:
            status = "INCORRECT"
            feedback = "Keep body aligned"

    return {
        "movement": movement,
        "status": status,
        "feedback": feedback,
        "hip": int(hip_angle),
        "knee": int(knee_angle),
        "elbow": int(elbow_angle),
        "neck": int(neck_angle)
    }