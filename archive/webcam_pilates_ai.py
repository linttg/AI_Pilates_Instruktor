import cv2
import mediapipe as mp
import numpy as np
import joblib
import pandas as pd

print("1. Program mulai")

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("output/pilates_rf_model.pkl")
instruction_df = pd.read_csv(
    "pilates_instruction_dataset.csv"
)
print("2. Model berhasil di-load")

# ==========================
# MEDIAPIPE
# ==========================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
print("3. MediaPipe siap")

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

print("4. Function siap")

# ==========================
# WEBCAM
# ==========================
cap = cv2.VideoCapture(0)

print("5. Webcam dibuat")

with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    print("6. Pose dibuat")

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = pose.process(rgb)

        prediction_text = "Detecting..."
        feedback_text = ""

        if results.pose_landmarks:

            lm = results.pose_landmarks.landmark

            # LEFT SIDE LANDMARKS
            shoulder = [lm[11].x, lm[11].y]
            elbow = [lm[13].x, lm[13].y]
            wrist = [lm[15].x, lm[15].y]

            hip = [lm[23].x, lm[23].y]
            knee = [lm[25].x, lm[25].y]
            ankle = [lm[27].x, lm[27].y]

            ear = [lm[7].x, lm[7].y]

            # ANGLES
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

            print(
                f"Hip={hip_angle:.1f}",
                f"Knee={knee_angle:.1f}",
                f"Elbow={elbow_angle:.1f}",
                f"Neck={neck_angle:.1f}"
             )
            

            # MODEL PREDICTION (tetap dihitung untuk skripsi)
            features = np.array([
                [
                    hip_angle,
                    knee_angle,
                    elbow_angle,
                    neck_angle
                ]
            ])

            prediction = model.predict(features)[0]

            # FEEDBACK
            feedback = []

            if hip_angle < 100:
                feedback.append("Hip too low")

            if knee_angle < 70:
                feedback.append("Knee too bent")

            if elbow_angle < 90:
                feedback.append("Elbow too bent")

            #if neck_angle < 120:
            #    feedback.append("Neck too forward")

            # STATUS UNTUK USER
            if len(feedback) == 0:
                prediction_text = "CORRECT"
                feedback_text = ""
            else:
                prediction_text = "INCORRECT"
                feedback_text = " | ".join(feedback)

            # DRAW SKELETON
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            # ANGLES
            cv2.putText(
                frame,
                f"Hip:{int(hip_angle)}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Knee:{int(knee_angle)}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

        # PREDICTION
        cv2.putText(
            frame,
            prediction_text,
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        # FEEDBACK
        if prediction_text == "INCORRECT":
            cv2.putText(
                frame,
                feedback_text,
                (10, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        cv2.imshow(
            "AI Pilates Trainer",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()