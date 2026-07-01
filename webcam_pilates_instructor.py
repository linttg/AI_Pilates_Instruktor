import cv2
import mediapipe as mp
import numpy as np
import joblib
import json
import os

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load(
    "output/pilates_movement_model.pkl"
)

# ==========================
# LABEL GERAKAN
# ==========================
movement_names = {
    0: "Pelvic Curl",
    1: "Single Leg Stretch",
    2: "Leg Circle",
    3: "The 100",
    4: "Plank Leg Lift"
}

# ==========================
# MEDIAPIPE
# ==========================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ==========================
# ANGLE FUNCTION
# ==========================
def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        np.arctan2(
            c[1] - b[1],
            c[0] - b[0]
        )
        -
        np.arctan2(
            a[1] - b[1],
            a[0] - b[0]
        )
    )

    angle = np.abs(
        radians * 180.0 / np.pi
    )

    if angle > 180:
        angle = 360 - angle

    return angle


# ==========================
# WEBCAM
# ==========================
cap = cv2.VideoCapture(0)

with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = pose.process(rgb)

        movement_text = "Detecting..."
        status_text = ""
        feedback_text = ""
        hip_angle = 0
        knee_angle = 0
        elbow_angle = 0
        neck_angle = 0

        if results.pose_landmarks:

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

            movement_id = model.predict(
                features
            )[0]

            movement_text = movement_names[
                movement_id
            ]

            # ==========================
            # FEEDBACK PER GERAKAN
            # ==========================

            status_text = "CORRECT"
            feedback_text = "Good posture"

            if movement_text == "Pelvic Curl":

                if hip_angle < 150:
                    status_text = "INCORRECT"
                    feedback_text = "Raise your hips higher"

            elif movement_text == "Single Leg Stretch":

                if knee_angle < 120:
                    status_text = "INCORRECT"
                    feedback_text = "Extend your leg further"

            elif movement_text == "Leg Circle":

                if knee_angle < 150:
                    status_text = "INCORRECT"
                    feedback_text = "Keep leg straight"

            elif movement_text == "The 100":

                if hip_angle > 150:
                    status_text = "INCORRECT"
                    feedback_text = "Lift your legs slightly"

            elif movement_text == "Plank Leg Lift":

                if hip_angle < 160:
                    status_text = "INCORRECT"
                    feedback_text = "Keep body aligned"

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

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

        # ==========================
        # TAMPILKAN GERAKAN
        # ==========================
        cv2.putText(
            frame,
            f"Movement: {movement_text}",
            (10, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            status_text,
            (10, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        if status_text == "INCORRECT":

            cv2.putText(
                frame,
                feedback_text,
                (10, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
        os.makedirs("output", exist_ok=True)

        live_data = {
            "movement": movement_text,
            "status": status_text,
            "feedback": feedback_text,
            "hip": int(hip_angle),
            "knee": int(knee_angle),
            "elbow": int(elbow_angle),
            "neck": int(neck_angle)
        }

        with open(
            "output/live_result.json",
            "w"
        ) as f:
            json.dump(
                live_data,
                f
            )

        cv2.imshow(
            "AI Pilates Instructor",
            frame
        )
        cv2.imwrite(
            "output/live_frame.jpg",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()