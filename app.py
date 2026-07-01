

import streamlit as st
import json
import time
import os

# ==================================
# PAGE CONFIG
# ==================================

st.set_page_config(
    page_title="AI Pilates Instructor",
    layout="wide"
)

# ==================================
# STYLE
# ==================================

st.markdown("""
<style>

.stApp{
    background:#FFF8FB;
}

.block-container{
    padding-top:2rem;
}

.title{
    font-size:42px;
    font-weight:700;
    color:#3A3A3A;
}

.card{
    background:white;
    padding:20px;
    border-radius:20px;
    border:1px solid #F4DCE5;
    box-shadow:0px 4px 20px rgba(0,0,0,0.05);
}

.metric-card{
    background:white;
    padding:15px;
    border-radius:15px;
    border:1px solid #F4DCE5;
    text-align:center;
}

.correct{
    color:#2E7D32;
    font-weight:bold;
}

.incorrect{
    color:#C62828;
    font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# HEADER
# ==================================

st.markdown(
    "<div class='title'>AI Pilates Instructor Dashboard</div>",
    unsafe_allow_html=True
)

st.write(
    "Real-time monitoring from OpenCV + MediaPipe + Random Forest"
)

st.divider()

# ==================================
# PLACEHOLDER
# ==================================

placeholder = st.empty()

# ==================================
# AUTO REFRESH
# ==================================

while True:

    with placeholder.container():

        try:

            if os.path.exists(
                "output/live_result.json"
            ):

                with open(
                    "output/live_result.json",
                    "r"
                ) as f:

                    data = json.load(f)
                    score = 95

                    if data["status"] == "INCORRECT":
                        score = 60

            else:

                data = {
                    "movement":"Waiting...",
                    "status":"Waiting...",
                    "feedback":"Waiting...",
                    "hip":0,
                    "knee":0,
                    "elbow":0,
                    "neck":0
                }

                score = 0

            m1,m2,m3,m4,m5 = st.columns(5)

            with m1:

                st.metric(
                    "Movement",
                    data["movement"]
                )

            with m2:

                st.metric(
                    "Status",
                    data["status"]
                )

            with m3:

                st.metric(
                    "Accuracy",
                    f"{score}%"
                )

            with m4:

                st.metric(
                    "Feedback",
                    data["feedback"]
                )

            with m5:

                muscle_map = {

                    "Pelvic Curl":"Core, Glutes",
                    "Single Leg Stretch":"Core, Hip Flexor",
                    "Leg Circle":"Core, Hip",
                    "The 100":"Core",
                    "Plank Leg Lift":"Core, Glutes, Shoulder"
                }

                st.metric(
                    "Target Muscle",
                    muscle_map.get(
                        data["movement"],
                        "-"
                    )
                )

            st.divider()

            left,right = st.columns([2,1])

            # ==========================
            # LEFT PANEL
            # ==========================

            with left:

                st.markdown(
                    """
                    <div class='card'>
                    <h3>Live Camera Feed</h3>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if os.path.exists(
                    "output/live_frame.jpg"
                ):

                    st.image(
                        "output/live_frame.jpg",
                        use_container_width=True
                    )

                st.write("")

                a,b,c,d = st.columns(4)

                a.metric(
                    "Hip Angle",
                    data["hip"]
                )

                b.metric(
                    "Knee Angle",
                    data["knee"]
                )

                c.metric(
                    "Elbow Angle",
                    data["elbow"]
                )

                d.metric(
                    "Neck Angle",
                    data["neck"]
                )

            # ==========================
            # RIGHT PANEL
            # ==========================

            with right:

                st.subheader(
                    "Movement"
                )

                st.info(
                    data["movement"]
                )

                st.subheader(
                    "Status"
                )

                if data["status"] == "CORRECT":

                    st.success(
                        data["status"]
                    )

                else:

                    st.error(
                        data["status"]
                    )

                st.subheader(
                    "Accuracy"
                )

                st.metric(
                    "Current Score",
                    f"{score}%"
                )

                st.subheader(
                    "Feedback"
                )

                st.warning(
                    data["feedback"]
                )

                st.subheader(
                    "Target Muscle"
                )

                muscle_map = {

                    "Pelvic Curl":
                    "Core, Glutes",

                    "Single Leg Stretch":
                    "Core, Hip Flexor",

                    "Leg Circle":
                    "Core, Hip",

                    "The 100":
                    "Core",

                    "Plank Leg Lift":
                    "Core, Glutes, Shoulder"
                }

                st.write(

                    muscle_map.get(
                        data["movement"],
                        "-"
                    )

                )

        except Exception as e:

            st.error(e)

    time.sleep(1)