import subprocess
import time
import webbrowser

# Jalankan webcam AI
webcam_process = subprocess.Popen(
    ["python", "webcam_pilates_instructor.py"]
)

# Tunggu sebentar
time.sleep(3)

# Jalankan Streamlit
streamlit_process = subprocess.Popen(
    ["streamlit", "run", "app.py"]
)

# Tunggu streamlit hidup
time.sleep(5)

# Buka browser otomatis
webbrowser.open(
    "http://localhost:8501"
)

# Jaga program tetap hidup
try:
    webcam_process.wait()
    streamlit_process.wait()

except KeyboardInterrupt:

    webcam_process.kill()
    streamlit_process.kill()