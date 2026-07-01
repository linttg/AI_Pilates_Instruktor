# 🧘 AI Personal Trainer Mat Pilates

## 📌 Deskripsi Proyek

AI Personal Trainer Mat Pilates merupakan aplikasi berbasis Computer Vision dan Machine Learning yang mampu mengenali gerakan Pilates secara real-time menggunakan webcam.

Sistem memanfaatkan MediaPipe Pose Estimation untuk mendeteksi 33 titik landmark tubuh, kemudian melakukan feature engineering dengan menghitung sudut sendi utama (hip, knee, elbow, dan neck angle). Fitur tersebut digunakan sebagai input model Random Forest untuk mengklasifikasikan gerakan Pilates dan memberikan umpan balik otomatis mengenai postur pengguna.

---

## 🎯 Tujuan Proyek

- Mengembangkan sistem AI yang mampu mengenali gerakan Pilates secara real-time.
- Memberikan evaluasi postur secara otomatis.
- Membantu pengguna melakukan latihan Pilates dengan teknik yang lebih tepat.
- Mengintegrasikan Computer Vision, Machine Learning, dan Dashboard Interaktif dalam satu aplikasi.

---

## 🛠️ Teknologi yang Digunakan

- Python
- OpenCV
- MediaPipe
- NumPy
- Pandas
- Scikit-Learn
- Streamlit
- Joblib

---

## 📂 Struktur Proyek

```text
AI_PERSONAL_TRAINER_MAT_PILATES
│
├── app.py
├── main.py
├── webcam_pilates_instructor.py
│
├── extract_dataset.py
├── generate_angles.py
├── extract_movement_dataset.py
├── eda.py
├── train_random_forest.py
├── train_movement_model.py
├── hpt.py
├── save_model.py
│
├── pilates_processor.py
│
├── output/
│   ├── pilates_movement_dataset.csv
│   ├── pilates_movement_model.pkl
│   ├── class_distribution.png
│   ├── heatmap.png
│   ├── hip_angle.png
│   └── knee_angle.png
│
├── video/
│
├── archive/
│
└── tests_camera/
```

---

## 🔄 Workflow Sistem

### 1. Data Collection

Video gerakan Pilates dikumpulkan dan digunakan sebagai sumber data.

### 2. Pose Estimation

MediaPipe Pose digunakan untuk mendeteksi landmark tubuh.

```text
Video
    ↓
MediaPipe Pose
    ↓
33 Body Landmarks
```

### 3. Feature Engineering

Landmark tubuh diubah menjadi fitur biomekanik:

- Hip Angle
- Knee Angle
- Elbow Angle
- Neck Angle

```text
Landmark
    ↓
Joint Angle Calculation
    ↓
Feature Dataset
```

### 4. Dataset Creation

Dataset akhir dibuat menggunakan:

```text
extract_movement_dataset.py
```

Output:

```text
output/pilates_movement_dataset.csv
```

---

### 5. Exploratory Data Analysis (EDA)

Analisis data dilakukan menggunakan:

```text
eda.py
```

Visualisasi yang dihasilkan:

- Distribusi Hip Angle
- Distribusi Knee Angle
- Distribusi Kelas Gerakan
- Correlation Heatmap

---

### 6. Model Training

Model yang digunakan:

```text
Random Forest Classifier
```

Training dilakukan menggunakan:

```text
train_movement_model.py
```

Output:

```text
output/pilates_movement_model.pkl
```

---

### 7. Hyperparameter Tuning

Optimasi model dilakukan menggunakan:

```text
GridSearchCV
```

File:

```text
hpt.py
```

Parameter yang dioptimasi:

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf

---

### 8. Real-Time Inference

Saat aplikasi berjalan:

```text
Webcam
    ↓
MediaPipe
    ↓
Angle Extraction
    ↓
Random Forest
    ↓
Movement Classification
    ↓
Posture Evaluation
    ↓
Feedback
```

---

### 9. Dashboard Deployment

Dashboard dibuat menggunakan Streamlit.

Menampilkan:

- Live Camera Feed
- Predicted Movement
- Status (Correct / Incorrect)
- Feedback
- Target Muscle
- Joint Angles

---

## 🏋️ Gerakan Pilates yang Didukung

1. Pelvic Curl
2. Single Leg Stretch
3. Leg Circle
4. The 100
5. Plank Leg Lift

---

## 📊 Hasil Model

Model Random Forest berhasil mengklasifikasikan gerakan Pilates menggunakan empat fitur sudut utama:

- Hip Angle
- Knee Angle
- Elbow Angle
- Neck Angle

Evaluasi dilakukan menggunakan:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## 🚀 Menjalankan Aplikasi

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Jalankan Sistem

```bash
python main.py
```

Sistem akan:

1. Menjalankan webcam AI
2. Menjalankan dashboard Streamlit
3. Membuka browser otomatis

---

## 👩‍💻 Pengembang

Retno Lintang

Master of Business Administration (MBA)
Institut Teknologi Bandung

Background:
- Physics
- Data Science
- Machine Learning
- Artificial Intelligence

---