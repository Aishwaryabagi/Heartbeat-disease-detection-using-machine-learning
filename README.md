# ❤️ Heart Disease Detection using Hardware & Machine Learning

## 📌 Project Overview

This project focuses on **early detection of abnormal heartbeats and potential heart disease** by combining **hardware-based signal acquisition** with **machine learning analysis**. Real-time heartbeat signals are collected using sensors, processed to remove noise, and compared with standard datasets to identify abnormalities.

The system is designed to assist in **early diagnosis**, continuous monitoring, and visualization of heart health indicators.

---

## 🎯 Objectives

* Capture real-time heartbeat signals using hardware sensors
* Remove noise from raw ECG/heartbeat signals
* Detect abnormal heartbeat patterns using ML algorithms
* Compare patient data with normal datasets
* Visualize results through a user-friendly web interface

---

## 🧠 Technologies Used

### 🔹 Hardware

* Heartbeat / ECG Sensor
* Microcontroller (Arduino / ESP32)
* Connecting wires & power supply

### 🔹 Software & Tools

* Python
* Machine Learning
* Signal Processing
* Flask (Web Framework)
* HTML, CSS, JavaScript (Frontend)
* Kaggle Dataset (Normal ECG Data)

---

## ⚙️ Algorithms & Techniques

* **Kalman Filter** – for noise reduction and signal smoothing
* **Least Mean Square (LMS) Algorithm** – for adaptive filtering
* **Machine Learning Models** – for abnormal heartbeat classification
* Feature extraction from ECG/heartbeat signals

---

## 🏗️ System Architecture

1. Heartbeat sensor collects raw signal data
2. Microcontroller sends data to the system
3. Signal preprocessing (noise removal & normalization)
4. Feature extraction from processed signals
5. ML model compares input with normal dataset
6. Result displayed on web dashboard

---

## 📊 Features

* Real-time heartbeat monitoring
* Noise-free signal visualization
* Abnormal heartbeat detection
* Comparison with standard ECG data
* Web-based result display

---

## 🖥️ Web Interface

* Displays heartbeat waveform
* Shows classification result (Normal / Abnormal)
* Simple and interactive UI

---

## 🚀 How to Run the Project

1. Clone the repository

   ```bash
   git clone https://github.com/your-username/heart-disease-detection.git
   ```

2. Install required dependencies

   ```bash
   pip install -r requirements.txt
   ```

3. Connect the hardware sensor to the microcontroller

4. Run the Flask application

   ```bash
   python app.py
   ```

5. Open browser and go to

   ```
   http://127.0.0.1:5000/
   ```

---

## 📈 Dataset

* Normal ECG/heartbeat dataset collected from **Kaggle**
* Used as a reference for comparison and model training

---

## 🔮 Future Enhancements

* Integration with mobile application
* Cloud-based data storage
* AI-based prediction with deep learning
* Alert system for emergency cases

---

## 👩‍💻 Author

**Aishwarya Bagi**
Engineering Student | Machine Learning & AI Enthusiast

---

## 📄 License

This project is for academic and educational purposes only.

---

✨ *Early detection saves lives — technology makes it possible.*
