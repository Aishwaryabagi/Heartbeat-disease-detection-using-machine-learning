import serial
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import time
import csv

# ---------------- Configuration ----------------
SERIAL_PORT = 'COM3'
BAUD_RATE = 9600
PLOT_WINDOW_SIZE = 500
FILE_NAME = "kalman.csv"

# ---------------- Kalman Parameters ----------------
dt = 1.0
A = np.array([[1, dt], [0, 1]])
H = np.array([[1, 0]])
Q = np.array([[1.0, 0], [0, 1.0]])
R = np.array([[50.0]])
x_hat = np.array([[0.0], [0.0]])
P = np.eye(2) * 100.0

# ---------------- Buffers ----------------
lms_buffer = deque([0]*PLOT_WINDOW_SIZE, maxlen=PLOT_WINDOW_SIZE)
kalman_buffer = deque([0]*PLOT_WINDOW_SIZE, maxlen=PLOT_WINDOW_SIZE)

# ---------------- Kalman Filter ----------------
def kalman_update(z):
    global x_hat, P
    x_pred = A @ x_hat
    P_pred = A @ P @ A.T + Q
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    y = np.array([[z]]) - H @ x_pred
    x_hat = x_pred + K @ y
    P[:] = (np.eye(2) - K @ H) @ P_pred
    return float(x_hat[0])

# ---------------- Matplotlib Setup ----------------
plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
line_lms, = ax1.plot(lms_buffer, 'g-', alpha=0.7, label='LMS Input')
line_kalman, = ax2.plot(kalman_buffer, 'b-', linewidth=1.2, label='2-State Kalman Output')

ax1.set_ylim(-200, 1200)
ax2.set_ylim(-200, 1200)
ax1.legend(); ax2.legend()
ax1.set_ylabel('LMS Value')
ax2.set_ylabel('Kalman Value')
ax2.set_xlabel('Time (samples)')
plt.tight_layout()

# ---------------- Serial Init ----------------
print(f"Connecting to {SERIAL_PORT}...")
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
time.sleep(2)
print("✅ Connected!")

# Open CSV once (not inside loop)
with open(FILE_NAME, "w", newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(["lms_input", "kalman_output"])

    print("Starting real-time Kalman filtering... Press Ctrl+C to stop.")
    try:
        while True:
            if ser.in_waiting:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                if not line:
                    continue
                try:
                    lms_val = int(line)
                except ValueError:
                    continue

                # Apply Kalman filter
                kalman_val = kalman_update(lms_val)

                # Save in buffer and file
                lms_buffer.append(lms_val)
                kalman_buffer.append(kalman_val)
                writer.writerow([lms_val, kalman_val])

                # Update plot
                line_lms.set_ydata(lms_buffer)
                line_kalman.set_ydata(kalman_buffer)

                ax1.relim(); ax1.autoscale_view()
                ax2.relim(); ax2.autoscale_view()

                plt.pause(0.001)
            else:
                time.sleep(0.001)
    except KeyboardInterrupt:
        print("⛔ Stopping...")
        ser.close()
        plt.close('all')
    
