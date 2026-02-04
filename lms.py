import serial
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import time

# --- NLMS-ALE parameters ---
FILTER_LEN = 32   # Typical: 16–64
MU = 0.05         # Step size (0.01–0.1 is common)
DELAY = 2         # Delay (1–2 for ECG mains noise cancellation)

# --- Configuration ---
SERIAL_PORT = 'COM3'   # Change this to match your Arduino port
BAUD_RATE = 9600
PLOT_WINDOW_SIZE = 500
FILE_NAME = "lms_output.csv"   # 🔹 File to store LMS results

print(f"Connecting to {SERIAL_PORT}...")

ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
ser.flush()
print("✅ Connected!")

# Reset output file at the start (fresh run)
with open(FILE_NAME, "w") as f:
    f.write("raw_ecg,lms_output\n")

# Buffers
raw_buffer = deque([0] * PLOT_WINDOW_SIZE, maxlen=PLOT_WINDOW_SIZE)
nlms_buffer = deque([0] * PLOT_WINDOW_SIZE, maxlen=PLOT_WINDOW_SIZE)

# --- NLMS-ALE engine ---
ale_weights = np.zeros(FILTER_LEN)
delay_buffer = deque([0] * (FILTER_LEN + DELAY), maxlen=FILTER_LEN + DELAY)

def nlms_ale_update(x):
    # x: current ECG value
    delay_buffer.append(x)

    # Reference vector: delayed samples
    ref = np.array([delay_buffer[-(DELAY + k)] for k in range(FILTER_LEN)])

    # Prediction (estimated noise)
    y = np.dot(ale_weights, ref)

    # Error (cleaned ECG)
    e = x - y

    # Normalization term
    norm = np.dot(ref, ref) + 1e-8

    # Weights update
    ale_weights[:] += (MU * e * ref) / norm

    return e  # ✅ return cleaned ECG, not y

# --- Matplotlib Setup ---
plt.ion()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
line_raw, = ax1.plot(range(PLOT_WINDOW_SIZE), raw_buffer, 'r-', alpha=0.5, label='Raw ECG')
line_nlms, = ax2.plot(range(PLOT_WINDOW_SIZE), nlms_buffer, 'g-', label='NLMS-ALE Cleaned ECG')

ax1.set_title('Real-time ECG Signal Processing')
ax1.set_ylabel('Raw Value')
ax2.set_ylabel('LMS Output')
ax2.set_xlabel('Time (samples)')
ax1.legend()
ax2.legend()

# Auto-adjust y-limits instead of fixed 0–1024
ax1.set_ylim(-200, 1200)
ax2.set_ylim(-200, 1200)
plt.tight_layout()

print("Starting NLMS-ALE filtering. Press Ctrl+C to stop.")

try:
    while True:
        if ser.in_waiting > 0:
            raw_data = ser.readline().decode('utf-8', errors='ignore').strip()
            if raw_data == '!':
                continue
            try:
                raw_value = int(raw_data)
            except ValueError:
                continue

            # Adaptive filtering (NLMS-ALE)
            filtered_value = nlms_ale_update(raw_value)

            # 🔹 Save raw + LMS output to CSV for Kalman
            with open(FILE_NAME, "a") as f:
                f.write(f"{raw_value},{filtered_value}\n")

            # Update buffers
            raw_buffer.append(raw_value)
            nlms_buffer.append(filtered_value)

            # Update plots (both x and y for scrolling)
            line_raw.set_xdata(range(len(raw_buffer)))
            line_raw.set_ydata(raw_buffer)

            line_nlms.set_xdata(range(len(nlms_buffer)))
            line_nlms.set_ydata(nlms_buffer)

            plt.pause(0.01)
        else:
            time.sleep(0.001)

except KeyboardInterrupt:
    print("Stopping...")
    ser.close()
    plt.close('all')