import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, 
    median_absolute_error, 
    mean_absolute_error, 
    mean_squared_error, 
    mean_squared_log_error,
    confusion_matrix, 
    classification_report, 
    accuracy_score
)
from sklearn.linear_model import LinearRegression, LogisticRegression

import warnings
warnings.filterwarnings('ignore')

# Set your data file path
filename = "C:/Users/bagia/OneDrive/Desktop/ecg-monitoring/ecg.csv"  # Change to your path if needed
file = pd.read_csv(filename, header=None)

# Data preparation
data = file.iloc[:, 0:len(file.columns) - 1]
labels = file.iloc[:, len(file.columns) - 1]

# Choose a random ECG signal for plotting
signal = data.iloc[np.random.randint(0, len(data))].tolist()
plt.figure(figsize=(15, 7))
plt.plot(signal)
plt.title('ECG Signal')
plt.grid(True)
plt.show()

signal = pd.Series(signal)

def moving_average(series, n):
    "Calculate average of last n observations"
    return np.average(series[-n:])

def plotMovingAverage(series, window, plot_intervals=False, scale=1.96, plot_anomalies=False):
    rolling_mean = series.rolling(window=window).mean()
    plt.figure(figsize=(15,5))
    plt.title("Moving average\n window size = {}".format(window))
    plt.plot(rolling_mean, "g", label="Rolling mean trend")
    if plot_intervals:
        mae = mean_absolute_error(series[window:], rolling_mean[window:])
        deviation = np.std(series[window:] - rolling_mean[window:])
        lower_bond = rolling_mean - (mae + scale * deviation)
        upper_bond = rolling_mean + (mae + scale * deviation)
        plt.plot(upper_bond, "r--", label="Upper/Lower Bond")
        plt.plot(lower_bond, "r--")
        if plot_anomalies:
            anomalies = ((series < lower_bond) | (series > upper_bond))
            plt.plot(series[anomalies], "ro", markersize=10)
    plt.plot(series[window:], label="Actual values")
    plt.legend(loc="upper left")
    plt.grid(True)

plotMovingAverage(signal, 4)
plotMovingAverage(signal, 12)
plotMovingAverage(signal, 4, plot_intervals=True)

def weighted_average(series, weights):
    result = 0.0
    for n in range(len(weights)):
        result += series.iloc[-n-1] * weights[n]
    return float(result)

def exponential_smoothing(series, alpha):
    result = [series[0]]
    for n in range(1, len(series)):
        result.append(alpha * series[n] + (1 - alpha) * result[n-1])
    return result

def plotExponentialSmoothing(series, alphas):
    plt.figure(figsize=(15, 7))
    for alpha in alphas:
        plt.plot(exponential_smoothing(series, alpha), label=f"Alpha {alpha}")
    plt.plot(series.values, "c", label="Actual")
    plt.legend(loc="best")
    plt.title("Exponential Smoothing")
    plt.grid(True)

plotExponentialSmoothing(signal, [0.1, 0.3, 0.7])

plt.hist(signal)
plt.title('Histogram of ECG Signal')
plt.show()

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.25, shuffle=True)

# Linear Regression (for illustration, not ideal for classification)
lr_model = LinearRegression()
lr_model.fit(x_train, y_train)
lr_pred = lr_model.predict(x_test)
lr_pred_binary = (lr_pred >= 0.5).astype(int)
accuracy_lr = accuracy_score(y_test, lr_pred_binary)

print(f"Linear Regression Accuracy: {accuracy_lr}")
print("Classification Report for Linear Regression:")
print(classification_report(y_test, lr_pred_binary))
print("Confusion Matrix for Linear Regression:")
print(confusion_matrix(y_test, lr_pred_binary))

# Also: Logistic Regression (recommended for classification tasks)
log_model = LogisticRegression()
log_model.fit(x_train, y_train)
log_pred = log_model.predict(x_test)
accuracy_log = accuracy_score(y_test, log_pred)
print(f"\nLogistic Regression Accuracy: {accuracy_log}")
print("Classification Report for Logistic Regression:")
print(classification_report(y_test, log_pred))
print("Confusion Matrix for Logistic Regression:")
print(confusion_matrix(y_test, log_pred))


# Save the trained Logistic Regression model to a file
model_filename = 'trained_ecg_model.pkl'
joblib.dump(log_model, model_filename)
print(f"Model saved as {model_filename}")
