"""
Inventory Management using Multivariate Time Series Forecasting
Use Case: Inventory Level Forecasting with External Drivers

Forecast future inventory levels to support replenishment decisions.

Covers:
- Synthetic multivariate data generation
- Trend + multiple seasonalities
- 3 exogenous variables
- Seq2Seq LSTM (50 -> 10)
- TensorFlow/Keras
- Integrated Gradients explainability
- 3+ evaluation metrics
"""

# Inventory Management using Multivariate Time Series Forecasting
# Seq2Seq LSTM with Integrated Gradients Explainability

# 1. Imports
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

np.random.seed(42)
tf.random.set_seed(42)


# 2. Synthetic Inventory Data

n_steps = 2500
time = np.arange(n_steps)

# Trend
trend = 0.02 * time

# Seasonalities
weekly_seasonality = 3 * np.sin(2 * np.pi * time / 7)
yearly_seasonality = 6 * np.sin(2 * np.pi * time / 365)

# Exogenous variables
supplier_delay = np.random.uniform(0, 5, n_steps)
reorder_quantity = np.random.uniform(20, 100, n_steps)
promotion = np.random.binomial(1, 0.25, n_steps)

# Noise
noise = np.random.normal(0, 1.0, n_steps)

# Target
inventory_level = (
    500
    + trend
    - weekly_seasonality
    - yearly_seasonality
    - 10 * supplier_delay
    + 0.8 * reorder_quantity
    - 30 * promotion
    + noise
)

inventory_level = np.maximum(inventory_level, 0)

data = pd.DataFrame({
    "inventory_level": inventory_level,
    "supplier_delay": supplier_delay,
    "reorder_quantity": reorder_quantity,
    "promotion": promotion
})


# 3. Scaling and Windowing

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

INPUT_WINDOW = 50
OUTPUT_WINDOW = 10

def create_sequences(data, input_len, output_len):
    X, y = [], []
    for i in range(len(data) - input_len - output_len):
        X.append(data[i:i + input_len])
        y.append(data[i + input_len:i + input_len + output_len, 0])
    return np.array(X), np.array(y)

X, y = create_sequences(scaled_data, INPUT_WINDOW, OUTPUT_WINDOW)

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]


# 4. Seq2Seq LSTM Model

n_features = X.shape[2]

model = models.Sequential([
    layers.Input(shape=(INPUT_WINDOW, n_features)),
    layers.LSTM(64, return_sequences=False),
    layers.RepeatVector(OUTPUT_WINDOW),
    layers.LSTM(64, return_sequences=True),
    layers.TimeDistributed(layers.Dense(1))
])

model.compile(
    optimizer="adam",
    loss="mse"
)

model.summary()


# 5. Training

history = model.fit(
    X_train,
    y_train[..., np.newaxis],
    validation_split=0.1,
    epochs=30,
    batch_size=32,
    verbose=1
)


# 6. Forecasting & Inverse Scaling

y_pred = model.predict(X_test)

# Inverse scale inventory only
def inverse_inventory(scaled_inventory):
    dummy = np.zeros((scaled_inventory.shape[0], 4))
    dummy[:, 0] = scaled_inventory
    return scaler.inverse_transform(dummy)[:, 0]

y_test_inv = np.array([inverse_inventory(step) for step in y_test])
y_pred_inv = np.array([inverse_inventory(step.squeeze()) for step in y_pred])


# 7. Evaluation Metrics

rmse = np.sqrt(mean_squared_error(y_test_inv.flatten(), y_pred_inv.flatten()))
mae = mean_absolute_error(y_test_inv.flatten(), y_pred_inv.flatten())
mape = np.mean(
    np.abs((y_test_inv - y_pred_inv) / y_test_inv)
) * 100
r2 = r2_score(y_test_inv.flatten(), y_pred_inv.flatten())

print("\nEvaluation Metrics:")
print(f"RMSE : {rmse:.2f}")
print(f"MAE  : {mae:.2f}")
print(f"MAPE : {mape:.2f}%")
print(f"R²   : {r2:.3f}")


# 8. Integrated Gradients Explainability

def integrated_gradients(model, x, baseline=None, steps=50):
    if baseline is None:
        baseline = tf.zeros_like(x)

    x = tf.cast(x, tf.float32)
    baseline = tf.cast(baseline, tf.float32)

    interpolated = [
        baseline + (float(i) / steps) * (x - baseline)
        for i in range(steps + 1)
    ]

    grads = []
    for xi in interpolated:
        with tf.GradientTape() as tape:
            tape.watch(xi)
            preds = model(xi)
            target = tf.reduce_mean(preds)
        grads.append(tape.gradient(target, xi))

    avg_grads = tf.reduce_mean(tf.stack(grads), axis=0)
    ig = (x - baseline) * avg_grads
    return ig.numpy()

# Explain a single test sample
sample = X_test[0:1]
ig_attributions = integrated_gradients(model, sample)

feature_importance = np.mean(np.abs(ig_attributions), axis=(0, 1))

for name, score in zip(data.columns, feature_importance):
    print(f"{name:20s}: {score:.6f}")


# 9. Visualization

plt.figure(figsize=(10, 4))
plt.plot(y_test_inv[0], label="Actual")
plt.plot(y_pred_inv[0], label="Forecast")
plt.title("10-Step Inventory Forecast")
plt.xlabel("Forecast Horizon")
plt.ylabel("Inventory Level")
plt.legend()
plt.tight_layout()
plt.show()

