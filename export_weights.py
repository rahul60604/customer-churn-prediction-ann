import tensorflow as tf
import numpy as np

# Load trained ANN model
model = tf.keras.models.load_model("model/churn_ann.keras")

# Extract Dense layer weights
weights = {}

dense_count = 0

for layer in model.layers:

    if isinstance(layer, tf.keras.layers.Dense):

        w, b = layer.get_weights()

        weights[f"W{dense_count}"] = w
        weights[f"b{dense_count}"] = b

        dense_count += 1

# Save weights
np.savez("model/ann_weights.npz", **weights)

print("ANN weights exported successfully!")
print("Dense layers:", dense_count)
print("File saved: model/ann_weights.npz")