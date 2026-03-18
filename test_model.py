import tensorflow as tf
import numpy as np
from tensorflow.keras.datasets import cifar10

# 1. FORCE 'tf' into the global scope so the Lambda layer can find it
import builtins
builtins.tf = tf 

# 2. Define a wrapper to help Keras identify the operation
def clip_pixels(x):
    return tf.clip_by_value(x, 0.0, 1.0)

# 3. Load the model with all possible name mappings
full_model = tf.keras.models.load_model(
    "stego_model_v4.keras",
    custom_objects={'tf': tf, 'clip_by_value': tf.clip_by_value},
    compile=False,
    safe_mode=False
)

print("Model loaded successfully!")

# 4. Load and normalize test data
(_, _), (x_test, _) = cifar10.load_data()
x_test = x_test.astype("float32") / 255.0

# 5. Prepare random messages for the 10,000 images
test_messages = np.random.randint(0, 2, size=(len(x_test), 256)).astype("float32")

# 6. Run Prediction
print("Running prediction on 10,000 images... Please wait.")
stego_preds, message_preds = full_model.predict([x_test, test_messages], batch_size=64)

# 7. Calculate and Print Accuracy
predicted_bits = (message_preds > 0.5).astype("float32")
test_bit_accuracy = np.mean(predicted_bits == test_messages)

print("-" * 40)
print(f"FINAL TEST BIT ACCURACY: {test_bit_accuracy * 100:.6f}%")
print("-" * 40)