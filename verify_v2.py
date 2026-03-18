#-------------MODEL EVALUATION AND VISUAL DIAGNOSTIC---------------#

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

import builtins
builtins.tf = tf 

# 2. Define a wrapper to help Keras identify the operation
def clip_pixels(x):
    return tf.clip_by_value(x, 0.0, 1.0)

MODEL_PATH = 'stego_model_v4.keras'
NUM_TESTS = 100

print(f"⏳ Loading V4 Model from '{MODEL_PATH}'...")
model = load_model(MODEL_PATH, custom_objects={'tf': tf}, safe_mode=False)

(_, _), (x_test, _) = cifar10.load_data()
x_test = x_test.astype('float32') / 255.0

print(f"🚀 Running Accuracy Test on {NUM_TESTS} images...")

total_bit_errors = 0
total_bits = 0
perfect_recoveries = 0

for i in range(NUM_TESTS):
    cover = x_test[i]
    cover_input = np.expand_dims(cover, axis=0)
    
    secret = np.random.randint(0, 2, size=(1, 256))
    
    predictions = model.predict([cover_input, secret], verbose=0)
    stego_img = predictions[0][0]
    recovered_secret = predictions[1][0]
    
    recovered_bits = (recovered_secret > 0.5).astype(int)
    original_bits = secret[0]
    
    errors = np.sum(np.abs(recovered_bits - original_bits))
    
    total_bit_errors += errors
    total_bits += 256
    
    if errors == 0:
        perfect_recoveries += 1

accuracy = 100 * (1 - (total_bit_errors / total_bits))

print("\n" + "="*50)
print(f"🏆 V4 MODEL PERFORMANCE REPORT")
print("="*50)
print(f"✅ Bit Accuracy:      {accuracy:.4f}%")
print(f"✅ Perfect Messages:  {perfect_recoveries} / {NUM_TESTS}")
print(f"❌ Total Bit Errors:  {total_bit_errors} / {total_bits}")
print("="*50)

if accuracy > 99.0:
    print("✨ STATUS: EXCELLENT. The message is safe.")
else:
    print("⚠️ STATUS: WARNING. Message loss detected.")

print("\n📸 Generating 'comparison_v2.png'...")
idx = 42
cover = x_test[idx]
cover_input = np.expand_dims(cover, axis=0)
secret = np.random.randint(0, 2, size=(1, 256))

outputs = model.predict([cover_input, secret], verbose=0)
stego = outputs[0][0]

plt.figure(figsize=(10, 5))
plt.subplot(1, 3, 1)
plt.title("Original (Cover)")
plt.imshow(cover)
plt.axis('off')

plt.subplot(1, 3, 2)
plt.title(f"Stego (Hidden Data)\nPSNR: {tf.image.psnr(cover, stego, max_val=1.0):.2f} dB")
plt.imshow(stego)
plt.axis('off')

plt.subplot(1, 3, 3)
plt.title("Difference (x10)")
diff = np.abs(cover - stego) * 10
plt.imshow(diff)
plt.axis('off')

plt.savefig("comparison_v3.png")
print("✅ Saved! Open 'comparison_v2.png' to see the difference.")
plt.show()