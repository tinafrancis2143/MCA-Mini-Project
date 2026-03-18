import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10
import matplotlib.pyplot as plt

from security_utils import text_to_bits,bits_to_text 

import builtins
builtins.tf = tf

def clip_pixels(x):
    return tf.clip_by_value(x, 0.0, 1.0)

print("Loading your trained AI model...")
model = load_model('stego_model_v4.keras',custom_objects={'tf': tf,'clip_by_value': tf.clip_by_value},safe_mode=False)
print("Model loaded! The brain is ready.")

#load cifar10 dataset

(_,_),(x_test,_) = cifar10.load_data()
x_test = x_test.astype("float32")/255.0

#picking a random image
cover_image = x_test[20]

# adding a batch dimension 'cause model expects a list of images ,even is it's list of one
# Shape changes from (32, 32, 3) -> (1, 32, 32, 3)
cover_input = np.expand_dims(cover_image,axis=0)  #axis=0 creates a fake batch of size 1

#defining secret text
secret_text = "mcacet"
print(f"Hiding Message: '{secret_text}'")
secret_bits = text_to_bits(secret_text)
secret_input = np.expand_dims(secret_bits,axis=0)

print("The AI is working...")

outputs = model.predict([cover_input,secret_input])

stego_image = outputs[0][0]
recovered_bits = outputs[1][0]

print("✅ Prediction complete!")

psnr_val = tf.image.psnr(cover_image, stego_image, max_val=1.0).numpy()
print(f"📊 Image Quality (PSNR): {psnr_val:.2f} dB")

extracted_data = recovered_bits
decoded_text = bits_to_text(extracted_data)

print("-" * 30)
print(f"🔓 RECOVERED TEXT: {decoded_text}")
print("-" * 30)

# --- DEBUGGING BLOCK ---
print("\n🔍 DIAGNOSTIC REPORT:")

# 1. Round the AI output to 0 or 1
rounded_bits = (extracted_data > 0.5).astype("float32")

# 2. Compare Input vs Output
# 'secret_bits' is what we put in. 'rounded_bits' is what came out.
errors = np.sum(secret_bits != rounded_bits)
total = 256
accuracy = 100 * (total - errors) / total

print(f"❌ Bit Errors: {int(errors)} / 256")
print(f"✅ Bit Accuracy: {accuracy:.2f}%")

# 3. Check the Length Header (First 8 bits)
# This tells us if the AI even understood how long the message is.
header_bits = rounded_bits[:8].astype(int)
header_byte = np.packbits(header_bits)[0]
print(f"📏 Detected Message Length: {header_byte} (Should be {len(secret_text)})")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.imshow(cover_image)
plt.title("Original Image")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(np.clip(stego_image, 0, 1)) # Remove batch dim to plot
plt.title(f"Stego Image (PSNR: {psnr_val:.2f}dB)")
plt.axis('off')

plt.show()