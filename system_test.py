import os
import numpy as np
import tensorflow as tf
from PIL import Image
import security_utils
from tensorflow.keras.datasets import cifar10


#configuration
MODEL_PATH = 'stego_model_v2.keras'
TEST_IMAGE = 'cover.png'
SECRET_MESSAGE = "ragdeep"
SECRET_KEY = "1234".encode('utf-8').ljust(16, b'\0')[:16]

#load model
print("--- Loading Model ---")
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'tf': tf}, safe_mode=False)

def run_test():
    # hiding
    print(f"\n--- Phase 1: Hiding '{SECRET_MESSAGE}' ---")
    img = Image.open(TEST_IMAGE).convert('RGB').resize((32, 32))
    img_array = np.array(img).astype('float32') / 255.0
    img_input = np.expand_dims(img_array, axis=0)

    secret_bits = security_utils.text_to_bits(SECRET_MESSAGE, SECRET_KEY)
    bits_input = np.expand_dims(secret_bits, axis=0)

    preds = model.predict([img_input, bits_input])
    stego_output = preds[0][0]

    stego_patch_8bit = np.round(np.clip(stego_output, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(stego_patch_8bit).save('temp_stego_test.png')
    print("💾 Saved as 'temp_stego_test.png'")

    #extraction
    print("\n--- Phase 2: Extracting ---")
    saved_img = Image.open('temp_stego_test.png').convert('RGB')
    stego_array = np.array(saved_img).astype('float32') / 255.0
    stego_input = np.expand_dims(stego_array, axis=0)

    decoder = model.get_layer("Decoder")

    # We use the 'decoder' you extracted, NOT the main 'model'
    extract_preds = decoder.predict(stego_input)
    
    # The decoder only outputs one thing (the bits), so we just grab index 0
    recovered_bits = extract_preds[0]

    
    #verification
    print("\n--- Phase 3: Results ---")
    binary_bits = (recovered_bits > 0.5).astype(int)
    print(f"Raw Bits (First 10): {binary_bits[:10]}")

    original_bits = security_utils.text_to_bits(SECRET_MESSAGE, SECRET_KEY)
    bit_errors = np.sum(binary_bits != original_bits)
    print(f"Bit Errors: {bit_errors}")
    
    try:
        decoded_text = security_utils.bits_to_text(binary_bits, SECRET_KEY)
        decoded_text = decoded_text.strip('\x00')
        if decoded_text == SECRET_MESSAGE:
            print(f"✅ MATCH FOUND! Recovered: {decoded_text}")
        else:
            print(f"❌ MISMATCH! Recovered: {decoded_text}")
    except Exception as e:
        print(f"FAILED! Decryption Error: {e}")

if __name__ == "__main__":
    run_test()