import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Add current directory to path so it finds security_utils
sys.path.append(os.getcwd())
import security_utils

# 1. Load the Model
print("Loading Model...")
model = load_model('stego_model_v3.keras', safe_mode=False)
decoder = model.get_layer("Decoder") 

# 2. Configuration (Must match your UI inputs!)
secret_text = "secret123"
secret_key = b'1' 
final_key = secret_key.ljust(16, b'\0')[:16]
original_bits = security_utils.text_to_bits(secret_text, final_key)

# 3. Path to the image
image_path = 'attack_jpeg.jpg' 

try:
    img = Image.open(image_path).convert('RGB')
    width, height = img.size
    
    # THE 4 COORDINATES FROM YOUR VIEWS.PY
    positions = [
        (10, 10),                        # Top-Left
        (10, width - 42),                # Top-Right
        (height - 42, 10),               # Bottom-Left
        (height - 42, width - 42)        # Bottom-Right
    ]

    print(f"Analyzing {image_path}. Checking 4 corners...")

    for i, (top, left) in enumerate(positions):
        # Extract 32x32 patch
        patch = img.crop((left, top, left + 32, top + 32))
        patch_array = np.array(patch).astype('float32') / 255.0
        patch_input = np.expand_dims(patch_array, axis=0)

        # AI Extraction
        extract_preds = decoder.predict(patch_input, verbose=0)
        extracted_bits = extract_preds[0]
        
        # Accuracy Check
        rounded_bits = (extracted_bits > 0.5).astype(int)
        errors = np.sum(original_bits != rounded_bits)
        accuracy = 100 * (256 - errors) / 256
        
        # Try to decrypt
        msg = security_utils.bits_to_text(rounded_bits, final_key)
        
        print(f"Patch {i+1} ({top},{left}): {accuracy:.2f}% Accuracy | Msg: {msg[:15]}...")

except Exception as e:
    print(f"❌ Error: {e}")
    print("Make sure you are running this from C:\\Users\\tinaf\\Desktop\\steganography\\")