import os
import numpy as np
import tensorflow as tf
from django.shortcuts import render
from django.conf import settings
from PIL import Image
import security_utils

# 1. Global Model Loading
MODEL_PATH = os.path.join(settings.BASE_DIR, 'stego_model_v3.keras')
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'tf': tf}, safe_mode=False)

def home(request):
    return render(request, 'index.html')

def hide_content(request):
    """Encodes secret text into the top-left 32x32 patch of a high-res image"""
    if request.method == 'POST' and request.FILES.get('cover_image'):
        cover_file = request.FILES['cover_image']
        secret_text = request.POST.get('secret_text')
        
        # Consistent Key Handling (16-byte padding)
        key_bytes = request.POST.get('secret_key').strip().encode('utf-8')
        final_key = key_bytes.ljust(16, b'\0')[:16]

        # A. Process Full-Res Image
        original_img = Image.open(cover_file).convert('RGB')
        full_res_array = np.array(original_img)

        # C. Encrypt Text to Bits (We only need to do this math once!)
        secret_bits = security_utils.text_to_bits(secret_text, final_key)
        bits_input = np.expand_dims(secret_bits, axis=0)

        # B, D, & E Combined: Multi-Patch Processing
        width, height = original_img.size
        
        # Define 4 safe coordinates (padding 10 pixels from the edges)
        positions = [
            (10, 10),                                     # Top-Left
            (10, width - 42),                             # Top-Right
            (height - 42, 10),                            # Bottom-Left
            (height - 42, width - 42)                     # Bottom-Right
        ]

        # Process each patch individually so the AI blends the text into the local background
        for top, left in positions:
            # 1. Extract the specific 32x32 patch for this corner
            patch = original_img.crop((left, top, left + 32, top + 32)) 
            patch_array = np.array(patch).astype('float32') / 255.0
            patch_input = np.expand_dims(patch_array, axis=0)

            # 2. Run AI Inference (The AI learns to hide the data inside THESE specific pixels)
            predictions = model.predict([patch_input, bits_input])
            stego_patch = np.clip(predictions[0][0], 0, 1)
            stego_patch_8bit = np.round(stego_patch * 255).astype(np.uint8)

            # 3. Re-stitch the newly generated patch back into its exact location
            full_res_array[top:top+32, left:left+32, :] = stego_patch_8bit

        # Finalize the image
        stego_final = Image.fromarray(full_res_array)
        
        output_filename = 'stego_full_res.png'
        save_path = os.path.join(settings.MEDIA_ROOT, output_filename)
        stego_final.save(save_path, format='PNG') # Force PNG format

        stego_url = f"{settings.MEDIA_URL}{output_filename}"
        return render(request, 'hide_result.html', {'stego_url': stego_url})

    return render(request, 'hide.html')

def extract_content(request):
    """Extracts and Decrypts hidden message using the best available patch"""
    if request.method == 'POST' and request.FILES.get('stego_image'):
        try:
            stego_file = request.FILES['stego_image']
            key_bytes = request.POST.get('secret_key').strip().encode('utf-8')
            final_key = key_bytes.ljust(16, b'\0')[:16]

            img = Image.open(stego_file).convert('RGB')
            width, height = img.size
            
            # Exact coordinates from your hide_content logic
            positions = [
                (10, 10),                        # Top-Left
                (10, width - 42),                # Top-Right
                (height - 42, 10),               # Bottom-Left
                (height - 42, width - 42)        # Bottom-Right
            ]
            
            decoder = model.get_layer("Decoder")
            
            best_message = "Decryption failed. Data might be too corrupted."
            found_valid = False

            for top, left in positions:
                try:
                    # 1. Extract and Normalize
                    patch = img.crop((left, top, left + 32, top + 32))
                    patch_array = np.array(patch).astype('float32') / 255.0
                    patch_input = np.expand_dims(patch_array, axis=0)

                    # 2. AI Prediction
                    extract_preds = decoder.predict(patch_input, verbose=0)
                    extracted_bits = extract_preds[0]
                    
                    # 3. Convert to Bits (0 or 1)
                    quantized_bits = (extracted_bits > 0.5).astype(int)
                    
                    # 4. Attempt Decryption
                    # We call bits_to_text and see if it looks like real data
                    raw_text = security_utils.bits_to_text(quantized_bits, final_key)
                    
                    # If we got a result that isn't the "Error" string, we take it!
                    if raw_text and "Error" not in raw_text and "Garbage" not in raw_text:
                        best_message = raw_text.strip()
                        found_valid = True
                        break # Stop at the first successful patch!

                except Exception:
                    continue

            decoded_text = best_message

        except Exception as e:
            decoded_text = f"Extraction Error: {str(e)}"

        return render(request, 'extract_result.html', {'decoded_text': decoded_text})

    return render(request, 'extract.html')