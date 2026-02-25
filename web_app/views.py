import os
import numpy as np
import tensorflow as tf
from django.shortcuts import render
from django.conf import settings
from PIL import Image
import security_utils

# 1. Global Model Loading
MODEL_PATH = os.path.join(settings.BASE_DIR, 'stego_model_v2.keras')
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
    """Extracts and Decrypts hidden message from the top-left patch"""
    if request.method == 'POST' and request.FILES.get('stego_image'):
        try:
            stego_file = request.FILES['stego_image']
            key_bytes = request.POST.get('secret_key').strip().encode('utf-8')
            final_key = key_bytes.ljust(16, b'\0')[:16]

            # 1. Open Image and Define 4 Backup Positions
            img = Image.open(stego_file).convert('RGB')
            width, height = img.size
            positions = [
                (10, 10),                                     # Top-Left
                (10, width - 42),                             # Top-Right
                (height - 42, 10),                            # Bottom-Left
                (height - 42, width - 42)                     # Bottom-Right
            ]
            
            decoder = model.get_layer("Decoder")
            decoded_text = None

            # 2. Try each position until we get a successful decryption
            for top, left in positions:
                try:
                    # Crop the specific 32x32 patch
                    patch = img.crop((left, top, left + 32, top + 32))
                    patch_array = np.array(patch).astype('float32') / 255.0
                    patch_input = np.expand_dims(patch_array, axis=0)

                    # AI Decoding
                    extract_preds = decoder.predict(patch_input)
                    extracted_bits = extract_preds[0]
                    quantized_bits = (extracted_bits > 0.5).astype(int)
                    
                    # If the patch looks completely empty, skip to the next one
                    if np.max(extracted_bits) < 0.1:
                        continue 

                    # Attempt AES Decryption
                    raw_text = security_utils.bits_to_text(quantized_bits, final_key)
                    
                    # Clean the result
                    clean_text = "".join([c for c in raw_text if c.isprintable()])
                    clean_text = clean_text.strip('\x00').strip()

                    # If we got actual text, we win! Save it and break the loop.
                    if clean_text and "Garbage" not in clean_text and "Error" not in clean_text:
                        decoded_text = clean_text
                        break 
                        
                except Exception:
                    # This specific patch failed (due to cropping/corruption). Try the next.
                    continue

            # 3. Final Check: Did all 4 patches fail?
            if not decoded_text:
                 decoded_text = "Decryption failed. All patches were corrupted or missing :("

        except Exception as e:
            decoded_text = f"Extraction Error: {str(e)}"

        return render(request, 'extract_result.html', {'decoded_text': decoded_text})

    return render(request, 'extract.html')