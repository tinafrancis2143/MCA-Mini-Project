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

        # B. Extract Center 32x32 Patch for the AI
        width, height = original_img.size
        left = (width - 32) // 2
        top = (height - 32) // 2
        
        patch = original_img.crop((left, top, left + 32, top + 32)) 
        patch_array = np.array(patch).astype('float32') / 255.0
        patch_input = np.expand_dims(patch_array, axis=0)

        # C. Encrypt Text to Bits
        secret_bits = security_utils.text_to_bits(secret_text, final_key)
        bits_input = np.expand_dims(secret_bits, axis=0)

        # D. Run AI Inference
        predictions = model.predict([patch_input, bits_input])
        stego_patch = np.clip(predictions[0][0], 0, 1)
        stego_patch_8bit = np.round(stego_patch * 255).astype(np.uint8)

        #E Re-stitch into the center and save as Lossless PNG

        full_res_array[top:top+32, left:left+32, :] = stego_patch_8bit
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

            # 1. Open Image and Crop Center Patch
            img = Image.open(stego_file).convert('RGB')
            width, height = img.size
            left = (width - 32) // 2
            top = (height - 32) // 2
            
            patch = img.crop((left, top, left + 32, top + 32))
            patch_array = np.array(patch).astype('float32') / 255.0
            patch_input = np.expand_dims(patch_array, axis=0)

            # 2. AI Decoding
            decoder = model.get_layer("Decoder")
            extract_preds = decoder.predict(patch_input)
            extracted_bits = extract_preds[0]
            quantized_bits = (extracted_bits > 0.5).astype(int)
            
            # 3. Enhanced Recovery Logic
            if np.max(extracted_bits) < 0.1:
                decoded_text = "No hidden data detected. Please ensure you are using the original PNG result."
            else:
                try:
                    # Attempt standard extraction
                    raw_text = security_utils.bits_to_text(quantized_bits, final_key)
                    
                    # Clean the result
                    decoded_text = "".join([c for c in raw_text if c.isprintable()])
                    decoded_text = decoded_text.strip('\x00').strip()

                    if not decoded_text:
                        decoded_text = "Decryption successful, but the message is empty. Check if the image was compressed."
                except Exception:
                    decoded_text = "Decryption failed. The hidden bits were corrupted (avoid JPEG/WhatsApp)."

        except Exception as e:
            decoded_text = f"Extraction Error: {str(e)}"

        return render(request, 'extract_result.html', {'decoded_text': decoded_text})

    return render(request, 'extract.html')