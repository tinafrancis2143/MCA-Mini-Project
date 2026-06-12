from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.shortcuts import render, redirect
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.contrib import messages
from PIL import Image
import os
import time
import numpy as np
import tensorflow as tf
import security_utils

# Quality Metrics Imports
from skimage.metrics import peak_signal_noise_ratio as psnr_metric
from skimage.metrics import structural_similarity as ssim_metric

# 1. Global Model Loading
MODEL_PATH = os.path.join(settings.BASE_DIR, 'stego_model_v3.keras')
model = tf.keras.models.load_model(MODEL_PATH, custom_objects={'tf': tf}, safe_mode=False)

def landing(request):
    if request.user.is_authenticated:
        return redirect('home')
    return render(request, 'landing.html')

def signup(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, "Account created successfully! Please login.")
            return redirect('login')
    else:
        form = UserCreationForm()
    return render(request, 'signup.html', {'form': form})

@login_required
def home(request):
    return render(request, 'index.html')

@login_required
def hide_content(request):
    if request.method == 'POST' and request.FILES.get('cover_image'):
        try:
            cover_file = request.FILES['cover_image']
            secret_text = request.POST.get('secret_text')
            
            # Consistent Key Handling
            key_bytes = request.POST.get('secret_key').strip().encode('utf-8')
            final_key = key_bytes.ljust(16, b'\0')[:16]

            original_img = Image.open(cover_file).convert('RGB')
            # Keep a copy of the original array for quality comparison
            original_array = np.array(original_img)
            full_res_array = original_array.copy() 
            width, height = original_img.size

            # Convert text to bits
            secret_bits = security_utils.text_to_bits(secret_text, final_key)
            bits_input = np.expand_dims(secret_bits, axis=0)

            # 4-Patch Redundancy Logic
            positions = [
                (10, 10), (10, width - 42), 
                (height - 42, 10), (height - 42, width - 42)
            ]

            for top, left in positions:
                patch = original_img.crop((left, top, left + 32, top + 32)) 
                patch_array = np.array(patch).astype('float32') / 255.0
                patch_input = np.expand_dims(patch_array, axis=0)

                predictions = model.predict([patch_input, bits_input], verbose=0)
                stego_patch = np.clip(predictions[0], 0, 1)
                stego_patch_8bit = np.round(stego_patch * 255).astype(np.uint8).reshape(32, 32, 3)

                full_res_array[top:top+32, left:left+32, :] = stego_patch_8bit

            # --- QUALITY ANALYSIS ---
            # Calculate PSNR and SSIM between original and stego image
            psnr_val = psnr_metric(original_array, full_res_array)
            ssim_val = ssim_metric(original_array, full_res_array, channel_axis=2)

            stego_final = Image.fromarray(full_res_array)
            
            output_filename = f'stego_{request.user.username}_{int(time.time())}.png'
            save_path = os.path.join(settings.MEDIA_ROOT, output_filename)
            stego_final.save(save_path, format='PNG')

            context = {
                'stego_url': f"{settings.MEDIA_URL}{output_filename}",
                'psnr': round(psnr_val, 2),
                'ssim': round(ssim_val, 4)
            }
            return render(request, 'hide_result.html', context)
            
        except Exception as e:
            messages.error(request, f"Error during encoding: {str(e)}")
            return redirect('hide')

    return render(request, 'hide.html')

@login_required
def extract_content(request):
    if request.method == 'POST' and request.FILES.get('stego_image'):
        try:
            stego_file = request.FILES['stego_image']
            key_bytes = request.POST.get('secret_key').strip().encode('utf-8')
            final_key = key_bytes.ljust(16, b'\0')[:16]

            img = Image.open(stego_file).convert('RGB')
            width, height = img.size
            positions = [
                (10, 10), (10, width - 42), 
                (height - 42, 10), (height - 42, width - 42)
            ]
            
            decoder = model.get_layer("Decoder")
            found_message = None

            for top, left in positions:
                try:
                    patch = img.crop((left, top, left + 32, top + 32))
                    patch_array = np.array(patch).astype('float32') / 255.0
                    patch_input = np.expand_dims(patch_array, axis=0)

                    extract_preds = decoder.predict(patch_input, verbose=0)
                    quantized_bits = (extract_preds[0] > 0.5).astype(int)
                    
                    raw_text = security_utils.bits_to_text(quantized_bits, final_key)
                    
                    if raw_text and "Error" not in raw_text:
                        found_message = raw_text.strip()
                        break 
                except:
                    continue

            if found_message:
                return render(request, 'extract_result.html', {'decoded_text': found_message})
            else:
                messages.error(request, "Failed to extract message. The password may be incorrect or the image is not a valid Stego image.")
                return redirect('extract')

        except Exception as e:
            messages.error(request, f"Extraction Error: {str(e)}")
            return redirect('extract')

    return render(request, 'extract.html')