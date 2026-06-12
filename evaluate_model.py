import os
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

def get_metrics(cover_path, stego_path):
    # 1. Debug: Check if files actually exist
    print(f"Checking for: {cover_path} -> {'FOUND' if os.path.exists(cover_path) else 'MISSING'}")
    print(f"Checking for: {stego_path} -> {'FOUND' if os.path.exists(stego_path) else 'MISSING'}")

    if not os.path.exists(cover_path) or not os.path.exists(stego_path):
        print("❌ Error: One or both files are missing. Check filenames/extensions!")
        return

    # 2. Load images
    img1 = cv2.imread(cover_path)
    img2 = cv2.imread(stego_path)
    
    # 3. Process
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

    psnr_val = psnr(img1_rgb, img2_rgb)
    ssim_val = ssim(img1_rgb, img2_rgb, channel_axis=2)
    
    print("\n--- 📊 SCIENTIFIC RESULTS ---")
    print(f"PSNR: {psnr_val:.2f} dB")
    print(f"SSIM: {ssim_val:.4f}")
    
    # 4. Generate Residual (The "Difference" Map)
    diff = cv2.absdiff(img1, img2)
    diff_enhanced = diff * 20 
    cv2.imwrite('residual_map.png', diff_enhanced)
    print("✅ Residual map saved as 'residual_map.png'")

# Execute
get_metrics('media/original_cover.png', 'media/stego_full_res.png')