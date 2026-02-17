import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.datasets import cifar10

import builtins
builtins.tf = tf

def clip_pixels(x):
    return tf.clip_by_value(x, 0.0, 1.0)

#testing on 10 random images to get a solid average
NUM_IMAGES = 10

print("....loading system....")
model = load_model('stego_model_v2.keras', custom_objects={'tf': tf}, safe_mode=False)

print("....loading cifar10 data....")
(_,_),(x_test,_) = cifar10.load_data()
x_test = x_test.astype("float32") / 255.0

print("\n" + "="*60)
print(f"{'IMAGE ID':<10} | {'PSNR (dB)':<15} | {'SSIM (0-1)':<15} | {'STATUS'}")
print("="*60)

total_psnr = 0.0
total_ssim = 0.0

#test loop
for i in range(NUM_IMAGES):
    # We pick indices 10, 20, 30... just to get variety
    idx = i*10
    cover = x_test[idx]

    #Prepare Input (Add batch dimension: 1, 32, 32, 3)
    cover_input = np.expand_dims(cover, axis=0)

    #creating a dummy secret
    secret_input = np.random.randint(0,2,size=(1,256)).astype("float32")

    #generate stego image
    outputs = model.predict([cover_input,secret_input],verbose=0)
    stego = outputs[0][0]

    #psnr 
    psnr = tf.image.psnr(cover,stego,max_val=1.0).numpy()

    #ssim
    ssim = tf.image.ssim(cover,stego,max_val=1.0).numpy()

    status = "high quality" if psnr>30 else "visible noise"

    print(f"Img #{idx:<5} | {psnr:.2f} dB        | {ssim:.4f}          | {status}")

    total_psnr += psnr
    total_ssim += ssim

avg_psnr = total_psnr / NUM_IMAGES
avg_ssim = total_ssim / NUM_IMAGES

print("="*60)
print(f"🏆 AVERAGE PSNR: {avg_psnr:.2f} dB  (Target: > 30.0 dB)")
print(f"🏆 AVERAGE SSIM: {avg_ssim:.4f}     (Target: > 0.90)")
print("="*60)

