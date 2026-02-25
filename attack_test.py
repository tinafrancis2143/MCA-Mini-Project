from PIL import Image
import os

file_name = os.path.join("media", "stego_full_res.png")

try:
    print(f"Loading perfect stego image....{file_name}....")
    stego_image = Image.open(file_name)

    #-----Attack 1 -----
    # lossy compression (converting to jpeg, forces the image to lose tiny pixel detailes)
    stego_image.convert('RGB').save("attack_jpeg.jpg","JPEG",quality = 85)
    print("✅ Attack 1 Complete: Saved damaged file as 'attack_jpeg.jpg'")

    #-----Attack 2-----
    #Slicing of bottom 25% to see if the center data survives
    height,width = stego_image.size
    cropped_image = stego_image.crop((0,0,width,int(height*0.75)))
    cropped_image.save("attack_crop.png","PNG")
    print("✅ Attack 2 Complete: Saved damaged file as 'attack_crop.png'")

    print("\n🔥 Attacks successfully generated! Time to test them in the UI.")

except FileNotFoundError:
    print(f"❌ Error: Could not find '{file_name}'. Make sure you hid a message and saved the image first!")