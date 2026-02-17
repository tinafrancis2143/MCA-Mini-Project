from security_utils import text_to_bits, bits_to_text

print("--- 🔒 STEP 1 VERIFICATION ---")

# 1. Define a message
original = "Final Year Project 2026"
print(f"ORIGINAL:  {original}")

# 2. Encrypt & Convert to Bits
bits = text_to_bits(original)
print(f"BIT SHAPE: {bits.shape}") 
# Must be (256,) or the AI will crash!

# 3. Convert back & Decrypt
recovered = bits_to_text(bits)
print(f"RECOVERED: {recovered}")

# 4. Final Check
if original == recovered and bits.shape == (256,):
    print("\n✅ SUCCESS: Security Layer is 100% Complete.")
else:
    print("\n❌ ERROR: Something is wrong.")