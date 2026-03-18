import numpy as np
from Crypto.Cipher import AES
from Crypto.Util import Counter


# -----configuration-----

MODEL_BIT_SIZE = 256
DEFAULT_KEY = b'mca_project_2026'  #b means bytes : encryption works on raw bytes


# function to prepare the message

def text_to_bits(text,key=DEFAULT_KEY):

    # Ensures key is exactly 16 bytes even if a short string is passed
    if isinstance(key, str): key = key.encode()
    key = key.ljust(16, b'\0')[:16]

    #validates length
    if len(text)>9:       #'cause 31 byte + 1 byte for length info=32 bytes (256 bits) and with 3x repitition 
        print(f"⚠️Warning : Text truncated  to 9 characters for error correction !!")
        text = text[:9]

    #Encrypt
    nonce = b'\x00'*8 
    ctr = Counter.new(64,prefix=nonce)

    #cipher object
    cipher = AES.new(key,AES.MODE_CTR,counter=ctr)

    encrypted_bytes = cipher.encrypt(text.encode())

    #Adding length header
    # payload = [length(1)] + encrypted data
    payload = bytes([len(text)]) + encrypted_bytes

    container_padding = b'\x00' * (10 - len(payload))
    standard_payload = payload + container_padding

    #convert bytes to bits
    raw_bits = np.unpackbits(np.frombuffer(standard_payload,dtype=np.uint8))
    #repeat the bits 3 times
    repeated_bits = np.tile(raw_bits,3)

    #Pad with zeros to make it 256 bits
    if(len(repeated_bits)<MODEL_BIT_SIZE):
        padding = np.zeros(MODEL_BIT_SIZE-len(repeated_bits),dtype=np.uint8)
        final_bits = np.concatenate([repeated_bits,padding])
    else:
        final_bits = repeated_bits[:MODEL_BIT_SIZE]

    return final_bits.astype("float32")



def bits_to_text(bit_array,key=DEFAULT_KEY):

    if isinstance(key, str): key = key.encode()
    key = key.ljust(16, b'\0')[:16]

    # converting floats back to integrers
    bits = (bit_array>0.5).astype(np.uint8)

    #determining valid bits ( max 9 characters = 80 bits*3=240 bits)
    valid_bits_count = 240

    #extracting 3 copies
    useful_data = bits[:valid_bits_count]
    reshaped = useful_data.reshape(3, 80)

    #majority voting logic
    voted_bits = np.round(np.mean(reshaped, axis=0)).astype(np.uint8)

    # packing bits back to bytes
    byte_data = np.packbits(voted_bits).tobytes()

    #reading the header
    msg_len = byte_data[0]

    if msg_len>9:
        return "⚠️ Error: Garbage Data :( "
    
    #extracting only the message part
    encrypted_message = byte_data[1:1+msg_len]

    #decrypt
    nonce = b'\x00'*8
    ctr = Counter.new(64,prefix=nonce)
    cipher = AES.new(key,AES.MODE_CTR,counter=ctr)

    try:
        decrypted_bytes = cipher.decrypt(encrypted_message)
        return decrypted_bytes.decode('utf-8', errors='replace')
    except Exception as e:
        return f"Error :{e}"