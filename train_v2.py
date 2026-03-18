import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
from tensorflow.keras.datasets import cifar10

IMAGE_LOSS_WEIGHT = 40.0 
SECRET_LOSS_WEIGHT = 1.0  

(x_train, _), (x_test, _) = cifar10.load_data()
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

def make_encoder():
    input_img = layers.Input(shape=(32, 32, 3))
    input_secret = layers.Input(shape=(256,))
    
    s = layers.Dense(32*32)(input_secret)
    s = layers.Reshape((32, 32, 1))(s)
    
    x = layers.Concatenate()([input_img, s])
    
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.Conv2D(3, (3, 3), padding='same', activation='sigmoid')(x)

    return models.Model(inputs=[input_img, input_secret], outputs=x, name="Encoder")

def make_decoder():
    input_stego = layers.Input(shape=(32, 32, 3))
    
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(input_stego)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation='sigmoid')(x) 
    
    return models.Model(inputs=input_stego, outputs=x, name="Decoder")

encoder = make_encoder()
decoder = make_decoder()

input_img = layers.Input(shape=(32, 32, 3))
input_secret = layers.Input(shape=(256,))

stego_img = encoder([input_img, input_secret])
noisy_stego = layers.GaussianNoise(0.03)(stego_img)
noisy_stego = layers.SpatialDropout2D(0.1)(noisy_stego)
decoded_secret = decoder(noisy_stego)

autoencoder = models.Model(
    inputs=[input_img, input_secret], 
    outputs=[stego_img, decoded_secret]
)

autoencoder.compile(
    optimizer='adam',
    loss=['mse', 'binary_crossentropy'],
    loss_weights=[IMAGE_LOSS_WEIGHT, SECRET_LOSS_WEIGHT]
)

print(f"🚀 Training V3....")
dummy_secrets = np.random.randint(0, 2, size=(len(x_train), 256))

autoencoder.fit(
    [x_train, dummy_secrets], 
    [x_train, dummy_secrets], 
    epochs=50, 
    batch_size=64,
    shuffle=True,
    verbose=1
)

autoencoder.save('stego_model_v4.keras')
print("\n✅ DONE! Saved as 'stego_model_v4.keras'")