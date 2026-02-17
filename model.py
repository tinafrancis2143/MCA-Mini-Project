import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.datasets import cifar10
import numpy as np
import  matplotlib.pyplot as plt




def build_encoder(image_shape=(32,32,3),message_length=256):  #creates neural network model

    #image input
    image_input = layers.Input(shape=image_shape)

    #message input
    message_input = layers.Input(shape=(message_length,))

    #-------convert message to image shape-----#

    #first reshape message to (32,32,1)
    m = layers.Dense(32*32*32,activation=layers.LeakyReLU(alpha=0.2))(message_input)  #exapanded message into rich spatial features
    m = layers.Reshape((32,32,32))(m)

    #------combine image+message-----#
    x = layers.Concatenate()([image_input,m])


    #-----convolutional layers-----#
    x = layers.Conv2D(64,(3,3),padding='same',activation=layers.LeakyReLU(alpha=0.2))(x)
    x = layers.Conv2D(64,(3,3),padding='same',activation=layers.LeakyReLU(alpha=0.2))(x)
    x = layers.Conv2D(32,(3,3),padding='same',activation=layers.LeakyReLU(alpha=0.2))(x)
    

    # residual embedding
    residual = layers.Conv2D(3,(3,3),padding='same')(x)
    residual = layers.Activation('tanh')(residual)
    
    stego_output = layers.Add()([image_input,residual])

    # keep output in [0,1]
    stego_output = layers.Lambda(lambda x: tf.clip_by_value(x, 0.0, 1.0),output_shape=(32,32,3))(stego_output)


    #build model
    encoder = Model([image_input,message_input],stego_output,name="Encoder")

    return encoder


def build_decoder(image_shape=(32,32,3),message_length=256):
    stego_input = layers.Input(shape=image_shape)

    #-----feature extraction-----#
    #layer 1
    x = layers.Conv2D(64, (3,3), strides=2, padding='same')(stego_input)
    x = layers.LeakyReLU(alpha=0.2)(x)

    #layer2
    x = layers.Conv2D(128, (3,3), strides=2, padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    
    #layer3
    x = layers.Conv2D(256, (3,3), strides=2, padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)

    x = layers.Flatten()(x)
    #dense layer to predict message bits
    x = layers.Dense(512)(x)
    x = layers.LeakyReLU(alpha=0.2)(x)


    message_output = layers.Dense(message_length,activation='sigmoid')(x)

    decoder = Model(stego_input,message_output,name="Decoder")

    return decoder


#-----test encoder-----#
if __name__=="__main__":
    encoder = build_encoder()
    decoder = build_decoder()

    # print("encoder summary:")
    # encoder.summary()
    # print("decoder summary: ")
    # decoder.summary()


    image_input = layers.Input(shape=(32,32,3))
    message_input = layers.Input(shape=(256,))

    stego_image = encoder([image_input,message_input])

    #adding gaussian noise
    # noisy_stego = layers.GaussianNoise(0.01)(stego_image)

    recovered_message = decoder(stego_image)

    full_model = Model(
        inputs = [image_input,message_input],
        outputs = [stego_image,recovered_message]
    )

    # print("full model summary: ")
    # full_model.summary()

    #freezing decoder
    opt = tf.keras.optimizers.Adam(learning_rate=0.0001,clipnorm=1.0)

    full_model.compile(
        optimizer = opt,
        loss = ['mse','binary_crossentropy'],
        loss_weights = [1.0,5.0]
    )

    #loading dataset
    

    (x_train, _),(x_test,_) = cifar10 .load_data()
    x_train = x_train.astype("float32")/255.0
    x_test = x_test.astype("float32")/255.0

    print("Training images shape:", x_train.shape)

    images = x_train
    num_samples = len(images)

    

    random_messages = np.random.randint(
        0,2,size=(num_samples,256)
    ).astype("float32")

    print("Images shape:", images.shape)
    print("Messages shape:", random_messages.shape)

    history = full_model.fit(
        [images,random_messages],
        [images,random_messages],
        epochs = 15,
        batch_size = 64,
        validation_split = 0.1,
        shuffle = True
    )

    #get predictions
    stego_preds,message_preds = full_model.predict([images,random_messages])

    #convert probabilities to binary bits
    predicted_bits = (message_preds>0.5).astype("float32")

    #comparison with original bits
    correct_bits = (predicted_bits==random_messages).sum()
    total_bits = random_messages.size

    bit_accuracy = correct_bits/total_bits
    print("bit accuracy : ",bit_accuracy)


    #visual comparison

    plt.figure(figsize=(10,4))

    plt.subplot(1,3,1)
    plt.imshow(images[0])
    plt.title("original")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.imshow(stego_preds[0])
    plt.title("stego")
    plt.axis("off")

    plt.subplot(1,3,3)
    diff = np.abs(images[0]-stego_preds[0])
    plt.imshow(np.clip(diff*10,0,1))   #amplify differences
    plt.axis("off")


    plt.show()

    #test data evaluation

    print("\n Evaluating on Unseen Test Data..... ")
    test_images = x_test[:1000]
    test_messages = np.random.randint(
        0,2,size=(1000,256)
    ).astype("float32")

    stego_preds_test,message_preds_test = full_model.predict([test_images,test_messages])

    predicted_bits_test = (message_preds_test>0.5).astype("float32")

    correct_bits_test = (predicted_bits_test==test_messages).sum()
    total_bits_test = test_messages.size

    test_bit_accuracy = correct_bits_test/total_bits_test
    print("Test Bit Accuracy : ",test_bit_accuracy)


    full_model.save("stego_model.keras")
    print("Model saved successfully!")