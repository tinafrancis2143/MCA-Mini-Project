import tensorflow as tf   #loading dataset and building neural network later
import matplotlib.pyplot as plt


#load cifar10 dataset
(x_train,y_train), (x_test,y_test) = tf.keras.datasets.cifar10.load_data()


#normalize images to range [0,1]  (normal image pixel from 0 to 255 but neural networks works better when 0 to 1)
x_train = x_train/255.0
x_test = x_test/255.0

print("Training images shape:", x_train.shape)
print("Testing images shape:",x_test.shape)

#display some sample images

plt.figure(figsize=(6,6))  #creates a figure window of size 6x6 inches
for i in range(9):
    plt.subplot(3,3,i+1)
    plt.imshow(x_train[i], interpolation='nearest') #shows the ith image and interpolation avoids artificial smoothening
    plt.axis("off")
plt.suptitle("Sample cifar 10 images")
plt.show()