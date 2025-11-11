# import tensorflow as tf
# from tensorflow.keras.models import load_model
#
# old_model = load_model('./training/MNIST.h5', compile=False)
#
# new_input = tf.keras.Input(shape=(28,28,1))
# new_model = tf.keras.Sequential(old_model.layers)
# new_model.build(input_shape=(None,28,28,1))
# new_model.save('./training/MNIST_TF2.h5')
#
# print("✅ Model converted and saved as MNIST_TF2.h5")
#
#


import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = x_train.reshape(-1, 28, 28, 1).astype("float32") / 255.0
x_test = x_test.reshape(-1, 28, 28, 1).astype("float32") / 255.0

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=3, validation_data=(x_test, y_test))
model.save('./training/MNIST_TF2.h5')