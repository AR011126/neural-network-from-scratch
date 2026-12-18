import numpy as np
from numpy import random
import dataset
from dataset import generate_targets, generate_input_dataset, split_dataset, one_hot_encode
from nn_functions import initialise_network
from training import train_dataset, test_dataset
import matplotlib.pyplot as plt

mnist = np.load("data/mnist.npz")
x_train = mnist["x_train"]
y_train = mnist["y_train"]
x_test = mnist["x_test"]
y_test = mnist["y_test"]

x_train_input = x_train.reshape(len(x_train),-1)
x_train_normalised = x_train_input/255
x_test_input = x_test.reshape(len(x_test),-1)
x_test_normalised = x_test_input/255

sample = 0

plt.imshow(x_train[sample], cmap="gray")
plt.title(f"Label: {y_train[sample]}")
plt.colorbar()
plt.show()

encoded_y_train = one_hot_encode(y_train, 10)
encoded_y_test = one_hot_encode(y_test, 10)


initial_weights, initial_biases, arc_list = initialise_network(x_train_normalised, encoded_y_train, 2, 16)

new_weights, new_biases, loss_history = train_dataset(x_train_normalised, encoded_y_train, initial_weights, initial_biases, 0.1, 5)

average_loss, predictions = test_dataset(new_weights, new_biases, x_test_normalised, encoded_y_test)

predicted_digits = np.argmax(predictions, axis = 1)
print(predicted_digits)
print(predicted_digits.shape)

correct_predictions = predicted_digits == y_test
accuracy = np.mean(correct_predictions)
print(accuracy)