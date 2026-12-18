import numpy as np
import math 
from numpy import random
import nn_functions
from nn_functions import feedforward, loss_function, backpropogation, gradient_descent
import dataset
from dataset import generate_input_dataset, generate_targets



def training(initial_weights, initial_biases, x, y, learning_rate, iterations):
    loss_history = []
    current_weights = initial_weights
    current_biases = initial_biases
    for i in range(1, iterations + 1):
        current_a_list, current_z_list = feedforward(x, current_weights, current_biases)
        current_loss = loss_function(current_a_list, y)
        loss_history.append(current_loss)
        w_gradients, b_gradients = backpropogation(current_a_list, current_weights, current_z_list, y)
        current_weights, current_biases = gradient_descent(current_weights, current_biases, w_gradients, b_gradients, learning_rate)

    return current_weights, current_biases, loss_history


def train_dataset(input_dataset,output_dataset, initial_weights, initial_biases, learning_rate, epochs):
    current_weights = initial_weights
    current_biases = initial_biases
    loss_history = []
    for epoch in range (1, epochs+1):
        accumulated_loss = 0
        for sample in range(len(input_dataset)):
            x = input_dataset[sample, :]
            y = output_dataset[sample, :]
            sample_inputs = x.reshape(-1, 1)
            sample_outputs = y.reshape(-1,1)
            ca_list, cz_list = feedforward(sample_inputs, current_weights, current_biases)
            cl = loss_function(ca_list, sample_outputs)
            accumulated_loss += cl
            w_gradients, b_gradients = backpropogation(ca_list, current_weights, cz_list, sample_outputs)
            current_weights, current_biases = gradient_descent(current_weights, current_biases, w_gradients, b_gradients, learning_rate)
        loss_history.append( accumulated_loss / len(input_dataset))
        print(f"Epoch {epoch}/{epochs}, Loss: {loss_history[-1]:.6f}")

    return current_weights, current_biases, loss_history


def test_dataset(new_weights, new_biases, x_test, y_test):
    accumulated_loss = 0
    predictions = []
    for sample in range(len(x_test)):
        x_inputs = x_test[sample,:]
        y_inputs = y_test[sample,:]
        x = x_inputs.reshape(-1, 1)
        y = y_inputs.reshape(-1, 1)
        ca_list,cz_list = feedforward(x, new_weights, new_biases)
        sample_loss = loss_function(ca_list, y)
        pred = ca_list[-1].flatten()
        predictions.append(pred)
        accumulated_loss += sample_loss

    average_testing_loss = accumulated_loss/len(x_test)
    predictions_array = np.array(predictions)

    return average_testing_loss, predictions_array
