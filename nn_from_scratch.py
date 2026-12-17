import math 
import numpy as np
from numpy import random

#The aim of this project is tio build a neural network from scratch using https://arxiv.org/pdf/2610.24271
#1 Initialisation
 
#e.g. 2 hidden layers of 4 neurons each with an input of 2 neurons and an output of 2 neurons
InputNeuron = 2
OutputNeuron = 2
HiddenLayer = 2
HiddenNeuron = 4

#TESTER INPUT
x = np.array([[0.2], [0.4]])

y = np.array([[(x[0,0] + x[1, 0])/2],[x[0,0]*x[1, 0]]])


# l refers to the layer where l = 0 refers to the input layer and l = L refers to the output layer therefore there are L + 1 total layers 
#for simplification
d = InputNeuron
D = OutputNeuron
H = HiddenNeuron
n = HiddenLayer
L = n + 1

def generate_architecture_list(input_neuron, hidden_neuron, output_neuron, hidden_layer):
    #build list with length L+1
    arc_list = []
    arc_list.append(input_neuron)
    for layer in range(hidden_layer):
        arc_list.append(hidden_neuron)
    arc_list.append(output_neuron)

    return arc_list

#Build a weights matric for each layer to layer connections (layer x layer- 1 size)
#Initialise random weight matrices
def generate_weight_matrices(arc_list):
    weight_list = []
    for l in range(1, len(arc_list)):
        rows = arc_list[l]
        cols = arc_list[l-1]
        weight_matrix = np.random.randn(arc_list[l], arc_list[l-1])
        weight_list.append(weight_matrix)

    return weight_list

#Initialise random biases matrices
def generate_bias_matrices(arc_list):
    bias_list = []
    for l in range(1, len(arc_list)):
        bias_vector= np.random.randn(arc_list[l], 1)
        bias_list.append(bias_vector)

    return bias_list

#==========================================ACTIVATION FUNCTION: We are using the sigmoid function as the activation function (sigma) ================================================
#SIGMOID FUNCTION: Use np as math does not support arrays
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

#DERIVATIVE OF SIGMOID (used for backpropogation)
def sigmoid_prime(x):
    return 1 / ((np.exp(x/2) + np.exp(-x/2))**2)



#==========================================FEEDFORWARD==========================================
#The FF function accepts an input vector, a set of weights and a set of biases and returns the activation functions of every neuron, the input vector x is the vector of activation functions in the input layer 
def feedforward(input_AF,weight_list, bias_list):
    a_list = []
    a_list.append(input_AF)
    z_list = []
    for layer in range(len(weight_list)):
        w = weight_list[layer]
        af = a_list[layer]
        b = bias_list[layer]
        z = np.dot(w, af) + b
        z_list.append(z)
        a = sigmoid(z)
        a_list.append(a)

    return a_list, z_list







#=======================================BACKPROPOGATION
#Define loss function (MSE)
def loss_function(a_list, y):
    p = a_list[-1] #store predicted results array
    N = len(p)
    diff = 0
    for neuron in range(N):
        diff += (p[neuron,0] - y[neuron,0])**2
        
    
    return diff

#the derivative of cost function wrt output layers activation functions
def dc_da(output_af, y):
    gradient = 2*(output_af - y)

    return gradient

#or the pure mathemtical alternative
def dc_da_non_vectorised(output_af, y):
    gradients = np.zeros(shape=(len(output_af),1))

    for neuron in range(len(output_af)):
        gradient = (output_af[neuron,0]-y[neuron,0])*2
        gradients[neuron,0] = gradient

    return gradients


#the derivative of activation function wrt z
def da_dz(layer_z):
    gradients = sigmoid_prime(layer_z)

    return gradients

#or the non-vectorised format
def da_dz_non_vectorised(layer_z):
    gradients= np.zeros(shape=(len(layer_z),1))
    for neuron in range(len(layer_z)):
        gradients[neuron,0] = sigmoid_prime(layer_z[neuron,0])

    return gradients

#combining the two derivatives using chain rule
def dc_dz(dc_da, da_dz):
    error_signal = np.multiply(dc_da,da_dz)

    return error_signal

def dc_dz_non_vectorised(dc_da, da_dz):
    error_signal = np.zeros(shape=(len(dc_da),1))
    for neuron in range(len(dc_da)):
        error_signal[neuron,0] = dc_da[neuron,0] * da_dz[neuron,0]

    return error_signal


#now combining all three derivatives
def weight_gradients(previous_af, dc_dz):
    a_transpose = previous_af.T
    weight_gradients = np.dot(dc_dz, a_transpose)

    return weight_gradients

def weight_gradients_non_vectorised(previous_af, dc_dz):
    rows = len(dc_dz)
    cols = len(previous_af)
    weight_gradients = np.zeros(shape=(rows,cols))
    #loop through rows
    for j in range(rows):
        #j = 0
        for k in range(cols):
            #k = 0
            weight_gradients[j,k] = dc_dz[j,0] * previous_af[k,0]

    return weight_gradients



#FUNCTIONS
#Length: takes the input variable as a vector (list)
#Returns the square root of the sum of the squares of coordinates


arc_list = generate_architecture_list(d, H, D, n)
bias_list = generate_bias_matrices(arc_list)
weight_list = generate_weight_matrices(arc_list)
a_list, z_list = feedforward(x, weight_list, bias_list)
error = loss_function(a_list, y)
gradient_1 = dc_da(a_list[-1],y)
gradient_2 = da_dz(z_list[-1])

gradient_3 = dc_dz(gradient_1, gradient_2)

weight_gradients = weight_gradients(a_list[-2],gradient_3)
print(weight_gradients)
