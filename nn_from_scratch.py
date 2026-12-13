import math 
import numpy as np
from numpy import random

#The aim of this project is tio build a neural network from scratch using https://arxiv.org/pdf/2610.24271


#dataset
a =[0, 0, 1, 1, 0, 0,
   0, 1, 0, 0, 1, 0,
   1, 1, 1, 1, 1, 1,
   1, 0, 0, 0, 0, 1,
   1, 0, 0, 0, 0, 1]


y = [1, 0, 0]

#1 Initialisation

#e.g. 2 hidden layers of 4 neurons each with an input of 2 neurons and an output of 2 neurons
InputNeuron = 2
OutputNeuron = 2
HiddenLayer = 2
HiddenNeuron = 4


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

#Training data and evaluation data are both lists of inputs/output tuples of the form (x, y) where x is a vector dimeniopn of d and y is a vector dimension of D

TrainingData = []
EvaluationData = []


#=======================================FEEDFORWARD
#1 Build a weights matric for each layer to layer connections (layer x layer- 1 size)

#The FF function accepts an input vector, a set of weights and a set of biases and returns the activation functions of every neuron, the input vector x is the vector of activation functions in the input layer 





#=======================================BACKPROPOGATION


#FUNCTIONS
#Length: takes the input variable as a vector (list)
#Returns the square root of the sum of the squares of coordinates


arc_list = generate_architecture_list(d, H, D, n)
print(generate_bias_matrices(arc_list))
