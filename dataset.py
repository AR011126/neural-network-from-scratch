import numpy as np
from numpy import random
#This function will generate a random input sample based on the number of sample points, s and the number of input variables d (same as number of input neurons)

def generate_input_dataset(s, d):
    x = random.rand(s, d)

    return x


#generate and output dataset of same size with a synthetic relationship
def generate_targets(x):
    y1 = (x[:, 0] + x[:,1])/2
    y2 = x[:,0] * x[:,1]

    targets = np.stack((y1,y2), axis = 1)

    return targets

x = generate_input_dataset(1000,2)


def split_dataset(x,y,train_size, test_size):
    x_train = x[0:train_size,:]
    y_train = y[0:train_size,:]
    x_test = x[train_size: train_size+test_size, :]
    y_test = y[train_size: train_size+test_size, :]

    return x_train, y_train, x_test, y_test


def one_hot_encode(array,n_classes):
    matrix = np.zeros(shape = (len(array),n_classes))
    for i in range(len(array)):
        matrix[i, array[i]] = 1

    return matrix