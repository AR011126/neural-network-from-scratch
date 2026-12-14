import numpy as np
from numpy import random
#This function will generate a random input sample based on the number of sample points, s and the number of input variables d (same as number of input neurons)

def generate_input_dataset(s, d):
    x = random.rand(s, d)

    return x

print(generate_input_dataset(1000,2))

#generate and output dataset of same size with a synthetic relationship
def generate_targets(x):
    y1 = (x[:, 0] + x[:,1])/2
    y2 = x[:,0] * x[:,1]

    targets = np.stack((y1,y2), axis = 1)

    return targets

x = generate_input_dataset(1000,2)
print(generate_targets(x))