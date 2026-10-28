#IMPORT NUMPY
import numpy as np
import os

#DEFINE FUNCTIONS
def relu(x):
    return np.maximum(0, x)

def softmax(x):
# We calculate exponentials for each item of the 1x10 matrix
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
# We put the sum of each of these in a 1x1 matrix and divide our exp_x matrix by this sum matrix
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


model = np.load("AI_Model_Testing.npz")
img = np.load("test.npy")
img = img.reshape(1, 784)

W_0 = model["W1"]
W_1 = model["W2"]
B_0 = model["B1"]
B_1 = model["B2"]

#NORMALISE PIXEL VALUES BETWEEN 0 and 1
img = img/255


#Matrix multiplication to get Hidden layer 1
Z1 = img@W_0 + B_0
#Custom ReLU activation function applied
A1 = relu(Z1)

#Same process for output layer
Z2 = A1@W_1 + B_1
A2 = softmax(Z2)

prediction = np.argmax(A2)
with open("prediction.txt", "w") as file:
    file.write(str(prediction))