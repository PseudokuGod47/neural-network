#IMPORT NUMPY AND GET KERAS
import numpy as np
from tensorflow.keras.datasets import mnist
import time
import os
import sys

#DEFINE FUNCTIONS
def relu(x):
    return np.maximum(0, x)

def softmax(x):
# We calculate exponentials for each item of the 1x10 matrix
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
# We put the sum of each of these in a 1x1 matrix and divide our exp_x matrix by this sum matrix
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def loss(A2, correct_answer):
    predicted_probability = A2[0, correct_answer]

    loss = -np.log(predicted_probability + 1e-15)

    return loss

def drelu(x):
    return (x > 0).astype(float)

#SET PARAMETERS
eta = float(sys.argv[1]) #sys.argv always gives string
epochs = int(sys.argv[2])

with open("metric.txt", "w") as f:
    pass
with open("bar.txt", "w") as g:
    pass


#LOAD THE TRAINING AND TESTING DATA INTO OUR CUSTOM VARIABLES
(X_train, y_train), (X_test, y_test) = mnist.load_data()
#Here,
#   load_data() ---> Specific to certain keras datasets like mnist
#   X_train     ---> Training data as greyscale(0-255),
#               ---> Tensor with 60000 packages, each 28x28
#   y_train     ---> Single digit list as answer key to dataset


#NORMALISE PIXEL VALUES BETWEEN 0 and 1
X_train, X_test = X_train/255, X_test/255


#Flattening Data Sets (TENSOR ---> MATRIX)
X_train_flat = X_train.reshape(60000, 784)
X_test_flat = X_test.reshape(10000, 784)


#Initializing weights and biases
W_0 = np.random.randn(784, 128) * np.sqrt(2/784)
B_0 = np.zeros((1, 128))

W_1 = np.random.randn(128, 10)/np.sqrt(128)
B_1 = np.zeros((1, 10))



print("Importing 60000 training files...")
time.sleep(2)
print("All training data collected!")
time.sleep(1)

print("Initiating AI training...")

for epoch in range(epochs):
    sample_loss_history = []
    sample_history = []
    smoothed_history = []
    smoothed_loss_history = []


    correct_predictions = 0
    #Running through the sample dataset one by one
    for i in range(60000):
        X_sample = X_train_flat[i]
        y_train_input = y_train[i]

    #Resizing it for ease into 1x784 (rn its '784, ' a flat list)
        X_train_input = X_sample.reshape(1, 784)

    #Matrix multiplication to get Hidden layer 1
        Z1_sample = X_train_input@W_0 + B_0
    #Custom ReLU activation function applied
        A1_sample = relu(Z1_sample)

    #Same process for output layer
        Z2_sample = A1_sample@W_1 + B_1
        A2_sample = softmax(Z2_sample)

    #Calculate loss to plot graphs
        Sample_loss = loss(A2_sample, y_train_input)
        sample_loss_history.append(Sample_loss)
        sample_history.append(i)
        if (i+1) % 500 == 0:
            smoothed_history.append(i)
            avg_loss = sum(sample_loss_history[-500:]) / 500
            smoothed_loss_history.append(avg_loss)
            metric = f"{epoch+1},{i+1},{avg_loss}"

            with open("metric.txt", "a") as f:
                f.write(metric + "\n")
                f.flush()



    #Update correct predictions
        if np.argmax(A2_sample) == y_train_input:
            correct_predictions += 1

        if (i+1) % 10000 == 0:
            print(f"Run through {i+1} images in epoch {epoch+1}/{epochs}. Accuracy: {(correct_predictions/(i+1))*100}", flush=True)


    #BACKPROPOGATION

        dz2 = A2_sample.copy()   #Copying, then modifying is faster
        dz2[0, y_train_input] -= 1
        weighted_dz1 = dz2@W_1.T
        dz1 = weighted_dz1*drelu(Z1_sample)

    #Finding the direct changes in loss due to change in weights ...
        dW1 = A1_sample.T@dz2
        dW0 = X_train_input.T@dz1

    #Modifying our weights and biases ...
        W_1 -= eta * dW1
        B_1 -= eta * dz2

        W_0 -= eta * dW0
        B_0 -= eta * dz1


    accuracy = (correct_predictions / 60000) * 100
    print(f"Epoch {epoch+1}/{epochs} completed! Accuracy: {accuracy}%", flush=True)

print("Training has been completed successfully!", flush=True)

time.sleep(2)
print("Importing 10000 testing files...", flush=True)
time.sleep(2)
print("Files imported!", flush=True)
time.sleep(0.5)
print("Initiating testing of AI...", flush=True)
time.sleep(1)

#TESTING
correct_predictions_test = 0



x_label = [str(d) for d in range(10)] # We use a for loop to generate 0-9 as strings in list
correct_count = [0] * 10              # Duplicates 0 ten times and puts em all into a single list



# Running through the sample dataset one by one
for i in range(10000):
    X_sample_test = X_test_flat[i]
    y_test_input = y_test[i]

    # Resizing it for ease into 1x784 (rn its '784, ' a flat list)
    X_test_input = X_sample_test.reshape(1, 784)

    # Matrix multiplication to get Hidden layer 1
    Z1_sample_test = X_test_input @ W_0 + B_0
    # Custom ReLU activation function applied
    A1_sample_test = relu(Z1_sample_test)

    # Same process for output layer
    Z2_sample_test = A1_sample_test @ W_1 + B_1
    A2_sample_test = softmax(Z2_sample_test)

    # Calculate loss to plot graphs
    Sample_loss_test = loss(A2_sample_test, y_test_input)

    # Update correct predictions
    if np.argmax(A2_sample_test) == y_test_input:
        correct_predictions_test += 1
        correct_count[y_test_input] += 1

    if (i+1) % 100 == 0:
        bar = ','.join(map(str, correct_count))
        with open("bar.txt", "w") as g:
            g.write(bar)
            g.flush()

    if (i+1) % 2500 == 0:
        print(f"Run through {i+1} images! Accuracy: {(correct_predictions_test/(i+1))*100}%", flush=True)
        time.sleep(0.5)


accuracy_test = (correct_predictions_test / 10000) * 100
print(f"Testing completed! Accuracy: {accuracy_test}%", flush=True)


np.savez(
    "AI_Model.npz",
    W1=W_0,
    W2=W_1,
    B1=B_0,
    B2=B_1
)
print("---")

if os.path.exists("AI_Model.npz"):
    print(f"AI has been bundled for export!")
