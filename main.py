import tensorflow as tf
from keras.datasets import mnist
import numpy as np
from PIL import Image
from CNN_layers import DenseLayer, ReLU, SoftmaxCrossEntropyLoss

#loading in data and reshaping
(X_train, y_train), (X_test, y_test) = mnist.load_data()
X_train = X_train.reshape(-1, 784) / 255.0
X_test = X_test.reshape(-1, 784) / 255.0

dense1 = DenseLayer(input_size=784, height=128)
relu1 = ReLU()
dense2 = DenseLayer(input_size=128, height=64)
relu2 = ReLU()
dense3 = DenseLayer(input_size=64, height=10)
softmax_ce = SoftmaxCrossEntropyLoss()

learning_rate = 0.01
epochs = 10
num_samples = len(X_train)


for epoch in range(epochs):
    epoch_loss = 0
    correct = 0

    for i in range(num_samples):
        x = X_train[i]  # shape: (784,)
        y = y_train[i]  # scalar: 0-9

        z1 = dense1.forward(x)
        a1 = relu1.forward(z1)
        z2 = dense2.forward(a1)
        a2 = relu2.forward(z2)
        z3 = dense3.forward(a2)
        loss = softmax_ce.forward(z3, y)

        epoch_loss += loss
        prediction = np.argmax(softmax_ce.softmax_output)
        if prediction == y:
            correct += 1

        grad = softmax_ce.backward(y)
        grad = dense3.backward(grad)
        grad = relu2.backward(grad)
        grad = dense2.backward(grad)
        grad = relu1.backward(grad)
        grad = dense1.backward(grad)

        dense3.update(learning_rate)
        dense2.update(learning_rate)
        dense1.update(learning_rate)

    # Print epoch statistics
    avg_loss = epoch_loss / num_samples
    accuracy = correct / num_samples * 100
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f} - Accuracy: {accuracy:.2f}%")

print("\nEvaluating on test set...")
correct = 0
for i in range(len(X_test)):
    x = X_test[i]
    y = y_test[i]

    # Forward pass only
    z1 = dense1.forward(x)
    a1 = relu1.forward(z1)
    z2 = dense2.forward(a1)
    a2 = relu2.forward(z2)
    z3 = dense3.forward(a2)
    _ = softmax_ce.forward(z3, y)

    prediction = np.argmax(softmax_ce.softmax_output)
    if prediction == y:
        correct += 1

test_accuracy = correct / len(X_test) * 100
print(f"Test Accuracy: {test_accuracy:.2f}%")








