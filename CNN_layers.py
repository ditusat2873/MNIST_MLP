import numpy as np
import matplotlib




#Forwards: Input → Dense → ReLU → Dense → ReLU → Softmax → Loss
#Backwards: Input ← Dense ← ReLU ← Dense ← ReLU ← Softmax ← Loss
class DenseLayer:
    #Basically instantiate with size of inputs and #neurons
    def __init__(self, input_size, height):
        self.W = np.random.randn(height, input_size) * np.sqrt(2 / input_size) #basically the weight array.
        self.b = np.zeros(height)

    def forward(self, ins):
        self.inputs = ins
        return self.W @ ins + self.b

    def backward(self, dL_dout):
        self.db = dL_dout #remember how its derived.
        self.dW = np.outer(dL_dout, self.inputs)

        #general linear backprop pass
        dL_din = self.W.T @ dL_dout
        return dL_din

    def update(self, alpha):
        #basically now apply the gd formula
        self.W = self.W - alpha * self.dW
        self.b = self.b - alpha * self.db

class ReLU:
    def forward(self, x):
        #basically returns x or 0 depending on max
        self.x = x
        self.mask = x > 0
        return x * self.mask

    #no update because no parameters to update
    def backward(self, dL_dout):
        return dL_dout * self.mask #2 simple cases instilled by mask (0 or 1)
'''
class SoftmaxLayer:
    def forward(self, z):
        #softmax takes in 10 values and outputs a 10x1 vector
        z_max = np.max(z)
        num = np.exp(z - z_max)
        denom = np.sum(num)
        output = num / denom
        self.out = output
        return output
'''


class SoftmaxCrossEntropyLoss:
    def forward(self, z, y):
        z_max = np.max(z)
        num = np.exp(z - z_max)
        denom = np.sum(num)
        self.softmax_output = num / denom
        loss = -np.log(self.softmax_output[y] + 1e-9)
        return loss
    def backward(self, y):
        grad = self.softmax_output.copy()
        grad[y] -= 1
        return grad



'''
Just for understanding purposes
class ReLUNeuron:
    def __init__(self, num_inputs):
        self.num_inputs = num_inputs

        #set weights to some random value as they will be changed thru back prop
        self.weights = np.random.randn(num_inputs)
        #set initial bias to 0 as it will be changed thru back prop
        self.bias = 0

    def fwd_activation(self, inputs):
        z = np.dot(inputs, self.weights) + self.bias
        return max(0, z) #this is basically the ReLu
'''