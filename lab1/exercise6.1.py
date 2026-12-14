import numpy as np
import matplotlib.pyplot as plt


# activation func
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class layer():
    def __init__(self,n_inputs,n_neurons):
        self.n_inputs=n_inputs
        self.n_neurons=n_neurons
        ##self.weights=np.zeros((n_neurons,n_inputs))
        ##self.bias=np.zeros(n_neurons)
        self.weights=np.random.randn((n_neurons,n_inputs))         #RANDOM WITH NORMAL DISTRIBUITION
        self.bias=np.random.randn(n_neurons)                       # ALSO COULD BE np.random.uniform(n_neurons, n_inputs) | np.random.uniform(n_neurons)
    def activations(self,x):
        return sigmoid(np.dot(self.weights,x)+self.bias)


class my_nn():
    def __init__(self, lay_sizes):
        self.n_layers=len(lay_sizes)
        self.lay_list=[layer(lay_sizes[i],lay_sizes[i+1]) for i in range(self.n_layers-1)]
