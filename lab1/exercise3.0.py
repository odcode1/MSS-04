'''
Exercise 3. (Activation functions)
Make a Python-Code to draw the graphs of the following activation functions f (x)
(-2 ≤ x ≤ 2), where
a) each graph is in a separate coordinate system,
b) all graphs are in a common coordinate system

sigmoid, tanh, ReLu, Leaky ReLu, SoftPlus, ELU

'''

import numpy as np
import matplotlib.pyplot as plt


#domain
x = np.linspace(-2,2,301)


# activation func
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def tanh(x):
    return np.tanh(x)


def relu(x):
    return np.maximum(0, x)


def leaky_relu(x, alpha=0.1):
    return np.where(x > 0, x, alpha * x)

#np.log is the natural log, ie ln
def softplus(x):
    return np.log(1 + np.exp(x))


def elu(x, alpha=1.0):
    return np.where(x > 0, x, alpha * (np.exp(x) - 1))


plt.figure(figsize=(8,5))

plt.subplot(3,2,1)
y=sigmoid(x)
plt.plot(x,y,label="Sigmoid")
plt.title("Sigmoid")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(3,2,2)
y=tanh(x)
plt.plot(x,y,label="Tanh")
plt.title("Tanh")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(3,2,3)
y=leaky_relu(x)
plt.plot(x,y,label="Leaky ReLu")
plt.title("Leaky ReLu")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')


plt.subplot(3,2,4)
y=relu(x)
plt.plot(x,y,label="ReLu")
plt.title("ReLu")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')


plt.subplot(3,2,5)
y=softplus(x)
plt.plot(x,y,label="SoftPlus")
plt.title("SoftPlus")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')

plt.subplot(3,2,6)
y=elu(x)
plt.plot(x,y,label="ELU")
plt.title("ELU")
plt.grid()
plt.xlabel('x')
plt.ylabel('y')


plt.show()

####putting them all in the same coordinate system   (INCOMPLETE)

plot_dict={"Sigmoid":sigmoid(x),
           "tanh":tanh(x),
           "ReLu":relu(x),
           "Leaky_ReLu":leaky_relu(x),
           "SoftPlus":softplus(x),
           "ELU": elu(x)}

for name, function in plot_dict.items():
    None

#####################
