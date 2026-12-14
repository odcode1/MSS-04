import numpy as np
import matplotlib.pyplot as plt

# activation func
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


class layer():
    def __init__(self,n_inputs,n_neurons):
        self.n_inputs=n_inputs
        self.n_neurons=n_neurons
        self.weights=np.zeros((n_neurons,n_inputs))
        self.bias=np.zeros(n_neurons)
    def activations(self,x):
        return sigmoid(np.dot(self.weights,x)+self.bias)

#print(lay1.n_inputs)
#print(lay1.n_neurons)
#print(lay1.weights)
#print(lay1.bias)


lay1=layer(3,1)
lay1.weights=np.array([-0.8,0.5,1])
lay1.bias=2

x1=np.array([1,-2,-1])
y=lay1.activations(x1)
print("(i)")
print(f"x={x1}, y={y}")
print()

lay1_ii=layer(3,2)
lay1_ii.weights=np.array([[0.8,-1,-0.4],[0.2,-2,-0.5]])
lay1_ii.bias=np.array([[2],[1]])

lay2_ii=layer(2,1)
lay2_ii.weights=np.array([[2,3]])
lay2_ii.bias=np.array([[-1]])

x=np.array([  [.4],[-2.8],[1.2]   ])


a=x
lay_list=[lay1_ii,lay2_ii]
for lay in lay_list:
    a=lay.activations(a)
y=a
print("(ii)")
print(f"x={x},y={y}")


def output(lay_list,x):
    a=x
    for lay in lay_list:
        a=lay.activations(a)
    return a


x2=np.array([[-0.02],[0.05],[-0.08]])
print(f"x={x2},y={output(lay_list,x2)}")




### (iii)

lay1_iii=layer(2,2)
lay1_iii.weights=np.array([[1,-1],[-1,1]])
lay1_iii.bias=np.array([[-1.2],[-1.2]])

lay2_iii=layer(2,1)
lay2_iii.weights=np.array([[1,1]])
lay2_iii.bias=np.array([[-0.5]])

lay_list_iii = [lay1_iii, lay2_iii]

print("(iii)")

x=np.array([[1],[1]])
x2=np.array([[1],[0]])
x3=np.array([[0],[1]])
x4=np.array([[0],[0]])
print(f"x={x},y={output(lay_list_iii,x)}")
print(f"x={x2},y={output(lay_list_iii,x2)}")
print(f"x={x3},y={output(lay_list_iii,x3)}")
print(f"x={x4},y={output(lay_list_iii,x4)}")