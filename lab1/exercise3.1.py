import numpy as np
import matplotlib.pyplot as plt


# Use numpy arrays to define the weight matrices and bias vectors and compute
# the outputs of the neural networks for the following inputs:


# activation func
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# for the first (i), the weight matrix will be MxN, where M is the number of neurons and N is the number or wieghts (or neurons for the previous layer)

weightArray = np.array([-0.8, 0.5,1])
bias_vectors = np.array([2])
inputArray = np.array([1,-2,-1])

z= np.dot(weightArray,inputArray) + bias_vectors
#apply activation function sigma(sigmoid)
y_hat=sigmoid(z)

#print(inputArray,y_hat)

inputArray = np.array([-0.8,6.4,3.4])
z= np.dot(weightArray,inputArray) + bias_vectors
y_hat=sigmoid(z)
#print(inputArray,y_hat)

## better way
weightArray= ([[.8,-1,-.4],[.2,-2,-.5]])
bias_vectors = ([[2],[1]])
inputArray= [[.4],[-2.8],[1.2]]

#print(weightArray)
#print(bias_vectors)
#print(inputArray)



def NNii(weightArray,bias_vectors,inputArray):
    z=np.dot(weightArray,inputArray) + bias_vectors
    y_hat=sigmoid(z)
    weightArray2=[[2,3]]
    bias_vectors2=[[-1]]
    z2=np.dot(weightArray2,y_hat)+bias_vectors2
    return sigmoid(z2)


print(inputArray, NNii(weightArray,bias_vectors,inputArray))


weightArray= ([[.8,-1,-.4],[.2,-2,-.5]])
bias_vectors = ([[2],[1]])
inputArray= [[-.02],[0.05],[-.08]]

print(inputArray, NNii(weightArray,bias_vectors,inputArray))



### iii 

weightArray=([1,-1],[-1,1])
bias_vectors=([[-1.2],[-1.2]])
inputArray=[[1],[1]]

def NNiii(weightArray,bias_vectors,inputArray):
    z=np.dot(weightArray,inputArray) + bias_vectors
    a1=sigmoid(z)
    weightArray2=[[1,1]]
    bias_vectors2=[[-.5]]
    z2=np.dot(weightArray2,a1)+bias_vectors2
    return sigmoid(z2)

print(inputArray, NNiii(weightArray,bias_vectors,inputArray=([[1],[1]])))
print(([[1],[0]]), NNiii(weightArray,bias_vectors,inputArray=([[1],[0]])))
print(([[0],[1]]), NNiii(weightArray,bias_vectors,inputArray=([[0],[1]])))
print(([[0],[0]]), NNiii(weightArray,bias_vectors,inputArray=([[0],[0]])))


### iv
inputArray=[[-3],[2]]

def NNiv(inputArray):
    weightArray1=([[0.1,0.4],[-0.2,-0.5],[0.8,-1.2]])
    bias_vectors1=([[-2],[1.5],[-1]])

    weightArray2=([[-0.5,0.8,-0.4]])
    bias_vectors2=([[3]])

    z1=np.dot(weightArray1,inputArray) + bias_vectors1
    a1=sigmoid(z1)

    z2=np.dot(weightArray2,a1) + bias_vectors2
    return sigmoid(z2)

print(inputArray, NNiv(inputArray=([[-3],[2]])))
print(([1.22],[-0.84]),NNiv(inputArray=([1.22],[-0.84])))
print(([18.2],[-20]),NNiv(inputArray=([18.2],[-20])))

## v
inputArray=[[-1],[0],[1]]

def NNv(inputArray):
    weightArray1=[[.8,0.1,-0.6],[-0.5,-0.4,1.2]]
    bias_vectors1=[[-2],[4]]

    weightArray2=[[-1.2,0.6],[1.4,0.1],[-0.2,0.5],[2,-1.5]]
    bias_vectors2=[[-2.5],[1.5],[-0.8],[1.6]]

    weightArray3=[[1.6,-1,-1.2,-0.4],[0.1,-1,0.8,-1.4]]
    bias_vectors3=[[-1.4],[2.2]]
    
    weightArray4=[[0.5,-1.2],[0.8,-1],[-0.6,-0.2]]
    bias_vectors4=[[-1],[-2],[-3]]

    z1=np.dot(weightArray1,inputArray) + bias_vectors1
    a1=sigmoid(z1)

    z2=np.dot(weightArray2,a1) + bias_vectors2
    a2=sigmoid(z2)

    z3=np.dot(weightArray3,a2) + bias_vectors3
    a3=sigmoid(z3)

    z4=np.dot(weightArray4,a3) + bias_vectors4
    return sigmoid(z4)

print(([[-1],[0],[1]]),NNv(inputArray=([[-1],[0],[1]])))
print(([[0.5],[-2.4],[1.2]]),NNv(inputArray=([[0.5],[-2.4],[1.2]])))
print(([[0.04],[-0.10],[0.06]]),NNv(inputArray=([[0.04],[-0.10],[0.06]])))

class layer():
    def __init__(self,n_inputs,n_neurons):
        self.n_inputs=n_inputs
        self.n_neurons=n_neurons
        self.weights=np.zeros(n_neurons,n_inputs)
        self.bias=np.zeros(n_neurons)
    def activations(self,x):
        sigmoid(np.dot(self.weights,x)+self.bias)