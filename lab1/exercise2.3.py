import numpy as np
import matplotlib.pyplot as plt

# generate training data using the zip function
X=np.array( [[1,1],[1,0],[0,1],[0,0]])
Y_OR=np.array([1,1,1,0])

print(X)
print(Y_OR)

data_train=zip(X,Y_OR)
#print(list(data_train))
# CAREFUL HERE, ITERATORS CAN ONLY BE USED ONCE. IF YOU USE IT ON THE PRINT COMMAND YOU'D NOT HAVE IT FOR THE FOLLOWING FOR-LOOP
for x,y in data_train:
    print(f"x={x}, y={y}")

class perceptron:
    def __init__(self,n_inputs):        #n_inputs =number of inputs
        self.n_inputs = n_inputs
        self.weights = np.zeros(n_inputs)
        self.bias = 0


    #np.where(condition, value_if_true, value_if_false)
    # IF I WERE TO LEAVE IT AS A FUNCTION IT WOULD ONLY WORK FOR ONE VALUE, I NEED THE HEAVISIDE TO BE APPLIED TO AN ENTIRE ARRAY
    def Heaviside(self,z):
        return np.where(z >= 0, 1, 0)
        #return 1 if z >= 0 else 0

    def output(self,X):
        X=np.asanyarray(X)
        z = np.dot(X, self.weights) + self.bias
        return self.Heaviside(z)


    def learn(self,X,Y,lr=0.1, epochs=10):
        for epoch in range(epochs):
            print(f"\n{epoch+1}. epoch:")

            errors_total=0
            for x,y in zip(X,Y):        # run through an epoch
                predic = self.output(x)
                error = y - predic

                print(f"{x}, y={y}, a={predic}, error={error}")

                if y==1 and predic==0:
                    self.weights=self.weights + lr * x
                    self.bias=self.bias + lr
                    errors_total=errors_total+1
                if y==0 and predic==1:
                    self.weights=self.weights - lr * x
                    self.bias=self.bias - lr
                    errors_total=errors_total+1

            if errors_total == 0:  # Stop early if no errors
                print(f"Converged No errors in epoch {epoch+1}. Stopping early.")
                break

                print(f"updated w={self.weights}, b={self.bias}")
            print("-"*22)


    def plot_decision(self,X,Y,title="Perceptron Decision Boundary"):
        x1=np.linspace(-1,2,301)
        x2=np.linspace(-1,2,301)

        xx1,xx2 = np.meshgrid(x1,x2)
        zz=xx1*self.weights[0]+xx2*self.weights[1]+self.bias
        zz=np.where(zz>=0,1,0)
        plt.figure(figsize=(6,5))
        plt.contourf(xx1,xx2,zz, alpha=0.3, cmap='rainbow')
        plt.show()


percep=perceptron(3)
print(percep.n_inputs)
print(percep.weights)
print(percep.bias)
percep.weights=np.array([0.1,0.2,0.3])
percep.bias=-5
X=[1,1,1], [2,2,2]
print(percep.output(X))



X = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_OR = np.array([1, 1, 1, 0])
percep = perceptron(2)
percep.learn(X,Y_OR, lr=0.1, epochs=10)
percep.plot_decision(X,Y_OR)

X_AND = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_AND = np.array([1, 0, 0, 0])
percep = perceptron(2)
percep.learn(X_AND,Y_AND,lr=0.1,epochs=10)
percep.plot_decision(X,Y_OR)

X_NAND = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
Y_NAND = np.array([0, 1, 1, 1])
percep = perceptron(2)
percep.learn(X_NAND,Y_NAND,lr=0.1,epochs=10)
percep.plot_decision(X,Y_OR)