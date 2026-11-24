# Numpy. Percepton learning OR_dataset -- numpy + matplotlib

import numpy as np
import matplotlib.pyplot as plt

X=np.array([ [1,1],[1,0],[0,1],[0,0] ])
Y_OR=np.array([1,1,1,0])
#same as lists
print(X)
print(X[1])
print(X[0][1])

def Heaviside(z):
    return 1 if z >= 0 else 0

def output(x,w,b):

    for i in X:
        z = np.dot(x,w) + b
        return Heaviside(z)

n_samples,n_features=X.shape        # returns a tuple with how many samples and how many features (4x2) (how many examples of x1,x2...x_k, x how many inputs in layer 0 (x1,x2...)
print(n_samples,n_features)

#init the weights and the bias
w=np.zeros(n_features)
b=0

def p_learn(X,Y,w,b,lr=0.1,epochs=10):
    for epoch in range(epochs):
        print(f"\n{epoch+1}. epoch:")
        for i in range(X.shape[0]):
            a=output(X[i],w,b)
            y=Y[i]
            e=y-a
            print(f"{X[i]}, y={Y[i]}, a={a}, error={e}")
            if y==1 and a==0:
                w=w+lr*X[i]
                b=b+lr
            if y==0 and a==1:
                w=w-lr*X[i]
                b=b-lr
            print(f"updated w={w}, b={b}")
        print("-"*22)
        updated_a=[output(X[i],w,b) for i in range(len(X))]
        print(updated_a)
        return w,b

w,b = p_learn(X,Y_OR,w,b)

# plot decision boundary w*x1 +w1*x2 + w2*x2* + b=0 (x1,x2 in R)

x1=np.linspace(-1,2,301)
x2=np.linspace(-1,2,301)

xx1,xx2 = np.meshgrid(x1,x2)
zz=xx1*w[0]+xx2*w[1]+b
zz=np.where(zz>=0,1,0)
plt.figure(figsize=(6,5))
plt.contourf(xx1,xx2,zz, alpha=0.3, cmap='rainbow')
plt.show()