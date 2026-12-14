import numpy as np
import matplotlib.pyplot as plt

def grad_descent(x_start,f,f_prime,eta=0.1, iter=10):
    print()
    print("********** Gradient descent **********")
    print(f"Number of iterations={iter}")
    print("j \t | x^(j-1) \t | f_prime(x(j-1)) \t | x^(j) \t | f(x(j))")
    print("-----------------------------------------------------------------------------")
    
    #x*=x-eta·x_prime
    # recurrence relation of gradient descent
    x=x_start
    for j in range(1,iter+1):

        x_star = x - eta * f_prime(x)
        print(f"{j} \t | {np.round(x,4)} \t | {np.round(f_prime(x),4)} \t | {np.round(x_star,4)} \t | {np.round(f(x_star),4)}")
        x=x_star
    
    return x

def f(x):
    return (x-2)**2 +1
def f_prime(x):
    return 2*(x-2)

def f2(x):
    return 0.5*x*(x+2)*(x-2)**2
def f2_prime(x):
    return 2*x**3 -3*x**2-4*x+4

def f3(x):
    return (x[0]-2)**2 + (x[1]-2)**2 +1
def f3_prime(x):
    return np.array([2*(x[0]-2),2*(x[1]-2)])
'''
def f4(x):
    return 0.5*x[0]*(x[0]+2)*(x[0]-2)**2   +0.5*(x[1])*(x[1]+2)*(x[1]-2)**2
def f4_prime(x):
    return None
'''
print(grad_descent(5.0,f,f_prime, iter=20,eta=0.1))
print(grad_descent(3,f2,f2_prime,iter=20,eta=0.1))

print(grad_descent([3,2],f3,f3_prime,iter=50,eta=0.1))
#print(grad_descent([3,3],f4,f4_prime,iter=50,eta=0.1))
