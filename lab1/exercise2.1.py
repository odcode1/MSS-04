# NAIVE 

X = [ [1,1],[1,0],[0,1],[0,0] ]       # x inputs
Y_OR=[1,1,1,0]                          # y outputs of an OR 

def Heaviside(z):
    if z < 0:
        return 0
    else:
        return 1

print(Heaviside(-0.2))
print(Heaviside(0))
print(Heaviside(0.5))

def output(x1,x2,w1,w2,b):
    return Heaviside(x1*w1+x2*w2 +b) 

#test to see if Heaviside is working
print(output(1,1,2,2,1))


w1=0
w2=0
b=-0.5
lr=0.1
epochs=5

def p_learn(X,Y,w1,w2,b,lr):
    for epoch in range(epochs):
        print(f"\n{epoch+1}. epoch:")
        for i in range(len(X)):
            #print(x)
            print(f"x1={X[i][0]} x2={X[i][1]} y={Y[i]}")

            a=output(X[i][0],X[i][0],w1,w2,b) #compute the output of percepton
            #print(a)
            y=Y[i]

            if a==0 and y==1: # NOT CORRECTLY CLASSSIFIED, we must change the weights and bias (make "a" bigger)

                w1=w1+lr*X[i][0]  
                w2=w2+lr*X[i][1]
                b=b+lr
            if a==1 and y==0:   # NOT CORRECTLY CLASSIFIED, we must change the weights (make "a" smaller)
                w1=w1-lr*X[i][0]
                w2=w2-lr*X[i][1]
                b=b-lr

            print(f"current predicted y^:{output(X[i][0],X[i][0],w1,w2,b)}")
            print(f"UPDATED w1={w1} ,w2={w2} ,b={b}")



p_learn(X,Y_OR,w1,w2,b,lr)




