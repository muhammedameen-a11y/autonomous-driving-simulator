# Reconstructed implementation from assignment and supplied results; not original source.
import numpy as np
import matplotlib.pyplot as plt
X=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])
t=np.array([1,-1,-1,-1]); Z=np.c_[X,np.ones(4)]
w=np.zeros(3)
for x,y in zip(Z,t):
 w+=x*y; print('Hebbian',w)
print('Hebbian accuracy',np.mean(np.where(Z@w>=0,1,-1)==t))
w=np.zeros(3)
for epoch in range(1,101):
 changed=False
 for x,y in zip(Z,t):
  pred=np.sign(x@w)
  if pred!=y: w+=y*x; changed=True
  print('Perceptron',epoch,w)
 if not changed: break
print('Perceptron accuracy',np.mean(np.where(Z@w>=0,1,-1)==t))
w=np.zeros(3); mse=[]
for epoch in range(50):
 errors=[]
 for x,y in zip(Z,t):
  e=y-x@w; errors.append(e**2); w+=0.1*e*x
 mse.append(np.mean(errors))
print('LMS weights',w,'accuracy',np.mean(np.where(Z@w>=0,1,-1)==t))
plt.plot(range(1,51),mse,label='LMS'); plt.xlabel('Epoch'); plt.ylabel('MSE'); plt.title('LMS learning curve'); plt.legend(); plt.savefig('reconstructed_lms.png')
