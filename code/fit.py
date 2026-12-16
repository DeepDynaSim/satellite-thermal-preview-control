"""Horizon, architecture, sensing, delay, actuator and structured stress studies."""
import benchmark as r
import simulate as s
import numpy as np,json,time,itertools
from scipy.linalg import expm

def train_variant(hidden=(48,32),N=6000,epochs=950,activation=0,scaled=True,seed=20261003):
    a=np.load(s.DATA/'learning.npz');X=a['X'];Y=a['Y'];itr=a['itr'][:int(.7*N)];iva=a['iva'];ite=a['ite']
    rng=np.random.default_rng(seed);dims=[6,*hidden,4]
    ys=np.maximum(Y[itr].std(0),s.LIMITS*.002) if scaled else np.ones(4)
    target=Y/ys;weights=[]
    for n,m in zip(dims[:-1],dims[1:]):weights.extend([rng.normal(0,np.sqrt(2/(n+m)),(n,m)),np.zeros(m)])
    mom=[np.zeros_like(w) for w in weights];var=[np.zeros_like(w) for w in weights];best=np.inf;bw=None;step=0
    def forward(xx):
        z1=xx@weights[0]+weights[1];h1=np.tanh(z1) if activation==0 else np.maximum(0,z1)
        z2=h1@weights[2]+weights[3];h2=np.tanh(z2) if activation==0 else np.maximum(0,z2)
        return h1,h2,h2@weights[4]+weights[5]
    for ep in range(epochs):
        for sub in np.array_split(rng.permutation(itr),max(1,len(itr)//256)):
            h1,h2,pred=forward(X[sub]);dy=(pred-target[sub])/(len(sub)*4)
            grad4=h2.T@dy;grad5=dy.sum(0);dh2=(dy@weights[4].T)*((1-h2*h2) if activation==0 else (h2>0))
            grad2=h1.T@dh2;grad3=dh2.sum(0);dh1=(dh2@weights[2].T)*((1-h1*h1) if activation==0 else (h1>0))
            grad=[X[sub].T@dh1,dh1.sum(0),grad2,grad3,grad4,grad5];step+=1;lr=.0025*(.35+.65*(1-ep/epochs))
            for j in range(6):
                mom[j]=.9*mom[j]+.1*grad[j];var[j]=.999*var[j]+.001*grad[j]**2
                weights[j]-=lr*mom[j]/(1-.9**step)/(np.sqrt(var[j]/(1-.999**step))+1e-8)
        if ep%10==0 or ep==epochs-1:
            val=np.mean((forward(X[iva])[2]-target[iva])**2)
            if val<best:best=val;bw=[x.copy() for x in weights]
    weights=bw;pred=forward(X[ite])[2]*ys
    met={'hidden':list(hidden),'N_total_nested_design':N,'N_training':len(itr),'validation_N':len(iva),'test_N':len(ite),'epochs':epochs,'activation':'tanh' if activation==0 else 'ReLU','output_scaling':scaled,'seed':seed,'test_scaled_relative_L2':float(np.linalg.norm((pred-Y[ite])/r.NET['yscale'])/np.linalg.norm(Y[ite]/r.NET['yscale'])),'validation_mse_in_training_scaling':float(best)}
    return {'weights':weights,'yscale':ys,'activation':activation},met

def polynomial_fit():
    a=np.load(s.DATA/'learning.npz');X=a['X'];Y=a['Y'];itr=a['itr'];iva=a['iva'];ite=a['ite']
    powers=np.array([p for p in itertools.product(range(4),repeat=6) if sum(p)<=3],dtype=np.int64)
    Z=np.prod(X[:,None,:]**powers[None,:,:],axis=2)
    candidates=[]
    for ridge in [1e-8,1e-6,1e-4,.01,1.]:
        coef=np.linalg.solve(Z[itr].T@Z[itr]+ridge*np.eye(len(powers)),Z[itr].T@Y[itr])
        loss=np.mean(((Z[iva]@coef-Y[iva])/r.NET['yscale'])**2);candidates.append((loss,ridge,coef))
    loss,ridge,coef=min(candidates,key=lambda v:v[0]);pred=Z[ite]@coef
    np.savez(s.DATA/'polynomial.npz',coef=coef,powers=powers)
    return (coef,powers),{'degree':3,'basis_terms':len(powers),'ridge':ridge,'selected_validation_loss':loss,'test_scaled_relative_L2':float(np.linalg.norm((pred-Y[ite])/r.NET['yscale'])/np.linalg.norm(Y[ite]/r.NET['yscale']))}
