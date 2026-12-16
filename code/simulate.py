"""Reproducible thermoelastic neural preview benchmark. All claims come from saved runs."""
from pathlib import Path
import os, sys, json, time, argparse
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import solve_continuous_are, expm, eigvalsh
from scipy.optimize import root
from scipy.io import savemat
from scipy.integrate import solve_ivp
OUT=Path(__file__).resolve().parent.parent
DATA=OUT/'data'; FIG=OUT/'figures'; CODE=OUT/'code'
for p in [OUT,DATA,FIG,CODE]: p.mkdir(exist_ok=True,parents=True)
PARAM=dict(L=9.,width=3.,D=2e4,mu=7.4,Rhub=1.,Jhub=2500.,h=0.025,
    alpha_cte=2e-6,c=1044.,absorptivity=.92,emissivity=.82,sigma=5.670374419e-8,
    G=35.,qIR=120.,S=1350.,eta=.30,beta=np.deg2rad(20),w=3.,te=20.,zeta=.002,
    Ep=63e9,bp=.30,hp=.00030,rhop=7800.,d31=190e-12,patch_length=.50)
LIMITS=np.array([.30,150.,150.,150.])
BETAS=np.array([1.875104068711961,4.694091132974174,7.854757438237612,10.995540734875467,14.13716839104647,17.27875965739948,20.42035225104125,23.56194490180644,26.7035375555183,29.84513020910282,32.98672286269283,36.12831551628262,39.26990816987242,42.41150082346221,45.553093477052,48.69468613064179,51.83627878423159])
BETAS=np.r_[BETAS,np.pi*(np.arange(18,83)-.5)]

def modes(x,n,p=PARAM):
    lam=BETAS[:n]/p['L']; v=x[:,None]*lam
    beta=BETAS[:n];ee=np.exp(-beta);den=1-ee*ee+2*ee*np.sin(beta)
    gam=(1+ee*ee+2*ee*np.cos(beta))/den
    first=np.exp(v-beta)*(np.sin(beta)-np.cos(beta)-ee)/den
    second=np.exp(-v)*(1+ee*(np.sin(beta)+np.cos(beta)))/den
    hyp=first+second;hypp=first-second
    norm=(np.sin(beta)-np.cos(beta)-ee)/den+ee*(1+ee*(np.sin(beta)+np.cos(beta)))/den-np.cos(beta)+gam*np.sin(beta)
    phi=(hyp-np.cos(v)+gam*np.sin(v))/norm
    phip=lam*(hypp+np.sin(v)+gam*np.cos(v))/norm
    phipp=lam**2*(hyp+np.cos(v)-gam*np.sin(v))/norm
    return phi,phip,phipp

def model(n=3,p=PARAM,patches=True):
    # Split integration at every patch edge to avoid indicator quadrature errors.
    starts=np.array([0.,1.8,4.5]); ends=starts+p['patch_length']
    edges=sorted(set([0.,p['L'],*starts,*ends]))
    gx,gw=np.polynomial.legendre.leggauss(100 if n>17 else 60)
    xs=[];ws=[]
    for a,b in zip(edges[:-1],edges[1:]):
        xs.extend((a+b)/2+(b-a)*gx/2);ws.extend(gw*(b-a)/2)
    x=np.array(xs);weight=np.array(ws)
    phi,phip,phipp=modes(x,n,p)
    on=sum(((x>=a)&(x<=b)).astype(float) for a,b in zip(starts,ends)) if patches else np.zeros_like(x)
    zc=(p['h']+p['hp'])/2
    mup=p['mu']+on*2*p['rhop']*p['bp']*p['hp']
    Dp=p['D']+on*2*p['Ep']*p['bp']*(p['hp']**3/12+p['hp']*zc**2)
    M=np.zeros((n+1,n+1));M[0,0]=p['Jhub']+np.sum(weight*mup*(p['Rhub']+x)**2)
    M[0,1:]=M[1:,0]=np.einsum('i,ij->j',weight*mup*(p['Rhub']+x),phi)
    M[1:,1:]=phi.T@((weight*mup)[:,None]*phi)
    K=np.zeros_like(M);K[1:,1:]=phipp.T@((weight*Dp)[:,None]*phipp)
    # Modal damping defined through the bare clamped beam frequencies.
    om=BETAS[:n]**2/p['L']**2*np.sqrt(p['D']/p['mu'])
    C=np.zeros_like(M);C[1:,1:]=np.diag(2*p['zeta']*om*np.diag(M[1:,1:]))
    G=np.zeros(n+1);G[1:]=np.einsum('i,ij->j',weight*p['D']*p['alpha_cte']/p['h'],phipp)
    F=np.zeros((n+1,4));F[0,0]=1.
    chip=2*p['Ep']*p['bp']*p['d31']*zc
    for j,(a,b) in enumerate(zip(starts,ends)):
        _,dp,_=modes(np.array([a,b]),n,p);F[1:,j+1]=chip*(dp[1]-dp[0])
    d=n+1;Mi=np.linalg.inv(M)
    A=np.block([[np.zeros((d,d)),np.eye(d)],[-Mi@K,-Mi@C]])
    B=np.vstack([np.zeros((d,4)),Mi@F]);E=np.r_[np.zeros(d),Mi@G]
    rq=np.r_[0.,np.linalg.solve(K[1:,1:],G[1:])]
    F1=np.r_[np.zeros(d),-Mi@C@rq];F2=np.r_[np.zeros(d),-rq]
    return dict(n=n,M=M,K=K,C=C,F=F,G=G,A=A,B=B,E=E,rq=rq,F1=F1,F2=F2,
                freq=np.sqrt(eigvalsh(K[1:,1:],M[1:,1:]))/(2*np.pi),tip=modes(np.array([p['L']]),n,p)[0][0])

def static_reference(n=5,p=PARAM):
    edges=[0.,.5,1.8,2.3,4.5,5.,p['L']]
    g,w=np.polynomial.legendre.leggauss(100)
    xx=np.concatenate([(a+b)/2+(b-a)*g/2 for a,b in zip(edges[:-1],edges[1:])]);ww=np.concatenate([w*(b-a)/2 for a,b in zip(edges[:-1],edges[1:])])
    Dadd=2*p['Ep']*p['bp']*(p['hp']**3/12+p['hp']*((p['h']+p['hp'])/2)**2)
    wq=np.zeros(len(xx));MT=p['D']*p['alpha_cte']/p['h']
    for a,b in zip(edges[:-1],edges[1:]):
        Dsegment=p['D']+(Dadd if (a,b) in [(0.,.5),(1.8,2.3),(4.5,5.)] else 0.)
        ce=np.minimum(xx,b);mask=xx>a
        wq[mask]+=MT/Dsegment*(xx[mask]*(ce[mask]-a)-(ce[mask]**2-a*a)/2)
    phi=modes(xx,n,p)[0]
    return np.r_[0.,(phi.T@(ww*wq))/(p['L']/4)]

NC=5;ND=NC+1;NX=2*ND
EVAL_N=37;EVAL_DT=1/6400
DES=model(NC)
# Static residual flexibility is calibrated from the exact piecewise-rigidity shape.
DES['rq']=static_reference(NC);DES['G']=DES['K']@DES['rq'];DES['E']=np.r_[np.zeros(ND),np.linalg.solve(DES['M'],DES['G'])]
DES['F1']=np.r_[np.zeros(ND),-np.linalg.solve(DES['M'],DES['C']@DES['rq'])];DES['F2']=np.r_[np.zeros(ND),-DES['rq']]
sc=np.r_[1e-4,np.repeat(2e-3,3),np.repeat(2e-2,NC-3),5e-4,np.repeat(5e-3,3),np.repeat(5e-2,NC-3)]
Q=np.diag(sc**-2);R=np.diag(LIMITS**-2)
# Solve in scaled coordinates to avoid ill-conditioning of SI coordinates.
Dscale=np.diag(sc);Ai=np.linalg.solve(Dscale,DES['A']@Dscale);Bi=np.linalg.solve(Dscale,DES['B'])
Pi=solve_continuous_are(Ai,Bi,np.eye(NX),R);P=np.linalg.solve(Dscale,np.linalg.solve(Dscale,Pi).T).T
GAIN=np.linalg.solve(R,DES['B'].T@P);ACL=DES['A']-DES['B']@GAIN
W=Q+GAIN.T@R@GAIN
DES.update(Q=Q,R=R,P=P,GAIN=GAIN,W=W,ACL=ACL)

def sun(tau,direction,p=PARAM):
    z=np.tanh(np.asarray(tau)/p['w']);chi=(1+direction*z)/2
    dchi=direction*(1-z*z)/(2*p['w'])
    return chi,dchi

def heat(T,tau,direction,eta=.30,flux=1.,p=PARAM,incidence=None):
    T=np.asarray(T);chi,dchi=sun(tau,direction,p)
    ca=p['mu']/p['width']*p['c']/2
    cosbeta=np.cos(p['beta']) if incidence is None else np.maximum(0.,np.cos(incidence))
    solar=(p['absorptivity']-eta)*p['S']*flux*cosbeta*chi
    diff=T[...,0]-T[...,1];rad=p['emissivity']*p['sigma']*(T**4-3.**4)
    td=np.stack([(solar+p['qIR']-p['G']*diff-rad[...,0])/ca,
                 (p['qIR']+p['G']*diff-rad[...,1])/ca],axis=-1)
    j11=(-p['G']-4*p['emissivity']*p['sigma']*T[...,0]**3)/ca
    j22=(-p['G']-4*p['emissivity']*p['sigma']*T[...,1]**3)/ca
    jt=p['G']/ca
    forcing=(p['absorptivity']-eta)*p['S']*flux*cosbeta*dchi/ca
    tdd=np.stack([j11*td[...,0]+jt*td[...,1]+forcing,
                  jt*td[...,0]+j22*td[...,1]],axis=-1)
    return td,tdd

def heat_step(T,tau,direction,eta,flux,h,p=PARAM):
    f=lambda V,s:heat(V,s,direction,eta,flux,p)[0]
    k1=f(T,tau);k2=f(T+h*k1/2,tau+h/2);k3=f(T+h*k2/2,tau+h/2);k4=f(T+h*k3,tau+h)
    return T+h*(k1+2*k2+2*k3+k4)/6

def preview(T,tau,direction,eta,flux,H=24.,h=.12):
    T=np.atleast_2d(T).copy();N=len(T);tau=np.broadcast_to(tau,(N,));direction=np.broadcast_to(direction,(N,))
    eta=np.broadcast_to(eta,(N,));flux=np.broadcast_to(flux,(N,))
    acc=np.zeros((N,4));steps=int(round(H/h))
    for j in range(steps):
        Tmid=heat_step(T,tau+j*h,direction,eta,flux,h/2)
        td,tdd=heat(Tmid,tau+(j+.5)*h,direction,eta,flux)
        dd=td[:,0]-td[:,1];dda=tdd[:,0]-tdd[:,1]
        integ=np.linalg.solve(ACL.T,expm(ACL.T*((j+1)*h))-expm(ACL.T*(j*h)))
        kernel=-np.linalg.solve(R,DES['B'].T@integ@P)
        kval=np.c_[kernel@DES['F1'],kernel@DES['F2']]
        acc+=dd[:,None]*kval[:,0]+dda[:,None]*kval[:,1]
        T=heat_step(T,tau+j*h,direction,eta,flux,h)
    return acc

def features(T,tau,direction,eta,flux):
    T=np.atleast_2d(T);N=len(T)
    return np.stack([(T[:,0]+T[:,1]-560)/110,(T[:,0]-T[:,1])/40,
                     np.tanh(np.broadcast_to(tau,(N,))/18),np.broadcast_to(direction,(N,)),
                     (np.broadcast_to(eta,(N,))-.30)/.08,(np.broadcast_to(flux,(N,))-1)/.2],axis=1)

def train(seed=20261003,N=6000,epochs=950):
    rng=np.random.default_rng(seed)
    mean=rng.uniform(218,370,N);diff=rng.uniform(-30,35,N)
    T=np.c_[mean+diff/2,mean-diff/2];tau=rng.uniform(-55,65,N);direction=rng.choice([-1.,1.],N)
    eta=rng.uniform(.22,.38,N);flux=rng.uniform(.85,1.15,N)
    X=features(T,tau,direction,eta,flux);Y=preview(T,tau,direction,eta,flux)
    ix=rng.permutation(N);a=int(.7*N);b=int(.85*N);itr,iva,ite=ix[:a],ix[a:b],ix[b:]
    yscale=np.std(Y[itr],axis=0);yscale=np.maximum(yscale,LIMITS*.002)
    Ys=Y/yscale
    dims=[6,48,32,4];weights=[]
    for n,m in zip(dims[:-1],dims[1:]):weights.extend([rng.normal(0,np.sqrt(2/(n+m)),(n,m)),np.zeros(m)])
    mom=[np.zeros_like(w) for w in weights];var=[np.zeros_like(w) for w in weights]
    history=[];best=np.inf;bestw=None;step=0
    def forward(xx,w):
        h1=np.tanh(xx@w[0]+w[1]);h2=np.tanh(h1@w[2]+w[3]);return h1,h2,h2@w[4]+w[5]
    for ep in range(epochs):
        for sub in np.array_split(rng.permutation(itr),max(1,len(itr)//256)):
            x=X[sub];y=Ys[sub];h1,h2,pred=forward(x,weights)
            dy=(pred-y)/(len(sub)*4)
            dw4=h2.T@dy;db5=dy.sum(0);dh2=(dy@weights[4].T)*(1-h2*h2)
            dw2=h1.T@dh2;db3=dh2.sum(0);dh1=(dh2@weights[2].T)*(1-h1*h1)
            dw0=x.T@dh1;db1=dh1.sum(0)
            grad=[dw0,db1,dw2,db3,dw4,db5];step+=1
            lr=.0025*(.35+.65*(1-ep/epochs))
            for j in range(6):
                mom[j]=.9*mom[j]+.1*grad[j];var[j]=.999*var[j]+.001*grad[j]**2
                weights[j]-=lr*(mom[j]/(1-.9**step))/(np.sqrt(var[j]/(1-.999**step))+1e-8)
        if ep%10==0 or ep==epochs-1:
            v=np.mean((forward(X[iva],weights)[2]-Ys[iva])**2)
            tr=np.mean((forward(X[itr],weights)[2]-Ys[itr])**2);history.append([ep,tr,v])
            if v<best:best=v;bestw=[w.copy() for w in weights]
            if ep%100==0:print(f'train epoch {ep} validation {v:.6g}',flush=True)
    pred=forward(X[ite],bestw)[2]*yscale
    errors=pred-Y[ite]
    net=dict(weights=bestw,yscale=yscale)
    np.savez(DATA/'network.npz',**{f'w{i}':w for i,w in enumerate(bestw)},yscale=yscale)
    np.savez(DATA/'learning.npz',X=X,Y=Y,itr=itr,iva=iva,ite=ite,pred=pred,history=np.array(history))
    report=dict(N=N,split=[a,b-a,N-b],seed=seed,epochs=epochs,architecture=dims,
                test_rmse=np.sqrt(np.mean(errors**2,0)).tolist(),test_relative_L2=float(np.linalg.norm(errors/yscale)/np.linalg.norm(Y[ite]/yscale)),
                test_relative_L2_in_chosen_SI_units=float(np.linalg.norm(errors)/np.linalg.norm(Y[ite])),
                max_absolute_error=np.max(abs(errors),axis=0).tolist(),best_validation_scaled_mse=float(best))
    return net,report

def load_net():
    a=np.load(DATA/'network.npz');return dict(weights=[a[f'w{i}'] for i in range(6)],yscale=a['yscale'])
def initial_temperature(direction,p,eta,flux):
    T0=(p['qIR']/(p['emissivity']*p['sigma'])+3**4)**.25
    if direction>0:return np.array([T0,T0])
    sol=root(lambda T:heat(T,1000,-1,eta,flux,p)[0],np.array([340.,330.]))
    # sunset direction -1 at tau <<0 is full sunlight.
    sol=root(lambda T:heat(T,-1000,-1,eta,flux,p)[0],np.array([340.,330.]))
    assert sol.success
    return sol.x
