"""Independent cubic Hermite FE assembly and conservative spanwise heat model."""
import benchmark as r
import simulate as s
import numpy as np,json,time
from scipy.linalg import eigh,expm
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import eigsh
from scipy.integrate import solve_ivp
from numba import njit
from dynamics import features
from fast_kernel import thermal,projection

def hermite(v,ell):
    N=np.array([1-3*v*v+2*v**3,ell*(v-2*v*v+v**3),3*v*v-2*v**3,ell*(-v*v+v**3)])
    Nd=np.array([(-6*v+6*v*v)/ell,1-4*v+3*v*v,(6*v-6*v*v)/ell,-2*v+3*v*v])
    Ndd=np.array([(-6+12*v)/ell**2,(-4+6*v)/ell,(6-12*v)/ell**2,(-2+6*v)/ell])
    return N,Nd,Ndd

def assemble(ne=120,nm=37,p=s.PARAM,patches=True,ncells=24):
    edges=np.unique(np.round(np.r_[np.linspace(0,p['L'],ne+1),0,.5,1.8,2.3,4.5,5.],12))
    ne=len(edges)-1;nf=2*(ne+1);M=np.zeros((nf,nf));K=np.zeros_like(M);mh=np.zeros(nf)
    Mhh=p['Jhub'];g=np.zeros((nf,ncells));force=np.zeros((nf,3));probe=np.zeros((3,nf))
    projection=np.zeros((s.NC,nf));gram=np.zeros((s.NC,s.NC))
    gx,gw=np.polynomial.legendre.leggauss(5);zc=(p['h']+p['hp'])/2
    starts=np.array([0,1.8,4.5]);ends=starts+.5
    for e,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        dofs=np.arange(2*e,2*e+4);ell=b-a;mid=(a+b)/2
        zone=np.flatnonzero((mid>=starts)&(mid<=ends));on=bool(len(zone)) and patches
        mu=p['mu']+(2*p['rhop']*p['bp']*p['hp'] if on else 0)
        D=p['D']+(2*p['Ep']*p['bp']*(p['hp']**3/12+p['hp']*zc**2) if on else 0)
        # Split every element at thermal-cell boundaries as well.
        cuts=np.unique(np.round(np.r_[a,b,np.linspace(0,p['L'],ncells+1)[(np.linspace(0,p['L'],ncells+1)>a+1e-11)&(np.linspace(0,p['L'],ncells+1)<b-1e-11)]],12))
        for aa,bb in zip(cuts[:-1],cuts[1:]):
            for x,w in zip((aa+bb)/2+(bb-aa)*gx/2,gw*(bb-aa)/2):
                N,Nd,Ndd=hermite((x-a)/ell,ell);radius=p['Rhub']+x
                M[np.ix_(dofs,dofs)]+=w*mu*np.outer(N,N);K[np.ix_(dofs,dofs)]+=w*D*np.outer(Ndd,Ndd)
                mh[dofs]+=w*mu*radius*N;Mhh+=w*mu*radius**2
                cell=min(int(x/p['L']*ncells),ncells-1)
                g[dofs,cell]+=w*p['D']*p['alpha_cte']/p['h']*Ndd
                if on:
                    j=zone[0];force[dofs,j]+=w*2*p['Ep']*p['bp']*p['d31']*zc*Ndd
                    probe[j,dofs]+=w*p['h']/(2*.5)*Ndd
                phi=s.modes(np.array([x]),s.NC,p)[0][0]
                projection[:,dofs]+=w*np.outer(phi,N);gram+=w*np.outer(phi,phi)
    free=np.arange(2,nf);Mc=M[np.ix_(free,free)];Kc=K[np.ix_(free,free)]
    # Shift-invert avoids loss of the lowest eigenvalues when the mesh's largest
    # eigenvalue grows as ell^-4.
    eig,V=eigsh(csc_matrix(Kc),k=nm,M=csc_matrix(Mc),sigma=0.,which='LM',tol=1e-11,v0=np.ones(len(free)))
    order=np.argsort(eig);eig=eig[order];V=V[:,order];assert np.all(eig>0);om=np.sqrt(eig)
    mass=np.zeros((nm+1,nm+1));mass[0,0]=Mhh;mass[0,1:]=mass[1:,0]=mh[free]@V;mass[1:,1:]=np.eye(nm)
    stiff=np.diag(np.r_[0,eig]);damp=np.diag(np.r_[0,2*p['zeta']*om])
    act=np.zeros((nm+1,4));act[0,0]=1;act[1:,1:]=V.T@force[free]
    gt=np.vstack((np.zeros(ncells),V.T@g[free]));G=gt.sum(1)
    mi=np.linalg.inv(mass);d=nm+1
    A=np.block([[np.zeros((d,d)),np.eye(d)],[-mi@stiff,-mi@damp]])
    B=np.vstack((np.zeros((d,4)),mi@act));E=np.r_[np.zeros(d),mi@G]
    rq=np.r_[0,np.linalg.solve(stiff[1:,1:],G[1:])]
    hs=np.zeros((s.ND,d));hs[0,0]=1;hs[1:,1:]=np.linalg.solve(gram,projection[:,free]@V)
    selector=np.block([[hs,np.zeros_like(hs)],[np.zeros_like(hs),hs]])
    tip=V[-2] # last displacement in free node order
    sensor=np.zeros((5,2*d));sensor[0,0]=1;sensor[1,d]=1;sensor[2:5,1:d]=probe[:,free]@V
    port=np.c_[np.zeros((4,d)),act.T]-np.c_[np.zeros((4,s.ND)),s.DES['F'].T]@selector
    plant={'M':mass,'K':stiff,'C':damp,'F':act,'G':G,'A':A,'B':B,'E':E,'rq':rq,'tip':tip,'gt':gt,'nm':nm,'edges':edges,'free':free,'V':V,'full_K':Kc,'full_g':g[free],'freq':om/(2*np.pi),'H':selector,'sensor':sensor}
    zz=expm(np.block([[A,B,E[:,None]],[np.zeros((5,2*d+5))]])*r.DT)
    stuff=(zz[:2*d,:2*d],zz[:2*d,2*d:2*d+4],zz[:2*d,-1],selector,port,np.c_[np.zeros((4,d)),act.T],sensor)
    return plant,stuff

def spatial_rhs(t,flat,ncells,p,gradient=.25,shadow_sweep=3.,conductivity=.5):
    T=flat.reshape(2,ncells);dx=p['L']/ncells;x=(np.arange(ncells)+.5)*dx
    chi=(1+np.tanh((t-20-shadow_sweep*x/p['L'])/p['w']))/2
    solar=(p['absorptivity']-p['eta'])*p['S']*np.cos(p['beta'])*chi*(1+gradient*(2*x/p['L']-1))
    lap=np.empty_like(T);lap[:,1:-1]=(T[:,:-2]-2*T[:,1:-1]+T[:,2:])/dx**2
    lap[:,0]=(T[:,1]-T[:,0])/dx**2;lap[:,-1]=(T[:,-2]-T[:,-1])/dx**2
    ca=p['mu']*p['c']/(2*p['width']);delta=T[0]-T[1]
    td=np.array([solar+p['qIR']-p['G']*delta,p['qIR']+p['G']*delta])-p['emissivity']*p['sigma']*(T**4-3**4)+conductivity*lap
    return (td/ca).ravel()

@njit(cache=True,nogil=True)
def spatial_mechanics(kind,dt,steps,Ad,Bd,Eg,Tgrid,delta_grid,static_grid,tip,H,rq,
    A,B,K,P,Q,W,R,limits,portgain,w0,b0,w1,b1,w2,b2,yscale,sc,pnom,F1,F2,refgrid,fgrid,fieldaware,filtered):
    d=len(tip)+1;y=np.zeros(2*d);y[:d]=static_grid[0]
    tr=np.zeros((steps//64+1,12+d-1));nr=0;cost=0.;ss=0.;sa=0.;active=0.;infeasible=0.;peak=np.zeros(4)
    for j in range(steps+1):
        t=j*dt;i=min(j//64,len(Tgrid)-1);v=(j%64)/64.;k=max(i-1,0);l=min(i+1,len(Tgrid)-1)
        T=Tgrid[i]*(1+v)-Tgrid[k]*v;delta=delta_grid[i]*(1-v)+delta_grid[l]*v
        stat=static_grid[i]*(1-v)+static_grid[l]*v
        td,tdd,dc=thermal(T,t-20,1.,.3,1.,pnom);diff=T[0]-T[1];dd=td[0]-td[1]
        reference=np.concatenate((rq*diff,rq*dd));f=F1*dd+F2*(tdd[0]-tdd[1])
        if fieldaware:
            reference=refgrid[i]*(1+v)-refgrid[k]*v
            f=fgrid[i]*(1+v)-fgrid[k]*v
        x=H@y-reference;base=-K@x
        u=base.copy();aux=-portgain@y
        if kind==4:
            xx=features(T,t-20,1.,.3,1.)
            pred=(np.tanh(np.tanh(xx@w0+b0)@w1+b1)@w2+b2)*yscale
            activity=np.sum(td*td)+(.3*dc)**2;u+=activity/(activity+1e-8)*pred

        u+=aux;act=0.;slack=0.
        if filtered:
            a=2*B.T@P@x;bound=-.25*(x@W@x)+2*abs(x@P@(f+B@aux))-2*x@P@(A@x+f)
            u,act,slack=projection(u,a,bound,base+aux,limits,np.diag(R).copy())
        else:u=np.minimum(np.maximum(u,-limits),limits)
        vib=tip@(y[:d]-stat)[1:];running=x@Q@x+u@R@u
        ss+=vib*vib;sa+=y[0]**2;active+=act;infeasible+=slack>1e-8;peak=np.maximum(peak,np.abs(u))
        if j%64==0:
            tr[nr,0]=t;tr[nr,1:3]=T;tr[nr,3]=vib;tr[nr,4]=y[0];tr[nr,5:9]=u;tr[nr,9]=running;tr[nr,10]=act;tr[nr,11]=slack;tr[nr,12:]=y[1:d]-stat[1:];nr+=1
        if j<steps:
            cost+=dt*running
            ii=min((j+1)//64,len(Tgrid)-2);vv=(j+1)/64.-ii
            dn=delta_grid[ii]*(1-vv)+delta_grid[ii+1]*vv
            y=Ad@y+Bd@u+Eg@((delta+dn)/2)
    return tr[:nr],np.array([cost,np.sqrt(ss/(steps+1)),np.sqrt(sa/(steps+1))*206264.806,active/(steps+1),infeasible]),peak
