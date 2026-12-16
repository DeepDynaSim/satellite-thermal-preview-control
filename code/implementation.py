"""Periodic observer, heat assumptions and a host-side timing distribution."""
import simulate as s,benchmark as r,numpy as np,time,platform
from scipy.integrate import solve_ivp
from dynamics import forecast_one,features
from fast_kernel import projection
from numba import njit
def check():
    plant,(Ad,Bd,Ed,H,port,fullport,Cplant)=r.prepare_plant(s.PARAM)
    U=np.diag([0,5000,5000,5000])@port
    floors={}
    for q in [1e-6,1e-8,1e-10,1e-12]:
        Ao,Bo,Eo,L,C=r.observer_design(process_cov=q);ny=76;no=12
        F=np.block([[Ad-Bd@U,-Bd@s.GAIN],[-Bo@U,Ao-Bo@s.GAIN]])
        correction=np.block([[np.eye(ny),np.zeros((ny,no))],[L@Cplant,np.eye(no)-L@C]])
        T=np.eye(ny+no)
        for j in range(32):
            if (j*5)//32!=((j-1)*5)//32:T=correction@T
            T=F@T
        floors[q]=np.max(abs(np.linalg.eigvals(T)))
    thermal={}
    for beta,eta,c in [(20,.3,1044),(0,.3,1044),(40,.3,1044),(20,.22,1044),(20,.38,1044),(20,.3,1044+1.404*350/7.4)]:
        p={**s.PARAM,'beta':np.deg2rad(beta),'c':c}
        sol=solve_ivp(lambda t,T:s.heat(T,t-20,1.,eta,1.,p)[0],(0,120),s.initial_temperature(1,p,eta,1),rtol=1e-10,atol=1e-9,t_eval=np.arange(1201)*.1)
        T=sol.y.T;td,_=s.heat(T,sol.t-20,1.,eta,1.,p)
        thermal[f'{beta}_{eta}_{c}']=[T[-1,0]-T[-1,1],max(td[:,0]-td[:,1])]
    T=np.array([260.,255.]);ps=r.thermal_parameters(s.PARAM);kern=r.KERNELS[24.]
    @njit
    def pred(z,w0,b0,w1,b1,w2,b2,ys):
        return (np.tanh(np.tanh(z@w0+b0)@w1+b1)@w2+b2)*ys
    w=r.NET['weights'];ys=r.NET['yscale'];z=features(T,0.,1.,.3,1.)
    stats={}
    for n,f in [('MLP',lambda:pred(z,*w,ys)),('quadrature',lambda:forecast_one(T,0.,1.,.3,1.,ps,kern,.12))]:
        runs=[]
        for _ in range(100):f()
        for _ in range(10000):
            t=time.perf_counter_ns();f();runs.append((time.perf_counter_ns()-t)/1000)
        stats[n]=np.percentile(runs,[50,95,99,100]).tolist()
    r.write('implementation.json',dict(observer=floors,heat=thermal,timing_us=stats,platform=platform.machine(),cpu=platform.processor(),python=platform.python_version()))
if __name__=='__main__':check()
