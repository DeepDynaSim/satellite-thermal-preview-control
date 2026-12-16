"""Residual bandwidth as a synthesis variable. Assumes exact modal rates."""
import simulate as s,benchmark as r,numpy as np
from scipy.linalg import solve_discrete_lyapunov, eigvalsh
from concurrent.futures import ThreadPoolExecutor
def run():
    out={};cases=[]
    for n in [37,49,65,75]:
        plant,(A,B,E,H,U,P,Y)=r.prepare_plant(s.PARAM,n)
        D=A-B@s.GAIN@H;d=n+1
        def mat(ports,k,j):
            W=ports[1:]*k
            if not j:return D-B[:,1:]@W
            return np.block([[D,np.zeros((2*d,3*(j-1))),B[:,1:]],[-W,np.zeros((3,3*j))],[np.zeros((3*(j-1),2*d)),np.eye(3*(j-1)),np.zeros((3*(j-1),3))]])
        rec={}
        for m in sorted({n,25,30,37}):
            F=U.copy();F[:,d+1+m:]=0
            for k in [1500,2500,3500,5000]:
                rec[f'{m}_{k}']=[float(abs(np.linalg.eigvals(mat(F,k,j))).max()) for j in [0,1,2]]
        F=U.copy();F[:,d+1+30:]=0
        G=mat(F,2500,0)
        # Position scales follow bare angular frequency. Velocity scales are common.
        w=np.r_[1.,s.BETAS[:n]**2/81*np.sqrt(2e4/7.4)]
        t=np.r_[1/w,np.ones(d)];Gn=G*t[None,:]/t[:,None]
        X=solve_discrete_lyapunov(Gn.T,np.eye(2*d));X=(X+X.T)/2
        rec['storage']=[eigvalsh(X)[0],eigvalsh(X)[-1],np.linalg.norm(Gn.T@X@Gn-X+np.eye(2*d),2)]
        out[n]=rec
        prep=plant,(A,B,E,H,F*.5,P,Y)
        for j in [0,1]:
            for kind in [2,4]:cases.append((n,j,kind,prep))
    r.write('band.json',out)
    def dynamic(args):
        n,j,kind,prep=args
        a,_=r.run(kind,prepared=prep,residual_delay=j,filter=kind==4)
        a.pop('runtime_s')
        return n,f'case_{j}_{kind}',a
    with ThreadPoolExecutor(3) as pool:
        for n,k,a in pool.map(dynamic,cases):
            print(n,k,a['tip_rms_m'],flush=True)
            out[n][k]=a;r.write('band.json',out)
if __name__=='__main__':run()
