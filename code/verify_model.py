"""Physical checks and sampling analysis. The loop in the spectral test is linear and unclipped."""
import simulate as s,benchmark as r, field as m, numpy as np
from scipy.linalg import expm,eigvalsh
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from fast_kernel import projection

def layers(n):
    d,k,rho,c=np.array([[.000254,168,2800,960],[.000127,.4,1150,750],[.0254,1.2,30,920],[.000127,.4,1150,750],[.000254,168,2800,960]]).T
    repeats=[2,2,n,2,2];dx=np.repeat(d/repeats,repeats);C=dx*np.repeat(rho*c,repeats)
    res=dx/np.repeat(k,repeats);g=2/(res[:-1]+res[1:])
    def rhs(t,T):
        x=np.clip((t-14.25)/4.25,-1,1);chi=(np.arccos(-x)+x*np.sqrt(1-x*x))/np.pi
        q=g*np.diff(T);a=np.r_[q,0.]-np.r_[0.,q]
        a[0]+=.79*1350*chi-.81*s.PARAM['sigma']*T[0]**4
        a[-1]-=.86*s.PARAM['sigma']*T[-1]**4
        return a/C
    t=np.arange(15001)*.01
    sol=solve_ivp(rhs,(0,150),np.full(len(dx),150.),method='BDF',rtol=1e-9,atol=1e-10,max_step=.1,t_eval=t)
    assert sol.success
    d=sol.y[0]-sol.y[-1];rate=np.gradient(d,.01)
    return [float(v) for v in (d[7500],d[-1],rate.max(),t[np.argmax(rate)])]
def loop(n):
    p,(_,_,_,H,U,_,_)=r.prepare_plant(s.PARAM,n)
    d=2*(n+1);A=p['A'];B=p['B'];J=np.block([[A,B],[np.zeros((4,d+4))]])
    def phi(rate,delay=0,damping=True,details=False):
        Z=expm(J/rate);D=Z[:d,:d]-Z[:d,d:]@s.GAIN@H;E=Z[:d,d+1:]
        W=5000*U[1:]*damping
        if delay:
            D=np.block([[D,np.zeros((d,3*(delay-1))),E],[-W,np.zeros((3,3*delay))],[np.zeros((3*(delay-1),d)),np.eye(3*(delay-1)),np.zeros((3*(delay-1),3))]])
        else:D-=E@W
        lam=np.linalg.eigvals(D);z=lam[np.argmax(abs(lam))]
        if details:return [float(abs(z)),float(abs(np.angle(z))*rate/(2*np.pi))]
        return abs(z)-1.
    rates=[2000,3200,4800,6400,8000,9600,12800,19200,25600]
    grid=np.unique(np.r_[np.arange(2000,26200,200),rates])
    vals=[phi(hz) for hz in grid]
    roots=[brentq(phi,lo,hi) for lo,hi,a,b in zip(grid,grid[1:],vals,vals[1:]) if a*b<0]
    return dict(n=n,top_hz=p['freq'][-1],roots=roots,rates={f:phi(f,details=True) for f in rates},no_damping=phi(6400,damping=False,details=True),delay=[phi(6400,j,details=True) for j in (1,2,3,6)])
def main():
    f=s.DES;D=s.Dscale;P=s.P;W=s.W;A=s.ACL
    L=D@(A.T@P+P@A+W)@D
    p=s.model(5,patches=False)
    out=dict(bare_coupled_Hz=np.sqrt(eigvalsh(p['K'],p['M'])[1])/(2*np.pi),layers={n:layers(n) for n in [8,16,32]},scaled_care=np.linalg.norm(L)/np.linalg.norm(D@W@D),decay=eigvalsh(D@W@D,D@P@D)[0],poles_max_real=np.max(np.real(np.linalg.eigvals(A))))
    b=s.model(37);out['modal_m_per_K']=b['tip']@b['rq'][1:];out['static_exact']=.0
    p=s.PARAM;z=(p['h']+p['hp'])/2;add=2*p['Ep']*p['bp']*(p['hp']**3/12+p['hp']*z**2)
    out['static_exact']=p['alpha_cte']/p['h']*(p['L']**2/2-add/(p['D']+add)*sum(.5*(p['L']-i-.25) for i in [0,1.8,4.5]))
    out['meshes']={}
    for ne in [60,120,240]:
        base,_=m.assemble(ne,6,patches=False);fe,_=m.assemble(ne,37)
        freq=s.BETAS[:6]**2/p['L']**2*np.sqrt(p['D']/p['mu'])/(2*np.pi)
        out['meshes'][ne]=[len(fe['edges'])-1,np.max(abs(base['freq']/freq-1)),np.linalg.solve(fe['full_K'],fe['full_g'].sum(1))[-2],fe['freq'][0]]
    rng=np.random.default_rng(16012);worst=0.;modes=[0]*4
    for i in range(12000):
        a=rng.normal(size=4)/s.LIMITS;c=rng.normal(size=4)*s.LIMITS*2;base=rng.normal(size=4)*s.LIMITS
        b=rng.uniform(-1.2,1.2)*np.abs(a)@s.LIMITS
        u,act,slack=projection(c,a,b,base,s.LIMITS,np.diag(s.R).copy())
        modes[0 if not act else 3 if slack else 1 if a@np.clip(base,-s.LIMITS,s.LIMITS)<=b+1e-10 else 2]+=1
        worst=max(worst,a@u-b-slack,np.max(abs(u)/s.LIMITS)-1,abs(slack-max(0,-np.abs(a)@s.LIMITS-b)))
    out.update(max_violation=worst,branches=modes)
    out['spectra']=[]
    for n in (5,15,25,37,49,65):
        entry=loop(n);out['spectra'].append(entry)
        r.write('checks.json',out)
    print('Done')
if __name__=='__main__':main()
