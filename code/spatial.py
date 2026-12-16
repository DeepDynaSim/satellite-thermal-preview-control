"""Causal sparse thermometry on an independent Hermite plant."""
import simulate as s, benchmark as r, field as m, numpy as np
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from scipy.integrate import solve_ivp
from scipy.linalg import expm

def compliance(p,n):
    patches=[(0,.5),(1.8,2.3),(4.5,5.)]
    cells=np.linspace(0,p['L'],n+1)
    Dadd=2*p['Ep']*p['bp']*(p['hp']**3/12+p['hp']*((p['h']+p['hp'])/2)**2)
    e=np.unique(np.r_[cells,np.ravel(patches)])
    g,w=np.polynomial.legendre.leggauss(12)
    w=np.hstack([(b-a)/2*w for a,b in zip(e,e[1:])])
    x=np.hstack([(a+b+(b-a)*g)/2 for a,b in zip(e,e[1:])])
    U=np.zeros((len(x),n))
    for a,b in zip(e,e[1:]):
        mid=(a+b)/2;z=np.clip(x,a,b)
        D=p['D']+Dadd*any(l<=mid<=u for l,u in patches)
        U[:,int(mid*n/p['L'])]+=p['D']*p['alpha_cte']/p['h']/D*(x*(z-a)-(z*z-a*a)/2)
    phi=s.modes(x,s.NC,p)[0]
    return np.vstack((np.zeros(n),np.linalg.solve((phi.T*w)@phi,(phi.T*w)@U)))

def experiment():
    p=s.PARAM.copy();n=48;d=38;grid=np.arange(12001)*.01
    sol=solve_ivp(lambda t,y:m.spatial_rhs(t,y,n,p),[0,120],np.full(2*n,s.initial_temperature(1,p,.3,1.)[0]),rtol=2e-10,atol=2e-9,t_eval=grid)
    assert sol.success
    T=sol.y.reshape(2,n,-1).transpose(2,0,1)
    plant,stuff=m.assemble(240,ncells=n);gt=plant['gt']
    E=np.vstack((np.zeros((d,n)),np.linalg.solve(plant['M'],gt)))
    Z=expm(np.block([[plant['A'],plant['B'],E],[np.zeros((4+n,2*d+4+n))]])*r.DT)
    Ad,Bd,Eg=[np.ascontiguousarray(a) for a in (Z[:2*d,:2*d],Z[:2*d,2*d:2*d+4],Z[:2*d,2*d+4:])]
    delta=T[:,0]-T[:,1];static=np.zeros((len(grid),d));static[:,1:]=delta@np.linalg.solve(plant['K'][1:,1:],gt[1:]).T
    C=compliance(p,n);assert np.max(abs(C.sum(1)-s.DES['rq']))<1e-12
    out=dict(elements=len(plant['edges'])-1,span_K=np.ptp(delta[-1]),rtip_m=static[-1,1:]@plant['tip'],cases={})
    traces={'time':grid,'delta':delta,'static':static[:,1:]@plant['tip']}
    # Same embedded reference model for both the 48 and 6 temperature-pair cases.
    for label,count,deg,bias in [('all',48,0,0),('six',6,3,0),('offset',6,3,.01),('three',3,2,0)]:
        ix=np.round(np.linspace(0,n-1,count)).astype(int);L=np.vander(np.linspace(-1,1,n),deg+1)
        G=np.eye(n) if count==n else L@np.linalg.pinv(L[ix])
        Y=T[:,:,ix].copy();Y[:,0]+=bias
        est=Y@G.T;de=est[:,0]-est[:,1]
        traces[label+'_est']=de[:,::5]
        # One-sided derivatives, zero history before t=0. No look-ahead.
        u=de@C.T
        def back(X):
            return np.diff(X,axis=0,prepend=X[:1])/.01
        v=back(u);acc=back(v)
        ref=np.c_[u,v];ff=np.c_[np.zeros_like(v),-v@np.linalg.solve(s.DES['M'],s.DES['C']).T-acc]
        out[label]=dict(cells=ix.tolist(),rmse_K=np.sqrt(np.mean((de-delta)**2)))
        means=est.mean(2)
        def run(args):
            a,b,c,h=args
            tr,met,peak=m.spatial_mechanics(4 if b else 2,r.DT,768000,Ad,Bd,Eg,means,delta,static,plant['tip'],plant['H'],s.DES['rq'],s.DES['A'],s.DES['B'],s.GAIN,s.P,s.Q,s.W,s.R,s.LIMITS,h*np.diag([0.,5000,5000,5000])@stuff[4],*r.NET['weights'],r.NET['yscale'],s.sc,r.thermal_parameters(p),s.DES['F1'],s.DES['F2'],ref,ff,bool(a),bool(c))
            assert np.all(np.isfinite(met)) and np.max(peak/s.LIMITS)<1.00001
            key=label+'_'+''.join(map(str,args))
            if c and h:traces[key]=tr[:,3:9]
            if key=='six_1111':
                shape=plant['V'][::2,:]
                xx=plant['edges']
                exact=(static[::10,1:]@shape.T)
                dyn=tr[::10,12:]@shape.T
                assert np.max(abs(dyn[:,-1]-tr[::10,3]))<1e-12
                np.savez_compressed(s.DATA/'motion.npz',x=xx[1::3],time=grid[::10],w=exact[:,::3].astype('f'),v=dyn[:,::3].astype('f'),Tf=T[::10,0].astype('f'))
            entry=dict(zip(['internal_cost','tip_m','angle_as','active','infeasible'],met))
            entry['peak']=peak.tolist()
            return key,entry
        cases=list(product([0,1],repeat=4)) if label=='six' else [(a,b,1,1) for a,b in product([0,1],repeat=2)]
        with ThreadPoolExecutor(3) as pool:
            for k,res in pool.map(run,cases):
                out['cases'][k]=res;print(k,round(res['tip_m']*1e6,4),flush=True)
        r.write('spatial.json',out)
        if label=='six':
            # Retain the same low-order projection and remove columns above mode 30.
            full=stuff[4]
            limited=full.copy()*.5
            limited[:,d+31:]=0.
            stuff=(*stuff[:4],limited,*stuff[5:])
            label='band'
            for bits in [(1,0,1,1),(1,1,1,1)]:
                key,res=run(bits);out['cases'][key]=res
            r.write('spatial.json',out)
            stuff=(*stuff[:4],full,*stuff[5:])
    np.savez_compressed(s.DATA/'spatial.npz',**{k:a[::10] for k,a in traces.items()})
if __name__=='__main__':experiment()
