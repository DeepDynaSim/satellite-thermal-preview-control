"""Closed-loop experiments, ablation, independent test labels and extrapolation."""
import simulate as s, benchmark as r, fit, numpy as np, json
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial.distance import cdist
from scipy.stats import bootstrap
a=np.load(s.DATA/'learning.npz');poly=np.load(s.DATA/'polynomial.npz');rb=np.load(s.DATA/'rbf.npz')
pn=poly['coef'],poly['powers']
rn={'weights':[rb['centers'],np.array([float(rb['gamma'])]),rb['beta'],np.zeros(4),np.eye(4),np.zeros(4)],'yscale':np.ones(4)}
X=a['X'];Y=a['Y'];ys=r.NET['yscale']
def forward(X,m):
    p=m['weights']
    return (np.tanh(np.tanh(X@p[0]+p[1])@p[2]+p[3])@p[4]+p[5])*m['yscale']
def errors(X,Y,m=r.NET):
    preds={'MLP':forward(X,m),'cubic':np.prod(X[:,None,:]**pn[1][None,:,:],axis=2)@pn[0],
           'RBF':np.c_[np.ones(len(X)),X,np.exp(-float(rb['gamma'])*cdist(X,rb['centers'],'sqeuclidean'))]@rb['beta']}
    return {k:dict(rel=np.linalg.norm((p-Y)/ys)/np.linalg.norm(Y/ys),rmse=np.sqrt(np.mean((p-Y)**2,0)).tolist(),max=np.max(abs(p-Y),0).tolist()) for k,p in preds.items()}
def labels(X,p=s.PARAM,h=.12):
    mean=280+55*X[:,0];T=np.c_[mean+20*X[:,1],mean-20*X[:,1]]
    return r.forecast_many(T,18*np.arctanh(X[:,2]),X[:,3],.3+.08*X[:,4],1+.2*X[:,5],r.thermal_parameters(p),r.cached_kernels(h=h),h)
def scores():
    assert np.array_equal(np.sort(np.r_[a['itr'],a['iva'],a['ite']]),np.arange(len(X)))
    out={k:errors(X[a[k]],Y[a[k]]) for k in ['iva','ite']}
    rng=np.random.default_rng(83726);xo=X[rng.choice(a['ite'],512,replace=False)].copy()
    xo[:,5]=rng.choice([-1.,1.],len(xo))*rng.uniform(1,1.75,len(xo))
    out['extreme_flux']=errors(xo,labels(xo))
    te=X[a['ite']];y=Y[a['ite']]
    out['replication_max']=np.max(abs(labels(te)-y),axis=0).tolist()
    out['refine_rel']=np.linalg.norm((labels(te,h=.03)-y)/ys)/np.linalg.norm(y/ys)
    out['Gshift_rel']=np.linalg.norm((labels(te,{**s.PARAM,'G':45.5})-y)/ys)/np.linalg.norm(y/ys)
    out['yscale']=ys.tolist();out['rbf']=[float(rb['gamma']),float(rb['ridge'])]
    arr=[]
    for i in range(320):
        row=json.loads((s.DATA/f'lhs_cases/case_{i:04d}.json').read_text())['results']
        assert all(not v['failure'] for v in row.values())
        arr.append([row[k]['tip_rms_m'] for k in ('LQR','Oracle24','RawNN','FilteredNN')])
    arr=np.array(arr)
    for j,k in enumerate(['preview','raw','guarded'],1):
        z=1-arr[:,j]/arr[:,0]
        out[k]=dict(q=np.quantile(z,[0,.05,.5,.95,1]).tolist(),positive=int(sum(z>0)),ci=np.percentile(np.median(rng.choice(z,(10000,len(z)),replace=True),axis=1),[2.5,97.5]).tolist())
    r.write('learning.json',out)
def dynamics():
    prep=r.prepare_plant(s.PARAM);nets={'LQR':(2,dict(filter=False)),'preview':(3,dict(filter=False)),'cubic':(6,dict(polynomial_model=pn)),'RBF':(8,dict(net=rn)),'raw':(4,dict(filter=False)),'MLP':(4,{}),'ungated':(4,dict(gate=False)),'frozen':(3,dict(filter=False,frozen=True))}
    cases=[]
    for direction in (1.,-1.):
        for name,(k,kw) in nets.items():cases.append((name+('_exit' if direction>0 else '_entry'),k,dict(direction=direction,prepared=prep,**kw)))
    for b in (0.,.01,.1):
        for k in (2,4):
            noise=np.zeros(14);noise[0]=b
            noise[9:]=[.02/206264.806,.02/206264.806,5e-9,5e-9,5e-9]
            cases.append((f'obs_{k}_{b}',k,dict(observer=True,filter=k==4,obsdesign=r.observer_design(process_cov=1e-12),noise=noise,prepared=prep)))
    for k in (2,4):
        for n,hz in ((37,12800),(65,6400),(65,12800),(65,25600)):
            cases.append((f'modes_{k}_{n}_{hz}',k,dict(n=n,filter=k==4,dt=1/hz,stride=hz//10)))
    for delay in [1,2,3,6]:
        cases.append((f'delay_{delay}',4,dict(residual_delay=delay,prepared=prep)))
    for h in [6.,12.,36.,48.]:cases.append((f'horizon_{int(h)}',3,dict(H=h,filter=False,prepared=prep)))
    for d in [.3,3.,10.]:
        for k in (2,4):cases.append((f'width_{k}_{d}',k,dict(p={**s.PARAM,'w':d},filter=k==4,prepared=prep)))
    out={};traces={}
    def go(c):
        name,k,kw=c;met,tr=r.run(k,**kw);met.pop('runtime_s')
        return name,met,tr
    with ThreadPoolExecutor(3) as pool:
        for name,met,tr in pool.map(go,cases):
            out[name]=met;print(name,round(met['tip_rms_m']*1e6,4),met['failure'],flush=True)
            if name.endswith(('_entry','_exit')):traces[name]=tr
            r.write('runs.json',out)
    np.savez_compressed(s.DATA/'traces.npz',**traces)
def seeds():
    result={}
    for seed in range(1121,1126):
        net,met=fit.train_variant(seed=seed)
        met['exit_um']=r.run(4,net=net)[0]['tip_rms_m']*1e6;result[seed]=met
        r.write('seeds.json',result)
if __name__=='__main__':
    scores()
    with ThreadPoolExecutor(2) as pool:
        a1=pool.submit(dynamics);a2=pool.submit(seeds);a1.result();a2.result()
