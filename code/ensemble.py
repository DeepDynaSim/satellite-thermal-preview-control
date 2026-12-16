from benchmark import *
def uncertainty(N=320,workers=4,resume=False):
    seed=20261004;design=qmc.LatinHypercube(9,seed=seed).random(N)
    bounds=np.array([[.8,1.2],[.9,1.1],[.8,1.2],[.7,1.3],[.5,1.5],[.7,1.],[.22,.38],[.9,1.1],[0,1]])
    values=qmc.scale(design,bounds[:,0],bounds[:,1]);values[:,8]=np.where(values[:,8]<.5,-1.,1.)
    np.savez(DATA/'lhs_design.npz',unit=design,parameters=values,seed=seed)
    def case(i):
        a=values[i];p=s.PARAM.copy()
        for key,factor in zip(['D','mu','c','G','zeta'],a[:5]):p[key]*=factor
        prepared=prepare_plant(p,37,a[5]);res={}
        for label,kind,filt in [('LQR',2,False),('Oracle24',3,False),('RawNN',4,False),('FilteredNN',4,True)]:
            r,_=run(kind,p=p,eff=a[5],eta=a[6],flux=a[7],direction=a[8],filter=filt,prepared=prepared)
            res[label]=r
        path=DATA/'lhs_cases';path.mkdir(exist_ok=True);write(f'lhs_cases/case_{i:04d}.json',{'index':i,'parameters':a.tolist(),'results':res})
        return i,res
    # Compile before threading to avoid duplicate LLVM compilation.
    run(2,end=.01)
    results=[None]*N;start=time.perf_counter()
    if resume:
        for i in range(N):
            path=DATA/'lhs_cases'/f'case_{i:04d}.json'
            if path.exists():
                previous=json.loads(path.read_text())
                assert np.array_equal(np.array(previous['parameters']),values[i]),'Resume design differs'
                assert set(previous['results'])=={'LQR','Oracle24','RawNN','FilteredNN'}
                results[i]=previous['results']
        print('Resuming',sum(x is not None for x in results),'verified saved pairs',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(case,i):i for i in range(N) if results[i] is None}
        for f in concurrent.futures.as_completed(futures):
            i,r=f.result();results[i]=r
            done=sum(x is not None for x in results)
            if done%8==0:print(f'LHS {done}/{N}; elapsed {time.perf_counter()-start:.1f}s',flush=True)
    rng=np.random.default_rng(55041);summary={}
    for label in ['Oracle24','RawNN','FilteredNN']:
        summary[label]={}
        for met in ['cost','tip_rms_m','angle_rms_arcsec']:
            base=np.array([x['LQR'][met] for x in results]);target=np.array([x[label][met] for x in results]);ratio=target/base;diff=target-base
            indices=rng.integers(0,N,(10000,N));bootmedian=np.median(ratio[indices],axis=1);bootmean=np.mean(diff[indices],axis=1)
            summary[label][met]={'median_ratio':float(np.median(ratio)),'q05_q95':np.quantile(ratio,[.05,.95]).tolist(),'min_max':np.array([ratio.min(),ratio.max()]).tolist(),'median_ratio_bootstrap95':np.quantile(bootmedian,[.025,.975]).tolist(),'mean_paired_difference':float(diff.mean()),'mean_difference_bootstrap95':np.quantile(bootmean,[.025,.975]).tolist(),'wins':int(np.sum(ratio<1))}
    write('lhs_report.json',{'N':N,'seed':seed,'bounds':bounds.tolist(),'parameter_order':['D/D0','mu/mu0','c/c0','G/G0','zeta/zeta0','piezo_efficiency','eta','solar_scale','direction'],'duration_s':120,'native_dt':DT,'results':results,'paired_summary':summary,'elapsed_s':time.perf_counter()-start})

if __name__=='__main__':uncertainty()
