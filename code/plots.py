"""Print and vector figures for the article."""
import simulate as s
import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Polygon,Circle
from matplotlib.ticker import MaxNLocator
D=s.DATA;F=s.FIG;A='#163959';B='#007970';C='#c45423';E='#8c427a'
plt.rcParams.update({'font.size':9.5,'axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':A,'xtick.color':A,'ytick.color':A,'axes.edgecolor':'#8091a0','axes.titlecolor':A,'axes.titleweight':'bold','axes.titlesize':10,'legend.frameon':False,'legend.fontsize':8.5,'pdf.fonttype':42,'lines.linewidth':1.65,'savefig.pad_inches':.045})
def new(h=2.58):
    fig,ax=plt.subplots(1,2,figsize=(7.05,h),layout='constrained')
    for a in ax:a.grid(axis='y',color='#dde6ee',linewidth=.65);a.set_axisbelow(True)
    return fig,*ax
def end(fig,name):
    for ext in ('png','pdf'):fig.savefig(F/(name+'.'+ext),dpi=420,bbox_inches='tight',metadata={'Creator':'Caglar Uyulan'} if ext=='pdf' else {'Software':'Matplotlib'})
    plt.close(fig)
def j(name):return json.loads((D/(name+'.json')).read_text())
def main():
    fig,ax=plt.subplots(figsize=(7.05,2.30));ax.axis('off');ax.set(xlim=(-2.5,9.65),ylim=(-1.95,2.65))
    ax.add_patch(Rectangle((-2,-.96),2,1.92,facecolor='#dfebf1',edgecolor=A))
    ax.text(-1,0,'Rigid\nhub',ha='center',va='center',color=A,weight='bold')
    ax.add_patch(Rectangle((0,-.31),9,.62,facecolor='#d7ebe9',edgecolor=A))
    ax.text(5.06,0,'9 m flexible appendage',ha='center',va='center',fontsize=8.5,color=A)
    for x in [0.,1.8,4.5]:
        for y in [.31,-.45]:ax.add_patch(Rectangle((x,y),.5,.14,color=C))
    for x in (np.array([0,9,19,28,38,47])+.5)*9/48:
        for y in [.56,-.56]:ax.plot(x,y,'o',ms=4,color=B)
    for x in np.linspace(1,8.7,9):ax.annotate('',xy=(x,.79),xytext=(x-.4,1.65),arrowprops={'arrowstyle':'->','color':C,'lw':1.4})
    ax.text(4.5,1.94,'Absorbed sunlight during eclipse exit',ha='center',color=C,weight='bold')
    ax.annotate('',xy=(9,-1.02),xytext=(0,-1.02),arrowprops={'arrowstyle':'->','color':A})
    for x in [0,1.8,4.5,9]:ax.text(x,-1.22,f'{x:g}',ha='center',va='top',color=A)
    ax.text(6.95,-1.22,'Span (m)',va='top',color=A)
    ax.text(-2.34,1.47,'●  Sensors',color=B,weight='bold');ax.text(-2.34,-1.65,'■  PZT pairs',color=C,weight='bold')
    fig.subplots_adjust(left=.005,right=.99,top=.99,bottom=.005);end(fig,'geometry')
    a=dict(np.load(D/'traces.npz'));fig,x,y=new()
    for k,c,ls in [('LQR',A,'-'),('MLP',B,'-'),('frozen',C,'--')]:
        tr=a[k+'_exit'];t=tr[:,0];x.plot(t,tr[:,6]*1e6,ls,color=c,label={'MLP':'Guarded MLP','frozen':'Frozen','LQR':'LQR'}[k])
        y.plot(t,tr[:,9]*1000,ls,color=c)
    for ax,tit,lab in [(x,'(a)  Dynamic tip error','Tip error (µm)'),(y,'(b)  Hub torque','Torque (mN m)')]:
        ax.set_xlim(8,58);ax.set_title(tit,loc='left');ax.set(xlabel='Time (s)',ylabel=lab);ax.axvline(20,ls=':',color='#838e99',lw=1)
    x.legend(loc='lower right',borderpad=0);end(fig,'nominal')
    fig,x,y=new()
    b=j('learning');q=['MLP','cubic','RBF'];xx=np.arange(3)
    for i,(k,c,n) in enumerate([('ite',A,'Test'),('extreme_flux',C,'Flux shift')]):
        x.bar(xx+(i-.5)*.36,[100*b[k][f]['rel'] for f in q],width=.35,label=n,color=c)
    x.set_xticks(xx,['MLP','Cubic','RBF']);x.set_ylabel('Scaled relative error (%)');x.legend(loc='upper left')
    x.set_title('(a)  Preview approximation',loc='left')
    arr=[]
    for i in range(320):
        z=j(f'lhs_cases/case_{i:04d}')['results'];arr.append([z[k]['tip_rms_m'] for k in ('LQR','FilteredNN')])
    z=np.array(arr);y.scatter(z[:,0]*1e6,z[:,1]*1e6,s=9,alpha=.72,c=B,lw=0)
    y.plot([1,10000],[1,10000],'--',color=C,lw=1);y.set(xscale='log',yscale='log',xlabel='Feedback RMS (µm)',ylabel='Guarded MLP RMS (µm)')
    lim=[.83*z.min()*1e6,1.16*z.max()*1e6];y.set_xlim(lim);y.set_ylim(lim);y.set_title('(b)  Paired uncertainty cases',loc='left');end(fig,'learning')
    fig,x,y=new()
    b=j('checks')['spectra']
    for h,col in zip(b[-3:],[A,B,C]):
        rates=np.array([int(f) for f in h['rates']]);v=np.log([z[0] for z in h['rates'].values()])*rates
        x.plot(rates/1000,v,'o-',ms=4,color=col,label=str(h['n'])+' modes')
    x.set_yscale('symlog',linthresh=1.);x.axhline(0,color=A,lw=.7);x.set(xlabel='Update rate (kHz)',ylabel='Growth rate (1/s)');x.set_title('(a)  Full residual feedback',loc='left');x.legend(loc='upper right')
    b=j('band')
    for j0,c,n in [(0,A,'No delay'),(1,B,'One sample'),(2,C,'Two samples')]:
        y.plot([int(k) for k in b], [6400*np.log(z['30_2500'][j0]) for z in b.values()],['o-','x--','s-'][j0],color=c,label=n,ms=5)
    y.axhline(0,color=A,lw=.7);y.set_xticks([37,49,65,75]);y.set_ylim(-5,46)
    y.set(xlabel='Elastic modes in plant',ylabel='Growth rate (1/s)');y.set_title('(b)  Modes 6–30 at 6.4 kHz',loc='left');y.legend(loc='center right');end(fig,'sampling')
    b=np.load(D/'spatial.npz');t=b['time'];fig,x,y=new(2.68)
    p=x.imshow(b['delta'].T,aspect='auto',origin='lower',extent=[0,120,0,9],cmap='viridis');x.grid(False)
    x.set(xlabel='Time (s)',ylabel='Span (m)');x.set_title('(a)  Face difference (K)',loc='left')
    fig.colorbar(p,ax=x,shrink=.85,pad=.025)
    for key,c,lbl in [('six_1011',A,'Feedback'),('six_1111',B,'With preview'),('offset_1111',C,'+0.01 K bias')]:
        y.plot(t,1.e6*b[key][:,0],color=c,label=lbl,ls='--' if c==C else '-')
    y.set(xlabel='Time (s)',ylabel='Tip error (µm)',xlim=(0,90));y.set_title('(b)  Six temperature pairs',loc='left');y.legend(loc='lower right')
    end(fig,'spatial')
if __name__=='__main__':main()
