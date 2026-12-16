"""Render the measured simulation fields as an English 1080p H.264 film."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np, imageio_ffmpeg as ff,sys
from matplotlib.font_manager import findfont,FontProperties
from functools import lru_cache
d=Path(__file__).resolve().parents[1]/'data'
a=dict(np.load(d/'motion.npz'));b=dict(np.load(d/'spatial.npz'))
t=a['time'];u=b['six_1111'];lqr=b['six_1011'][:,0]*1e6
vib=1e6*u[:,0];xx=np.r_[0,a['x'],9.]
assert len(u)==len(t)==1201 and a['v'].shape[1]+2==len(xx)
def mix(a,b,x):return tuple(np.round((1-x)*np.array(a)+x*np.array(b)).astype(int))
def heat(x):
    f=np.clip((x-225)/42,0.,1.)*2
    return mix((36,93,181),(80,209,202),f) if f<1 else mix((80,209,202),(255,176,76),f-1)
def pzt(x):
    return mix((233,241,247),((255,97,68) if x>0 else (134,102,251)),min(1,abs(x)/3))
@lru_cache(None)
def font(n,k):
    return ImageFont.truetype(findfont(FontProperties(family='DejaVu Sans',weight='bold' if k else 'normal')),n)
ink='#ecf5ff';pale='#adc2d6';cyan='#54dfda';gold='#ffbb6b';line='#26425b'
base=Image.new('RGB',(1920,1080),'#091726')
g=ImageDraw.Draw(base)
def label(x,y,s,n=24,c=ink,k=0,anchor='la'):g.text((x,y),s,font=font(n,k),fill=c,anchor=anchor)
def seg(pts,c,w=2):g.line(pts,fill=c,width=w,joint='curve')
def box(x,y,X,Y,c):g.rectangle((x,y,X,Y),fill=c)
def quad(pts,c,edge=None):g.polygon(pts,fill=c,outline=edge,width=2)
label(68,42,'SPACECRAFT DYNAMICS     /     ECLIPSE EXIT',22,cyan,1)
label(65,88,'Thermal bending and vibration control',50,ink,1)
seg([(65,170),(1855,170)],line)
seg([(1300,207),(1300,645)],line)
label(70,206,'Front-face temperature',24,ink,1)
label(600,206,'Patch voltage',24,ink,1)
for j,f,txt in [(70,lambda k:heat(225+k*42),['225 K','267 K']),(600,lambda k:pzt(6*k-3),['−3 V','+3 V'])]:
    for i in range(270):box(j+i,250,j+i,261,f(i/269))
    label(j,275,txt[0],20,pale);label(j+270,275,txt[1],20,pale,0,'ra')
label(1340,210,'SIX SENSOR PAIRS',21,cyan,1)
for k,n in enumerate(['Mean face difference','Static tip deflection','Tip vibration','Hub torque']):
    label(1340,265+93*k,n,23,pale)
label(70,622,'Static bending × 36    /    Vibration × 4,500    /    Hub attitude held fixed in view',22,pale)
seg([(65,669),(1855,669)],line)
label(70,704,'Tip vibration  (µm)',26,ink,1)
for X,C,T in [(515,gold,'Feedback'),(756,cyan,'Feedback + preview')]:
    seg([(X,720),(X+48,720)],C,5);label(X+60,705,T,22,C)
def point(x,y):return (int(151+8.86*x),int(865-y*.90))
for y in (-120,-60,0,60):
    X,Y=point(0,y);seg([(X,Y),point(120,y)],line if y else '#597087',1 if y else 2)
    label(X-16,Y,str(y),20,pale,0,'rm')
for x in range(0,121,20):
    X,Y=point(x,-120);label(X,Y+15,str(x),20,pale,0,'ma')
label(683,1031,'Time after simulation start (s)',20,pale,0,'ma')
label(1340,708,'120 s RMS',21,pale,1)
label(1340,757,'26.49 µm',33,gold,1);label(1550,768,'Feedback',21,gold)
label(1340,814,'12.14 µm',33,cyan,1);label(1550,825,'With preview',21,cyan)
label(1340,918,'37 elastic modes  /  48 thermal cells',21,pale)
label(1340,958,'Numerical simulation',21,pale)
label(1340,1000,'Caglar Uyulan   •   2026',21,pale)
def frame(i):
    global g
    im=base.copy();g=ImageDraw.Draw(im)
    label(1850,70,f'{t[i]:05.1f} s',46,ink,1,'ra')
    label(1850,130,'Simulation time   /   4× speed',20,pale,0,'ra')
    for k,val in enumerate([f"{b['delta'][i].mean():.2f} K",f"{1000*b['static'][i]:.2f} mm",f"{vib[i]:+.2f} µm",f"{1000*u[i,2]:+.2f} mN m"]):
        label(1340,296+93*k,val,33,ink,1)
    # Oblique parallel projection in the hub frame. X and Y in metres.
    z=36*np.r_[0,a['w'][i],b['static'][i]]+4500*np.r_[0,a['v'][i],u[i,0]]
    def q(x,y,h=0,disp=True):
        return (round(306+95*x+47*y),round(440+12*x-37*y-87*(h+(np.interp(x,xx,z) if disp else 0))))
    def block(x,X,y,Y,h,H,colors):
        for pts,col in [([(x,y,h),(X,y,h),(X,y,H),(x,y,H)],colors[0]), ([(X,y,h),(X,Y,h),(X,Y,H),(X,y,H)],colors[1]), ([(x,y,H),(X,y,H),(X,Y,H),(x,Y,H)],colors[2])]:
            quad([q(*p,False) for p in pts],col,'#243d51')
    block(-1.85,-.22,-.96,.96,-1.08,1.08,['#627993','#345064','#b6c9d8'])
    for j in range(6):
        x=-1.77+j*.25
        block(x,x+.21,-1,-.96,-.86,.84,['#263e54','#536f85','#83a7b8'])
    block(-1.54,-.54,-.62,.61,1.08,1.26,['#cd8540','#99602b','#ffcf83'])
    block(-.25,.12,-.35,.35,-.25,.25,['#94abba','#526c83','#d0dfea'])
    for j in range(48):
        A=j*9/48;B=(j+1)*9/48;col=heat(a['Tf'][i,j])
        quad([q(A,-1.5),q(B,-1.5),q(B,-1.5,-.065),q(A,-1.5,-.065)],'#526886')
        quad([q(A,-1.5),q(B,-1.5),q(B,1.5),q(A,1.5)],col)
        if j%2==0:seg([q(A,-1.5),q(A,1.5)],'#193c57',2)
    for y in np.linspace(-1.5,1.5,9):seg([q(x,y) for x in np.linspace(0,9,49)],'#23435c',2)
    for j,x in enumerate([0.,1.8,4.5]):
        quad([q(x,-.15,.03),q(x+.5,-.15,.03),q(x+.5,.15,.03),q(x,.15,.03)],pzt(u[i,3+j]),ink)
    for j in [0,9,19,28,38,47]:
        X,Y=q((j+.5)*9/48,1.31);g.ellipse((X-5,Y-5,X+5,Y+5),fill=ink,outline='#164266')
    for a0,col in [(lqr,gold),(vib,cyan)]:
        pts=[point(j/10,a0[j]) for j in range(i+1)]
        if i:seg(pts,col,4)
        X,Y=pts[-1];g.ellipse((X-6,Y-6,X+6,Y+6),fill=col)
    X=point(i/10,0)[0];seg([(X,792),(X,976)],pale,1)
    return im
if __name__=='__main__':
    if '--test' in sys.argv:
        for i in [0,238,1200]:frame(i).resize((960,540)).save(str(i)+'.png')
    else:
        out=Path(sys.argv[1]) if len(sys.argv)>1 else d.parent/'Thermal_Control_EN.mp4'
        enc=ff.write_frames(str(out),(1920,1080),fps=25,codec='libx264',quality=8,macro_block_size=1,output_params=['-movflags','+faststart','-threads','3'])
        enc.send(None)
        for i in range(751):enc.send(frame(round(i*1.6)).tobytes())
        enc.close()
