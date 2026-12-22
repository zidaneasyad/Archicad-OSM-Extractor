import numpy as np, json, glob, re, sys
from PIL import Image
from pack import ink; from view import load
SP,CP=.766,.6428; L=json.load(open('layout.json'))['desktop']; D='/home/user/Archicad-OSM-Extractor/hero-sky/img/'; ids=['ridge-refuge','slope-house','arcade-library','ring-baths','light-archive']
SUN=[(22,30),(30,29),(58,29),(100,29),(128,29)]
def go(pre,v0,box,out,i,mw):
    A={k:load('hi/'+pre,k) for k in ('real0','real1','real2','cut0','cut1')}; px=A['real0'].shape[1]/16
    e,H,Hc,Mr=ink(A,L,v0); T=load('hi/'+pre,'top0')[...,:2]*4.4-.6; tp=T.shape[1]/16
    y0,y1=int((box[1]-v0)*px),int((box[3]-v0)*px); x0,x1=int(box[0]*px),int(box[2]*px); y0=max(0,y0); y1=min(H.shape[0],y1); sl=(slice(y0,y1),slice(max(0,x0),x1))
    h=H[sl]; n=A['real0'][sl][...,:3]*2-1; yy,xx=np.mgrid[sl[0],sl[1]].astype(np.float32); X=xx/px; Z=(yy/px+v0+h*CP)/SP; z0=v0/SP
    a,el=[np.radians(t) for t in SUN[i]]; S=np.array([-np.cos(a)*np.cos(el),np.sin(el),-np.sin(a)*np.cos(el)]); cl=np.tan(el); hit=np.zeros(h.shape,np.float32); rng=np.random.default_rng(1); j=rng.random(h.shape).astype(np.float32); t=.04+.03*j
    P=h+n[...,1]*.05
    for k in range(70):
        qx=np.clip(((X-(-1)*0-np.cos(a)*t)*tp).astype(int),0,T.shape[1]-1); qz=np.clip(((Z-np.sin(a)*t-z0)*tp).astype(int),0,T.shape[0]-1); y=P+cl*t; m=T[qz,qx]; hit=np.maximum(hit,np.clip((np.minimum(m[...,0]-y,y-m[...,1])+.03)/.07,0,1)); t+=.04+t*.02
    nd=np.clip((n*S).sum(-1),0,1); s=np.maximum(hit,1-np.clip((nd-.02)/.14,0,1))[...,None]; ao=A['real1'][sl][...,2:3]; c=np.clip(A['real2'][sl][...,:3]*(.5+.5*ao),0,1)**.8
    lit=c*(np.array([.68,.655,.63])+np.array([.60,.545,.42])*np.clip(nd*1.3,0,1)[...,None]); dark=c*np.array([.30,.40,.42])+np.array([.01,.035,.04]); real=lit*(1-s)+dark*s
    g=np.array([.047,.172,.183]); en=e[sl][...,None]; dr=g+(np.array([1,.945,.84])-g)*np.clip(en*.95,0,1)
    for im,name,q in ((real,out,80),(dr,out+('-drawn' if 'tries' in out else ''),78)):
        nm=name if im is real else (name if 'tries' in out else ids[i]+'-plan'); I=Image.fromarray((np.clip(im,0,1)*255).astype(np.uint8)); I=I.resize((mw,round(I.height*mw/I.width)),Image.LANCZOS); I.save(D+nm+'.webp',quality=q,method=5); print(nm,I.size)
if __name__=='__main__':
    w=[(1.2,9.8,8.4,16.2),(1.0,21.2,10.0,28.0),(2.1,32.8,13.9,40.0),(6.2,45.7,15.6,53.2),(6.6,58.9,15.4,65.8)]; v=[9.4,20.8,32.4,45.4,58.6]; tv=[16.9,18.5,29.5,54.1,66.5]; tb=[(1.2,16.95,9.0,18.65),(8.6,18.55,16,20.25),(1.0,29.55,14.6,31.25),(.4,54.15,8.6,55.85),(7.4,66.55,15.6,68.25)]
    for i in map(int,sys.argv[1].split(',')): go(f'b{i}',v[i],w[i],ids[i]+'-model',i,1500); go(f't{i}',tv[i],tb[i],ids[i]+'-tries',i,1700)
