import numpy as np, glob, re, sys, os, json
from PIL import Image
from view import load
Image.MAX_IMAGE_PIXELS=None
SP,CP=.766,.6428
def ink(A,L,v0=0.):
    W,V=L['W'],L['V']
    H=(A['real1'][...,0]*65280+A['real1'][...,1]*255)/65535*6-2; Hc=(A['cut1'][...,0]*65280+A['cut1'][...,1]*255)/65535*6-2
    Nc=A['cut0'][...,:3]*2-1; M=np.round(A['cut0'][...,3]*16); Mr=np.round(A['real0'][...,3]*16); h,w=H.shape; px=w/W
    def lap(X,ax): return np.roll(X,1,ax)+np.roll(X,-1,ax)-2*X
    e=np.zeros((h,w),np.float32); veg=(M==9); gnd=(M==6)
    for ax in (0,1):
        a=np.roll(Nc,1,ax); b=np.roll(Nc,-1,ax); cr=np.clip((1-(a*b).sum(-1)-.12)*2.0,0,1); cr[gnd]*=.55; cr[veg]*=.25; e=np.maximum(e,cr)
        e=np.maximum(e,np.clip((np.abs(lap(Hc,ax))-.018*120/px)*16,0,1)*np.where(veg,.6,1)); e=np.maximum(e,(np.abs(np.roll(M,1,ax)-np.roll(M,-1,ax))>.5)*.75)
    e=np.maximum(e,(A['cut1'][...,3]>.5)*.42)                       # cut walls are filled
    # what a drawing knows and a building doesn't: contours, furrows, axes, setting-out circles
    v=(np.arange(h)[:,None]+.5)/px+v0; u=(np.arange(w)[None,:]+.5)/px; Z=(v+Hc*CP)/SP; X=np.broadcast_to(u,Z.shape)
    g=gnd; f=Hc/.075; d=np.abs(f-np.round(f)); gr=np.maximum(np.abs(np.gradient(f,axis=0)),np.abs(np.gradient(f,axis=1)))+1e-4; c=np.clip(1.1-d/gr,0,1)*(gr<.5); e=np.maximum(e,c*.24*g)
    def rx(z): return W*.5+W*.30*np.sin(z*.105+.6)+W*.10*np.sin(z*.23+2.)
    sl=(rx(Z+.1)-rx(Z))/.1; rd=np.abs(X-rx(Z))/np.sqrt(1+sl*sl); lw=1.0/px
    e=np.maximum(e,np.clip(1.4-np.abs(rd-.25)/lw,0,1)*.5*g); e=np.maximum(e,np.clip(1.2-rd/lw,0,1)*.45*g*((Z*2.2)%1<.55))
    flat=(g|(M==3))
    for i,(bx,bv,yaw,sc) in enumerate(L['B']):
        zz=bv/SP; dx,dz=X-bx,Z-zz; c_,s_=np.cos(yaw),np.sin(yaw); a=c_*dx-s_*dz; b=s_*dx+c_*dz; R=np.hypot(dx,dz)
        R0=[2.2,4.0,5.0,3.0,3.4,3.1,1.3,1.4,1.7,1.6,1.7][i]*sc; far=R0+(3.4 if i<6 else .9); fade=np.clip((far-R)/1.1,0,1)*.62
        dash=lambda t:((t*1.6)%1<.62)|(np.abs((t*1.6)%1-.81)<.05)
        e=np.maximum(e,np.clip(1.2-np.abs(b)/lw,0,1)*dash(a)*fade*flat); e=np.maximum(e,np.clip(1.2-np.abs(a)/lw,0,1)*dash(b)*fade*flat)
        if i in (3,4,7,9) or i==0:
            for k in ((1.0,1.24,1.62) if i<6 else (1.05,1.3)): e=np.maximum(e,np.clip(1.2-np.abs(R-R0*k)/lw,0,1)*.42*flat*(1 if k<1.1 else ((np.arctan2(dz,dx)*9)%1<.6)))
        elif i<6:
            for k in (-1,1):
                hw=[0,1.35,1.9,0,0,1.15][i]*sc*1.0; e=np.maximum(e,np.clip(1.2-np.abs(b-k*hw*1.18)/lw,0,1)*.38*fade/.62*flat)
    e=np.clip(e,0,1); e[:2]=0
    return e,H,Hc,Mr
def pack(name,pre,n,dest):
    L=json.load(open('layout.json'))[name]; W,V=L['W'],L['V']; os.makedirs(dest,exist_ok=True)
    P={k:[load(f'out/{pre}{i}',k) for i in range(n)] for k in ('real0','real1','real2','cut0','cut1')}; hs=P['real0'][0].shape[0]
    A={k:np.concatenate(v,0) for k,v in P.items()}; del P
    e,H,Hc,Mr=ink(A,L)
    ao=A['real1'][...,2:3]; col=np.clip(A['real2'][...,:3]*(.50+.50*ao),0,1)
    n0=A['real0'][...,:3]; geo=np.stack([n0[...,0],n0[...,2],(H+2)/6],-1)
    # calm the ground normals so the file stays small
    q=geo.copy(); q[...,:2]=np.where((Mr==6)[...,None],np.round(geo[...,:2]*32)/32,np.round(geo[...,:2]*64)/64)
    tot=0; im=lambda a:Image.fromarray((np.clip(a,0,1)*255+.5).astype(np.uint8))
    for i in range(n):
        sl_=slice(i*hs,(i+1)*hs)
        im(col[sl_]).save(f'{dest}/c{i}.webp',quality=80,method=5); im(q[sl_]).save(f'{dest}/g{i}.webp',lossless=True,quality=60,method=4); im(e[sl_]).convert('RGB').save(f'{dest}/i{i}.webp',quality=72,method=5)
        s=[os.path.getsize(f'{dest}/{k}{i}.webp')//1024 for k in 'cgi']; tot+=sum(s); print(i,s)
    T=np.concatenate([load(f'out/{pre}{i}','top0') for i in range(n)],0); im(T[...,:3]).save(f'{dest}/top.webp',lossless=True,method=5); print('top',T.shape,os.path.getsize(f'{dest}/top.webp')//1024,'total KB',tot)
if __name__=='__main__': pack(*sys.argv[1:3],int(sys.argv[3]),sys.argv[4])
