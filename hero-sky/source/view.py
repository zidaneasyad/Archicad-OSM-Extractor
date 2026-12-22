import numpy as np, glob, re, sys
from PIL import Image
def load(pre,n):
    f=sorted(glob.glob(f'{pre}_{n}_*.raw'))[0]; w,h=map(int,re.search(r'_(\d+)x(\d+)\.raw',f).groups()); return np.fromfile(f,np.uint8).reshape(h,w,4).astype(np.float32)/255
def lines(n,h):  # line drawing from geometry: creases, silhouettes
    N=n[...,:3]*2-1; H=(h[...,0]*255*256+h[...,1]*255)/65535*6-2; M=n[...,3]
    e=np.zeros(H.shape,np.float32)
    for ax in (0,1):
        a=np.roll(N,1,ax); b=np.roll(N,-1,ax); e=np.maximum(e,np.clip((1-(a*b).sum(-1)-.10)*2.2,0,1))
        h2=np.abs(np.roll(H,1,ax)+np.roll(H,-1,ax)-2*H); e=np.maximum(e,np.clip((h2-.02)*14,0,1)); e=np.maximum(e,(np.abs(np.roll(M,1,ax)-np.roll(M,-1,ax))>.03)*.8)
    e[:2]=0;e[-2:]=0;e[:,:2]=0;e[:,-2:]=0
    return e
if __name__=='__main__':
    p=sys.argv[1]; n,h,c=load(p,'real0'),load(p,'real1'),load(p,'real2'); cn,ch=load(p,'cut0'),load(p,'cut1')
    L=np.array([-.75,.55,-.35]);L/=np.linalg.norm(L); nd=np.clip(((n[...,:3]*2-1)*L).sum(-1),0,1)
    real=c[...,:3]*(.42+.72*nd[...,None])*(.55+.45*h[...,2:3]); e=lines(cn,ch); g=np.array([.05,.17,.18]); dr=g*(1+.35*(cn[...,1:2]-.5))+ (np.array([1,.945,.84])-g)*np.clip(e*.85+ch[...,3]*.55,0,1)[...,None]
    W=n.shape[1]; out=np.concatenate([real,dr],1); im=Image.fromarray((np.clip(out,0,1)*255).astype(np.uint8)); im.thumbnail((1900,1900),Image.LANCZOS); im.save('view.png')
