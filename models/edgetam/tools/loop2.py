"""loop.py with memories laid out exactly (no padding) and a choice of how many pictures before are remembered (NPREV) and pointers (NPTR)."""
import numpy as np, cv2
from loop import prep, pick, PICK
from parts import tables
TOK=512
cos, sin, CK10, SK10 = tables()
CK16, SK16 = CK10[256:512], SK10[256:512]

def keytables(slots, ptrs):
    ck = np.ones((slots*TOK+ptrs*4,256),np.float32); sk=np.zeros_like(ck)
    for g in range(slots):
        ck[g*TOK+256:(g+1)*TOK]=CK16; sk[g*TOK+256:(g+1)*TOK]=SK16
    return ck, sk

def run(P, frames, user, temporal, NPREV=6, NPTR=16, MAXC=4, log=print, stride=1):
    n=len(frames); out={}; feats={}
    def F(t):
        if t not in feats:
            feats[t]=P['enc'](prep(frames[t]))
            if len(feats)>3:
                for k in sorted(feats,key=lambda k:abs(k-t))[3:]: feats.pop(k)
        return feats[t]
    def user_step(t):
        hr0,hr1,feat,pos=F(t)
        u=cv2.resize(user[t].astype(np.float32),(1024,1024),interpolation=cv2.INTER_LINEAR); u=(u>0.5).astype(np.float32)[None,None]
        _,iou,_,ptr3=P['dec'](feat,hr0,hr1,u,np.ones(1,np.float32)); ptr=ptr3[int(np.argmax(iou[0]))][None]
        low=cv2.resize(u[0,0]*20-10,(256,256),interpolation=cv2.INTER_AREA)[None,None].astype(np.float32)
        m,mp=P['mem'](feat,np.zeros((1,1,256,256),np.float32),u,np.ones(1,np.float32))
        out[t]=dict(low=low,mem=m[0],mpos=mp[0],ptr=ptr[0],cond=True)
    def track(t,d):
        hr0,hr1,feat,pos=F(t)
        conds=sorted([k for k,v in out.items() if v['cond']],key=lambda k:abs(k-t))[:MAXC]
        mems=[];mps=[]
        for k in conds: mems.append(out[k]['mem']); mps.append(out[k]['mpos']+temporal[-1])
        for off in range(NPREV,0,-1):
            o=out.get(t-off*d)
            if o is None or o['cond']: continue
            mems.append(o['mem']); mps.append(o['mpos']+temporal[off-1])
        ptrs=[out[k]['ptr'] for k in conds if (k-t)*d<=0]
        for off in range(1,min(n,NPTR)):
            k=t-off*d
            if k<0 or k>=n: break
            o=out.get(k)
            if o is not None and not o['cond']: ptrs.append(o['ptr'])
        mem=np.concatenate(mems); mpos=np.concatenate(mps); ptr=np.concatenate([p.reshape(4,64) for p in ptrs])
        ck,sk=keytables(len(mems),len(ptrs)); km=np.zeros(len(ck),np.float32)
        cond=P['attn'](feat,pos,mem,mpos,ptr,km,cos,sin,ck,sk)
        z=np.zeros((1,1,1024,1024),np.float32)
        low3,iou,score,ptr3=P['dec'](cond,hr0,hr1,z,np.zeros(1,np.float32))
        b=pick(low3[0],iou[0],out.get(t-d)); low=low3[0,b][None,None]; pt=ptr3[b][None]
        m,mp=P['mem'](feat,low,z,np.zeros(1,np.float32))
        out[t]=dict(low=low,mem=m[0],mpos=mp[0],ptr=pt[0],cond=False)
    for k in sorted(user): user_step(k)
    first=min(user)
    for t in range(first+1,n):
        if t not in user: track(t,1)
    for t in range(first-1,-1,-1): track(t,-1)
    return np.stack([1/(1+np.exp(-out[t]['low'][0,0])) for t in range(n)])
