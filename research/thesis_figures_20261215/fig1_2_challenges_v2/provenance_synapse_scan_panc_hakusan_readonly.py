
import numpy as np, glob, sys, os
cases=sys.argv[1].split(",")
D="/home/s2530007/BiUMamba/datasets/Synapse/train_npz/"
def dil(m,n):
    for _ in range(n):
        p=np.pad(m,1); m=(p[:-2,:-2]|p[:-2,1:-1]|p[:-2,2:]|p[1:-1,:-2]|p[1:-1,1:-1]|p[1:-1,2:]|p[2:,:-2]|p[2:,1:-1]|p[2:,2:])
    return m
out=[]
for c in cases:
    for f in sorted(glob.glob(D+c+"_slice*.npz")):
        z=np.load(f); lab=z["label"]; P=(lab==6)
        a=int(P.sum())
        if a<500: continue
        I=z["image"]; HU=-125+400*I
        ring=dil(P,8)&~dil(P,1)
        soft=ring&(I>0.15)&(I<0.8)
        if soft.sum()<50: continue
        allr=ring&(I>0.02)
        dh_soft=HU[P].mean()-HU[soft].mean(); dh_all=HU[P].mean()-HU[allr].mean()
        out.append((os.path.basename(f)[:-4],a,round(float(HU[P].mean()),1),round(float(HU[soft].mean()),1),round(float(dh_soft),1),round(float(dh_all),1),round(float(HU[P].std()),1),round(float(HU[soft].std()),1),round(float(soft.sum()/ring.sum()),2)))
print("n_slices",len(out))
out.sort(key=lambda t:abs(t[4]))
for o in out[:12]: print(o)
import json; print("JSON",json.dumps(out))

