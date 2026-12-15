import csv, json, hashlib, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
ROOT="/Users/xuwen/Downloads/umamba_project/mamba-baseline/VM-UNet/datasets/Dataset_BUSI_with_GT/"
rows=[r for r in csv.DictReader(open("busi_manifest_trainval.csv")) if r['split'] in ('train','validation') and r['class_name']!='normal' and r['mask_count']=='1']
out=[]; bad=0
def lcv(g, k=7):
    m=ndi.uniform_filter(g,k); m2=ndi.uniform_filter(g*g,k); sd=np.sqrt(np.maximum(m2-m*m,0)); return sd, m
for r in rows:
    fi=ROOT+r['image_relpath']; fm=ROOT+r['mask_relpaths']
    if hashlib.sha256(open(fi,'rb').read()).hexdigest()!=r['image_sha256'] or hashlib.sha256(open(fm,'rb').read()).hexdigest()!=r['mask_sha256']:
        bad+=1; continue
    I=np.asarray(Image.open(fi).convert("L")).astype(np.float64); M=np.asarray(Image.open(fm).convert("L"))>127
    if M.sum()<20: continue
    h,w=I.shape; area=M.mean()
    G=ndi.gaussian_gradient_magnitude(I,2.0)
    edge=M&~ndi.binary_erosion(M,iterations=1)
    inner=ndi.binary_erosion(M,iterations=4); outer=ndi.binary_dilation(M,iterations=12)&~ndi.binary_dilation(M,iterations=4)
    if inner.sum()<10 or outer.sum()<10: continue
    d=abs(I[inner].mean()-I[outer].mean())
    sharp=float(G[edge].mean()/max(d,1e-6))
    bg=~ndi.binary_dilation(M,iterations=10)
    sd,mn=lcv(I); ok=bg&(mn>25); ok=ndi.binary_erosion(ok,iterations=4)
    spk=float(np.median(sd[ok]/mn[ok])) if ok.sum()>500 else float('nan')
    ys,xs=np.nonzero(M)
    out.append(dict(group_id=r['group_id'],sample_id=r['sample_id'],cls=r['class_name'],split=r['split'],annotation=r['annotation'],w=w,h=h,area_pct=float(area*100),bbox_wh=[int(xs.max()-xs.min()+1),int(ys.max()-ys.min()+1)],contrast=float(d),grad_edge=float(G[edge].mean()),sharp=sharp,speckle_cv=spk))
json.dump(out,open("busi_metrics.json","w")); print(len(rows),len(out),"hash mismatches",bad)
