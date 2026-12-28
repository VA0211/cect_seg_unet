"""False positives on tumour-free liver slices of each model's own validation fold (dev patients only, no TTA, argmax)."""
import argparse,json,os,sys
import numpy as np,pandas as pd,torch
p=argparse.ArgumentParser(); p.add_argument('--neg_root',required=True,help='folder with neg_images.npy and neg_index.csv'); p.add_argument('--runs_dir',required=True,help='folder with <model>_f<k>/best.pth'); p.add_argument('--out_dir',default='neg_fp'); a_=p.parse_args()
CODE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,CODE); os.makedirs(a_.out_dir,exist_ok=True)
from networks.cv_models import build_model
sp=pd.read_csv(CODE+'/splits/cv5_lockbox.csv').set_index('patient_id')
ix=pd.read_csv(a_.neg_root+'/neg_index.csv'); X=np.load(a_.neg_root+'/neg_images.npy',mmap_mode='r')
assert len(ix)==len(X) and (sp.role[ix.patient_id]=='dev').all() and (sp.fold[ix.patient_id].values==ix.fold.values).all()
assert torch.cuda.device_count()==1
out,summ=[],[]
for m,attn,aspp in [('r50',None,False),('r50_cbam_aspp','cbam',True),('r50_neg',None,False),('r50_cbam_aspp_neg','cbam',True)]:
    for f in range(5):
        d=f'{a_.runs_dir}/{m}_f{f}'; ck=d+'/best.pth'
        net=build_model('unet3plus','resnet50',2,attn,aspp,pretrained=False).cuda()
        net.load_state_dict(torch.load(ck,map_location='cuda')); net.eval()
        r=np.where(ix.fold.values==f)[0]; x=np.array(X[r]); px=[]
        with torch.no_grad():
            for i in range(0,len(x),32):
                b=torch.from_numpy(x[i:i+32].astype(np.float32))[:,None].cuda()
                with torch.autocast('cuda',dtype=torch.float16): o=net(b)
                assert torch.isfinite(o).all()
                px+=(o.float().argmax(1)==1).sum((1,2)).tolist()
        t=ix.iloc[r][['patient_id','phase','z']].copy(); t.insert(0,'fold',f); t.insert(0,'model',m); t['pred_px']=px; out.append(t)
        h=np.array(px)>0; s=dict(model=m,fold=f,n_slices=len(h),n_patients=t.patient_id.nunique(),fp_pct=100*h.mean(),
            median_px_when_fp=float(np.median(np.array(px)[h])) if h.any() else np.nan)
        if m.endswith('_neg'):
            j=json.load(open(d+'/summary.json')); hi=pd.read_csv(d+'/history.csv'); st=j['args'].get('val_stride',1)
            s.update(val_stride=st,fp_pct_at_stride=100*h[::st].mean(),history_best_epoch=hi[hi.epoch==j['best_epoch']].val_neg_fp_pct.iloc[0])
        summ.append(s); print(s,flush=True); del net
a=pd.concat(out); a.to_csv(a_.out_dir+'/neg_slices_per_slice.csv',index=False)
s=pd.DataFrame(summ); s.to_csv(a_.out_dir+'/neg_slices_summary.csv',index=False)
print(s.to_string()); print(s.groupby('model',sort=False).fp_pct.agg(['mean','std','min','max']))
print('rows',len(a),'expected',4*len(ix)); print('DONE')
