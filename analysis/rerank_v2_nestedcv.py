import fist_paths as _fp
"""Correct the PubChem re-ranking tuning leak using 5-fold compound-grouped cross-validation.
Compute top-50 candidate similarity/mass/registration matrices once, then for each held-out fold choose weights on the other folds only.
"""
import gzip, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.model_selection import GroupKFold
B=_fp.REPRO_ROOT + '/bench'; MEM=10.0; P=1.007276466
t0=time.time(); dev='cuda' if torch.cuda.is_available() else 'cpu'; print('dev',dev,f'{time.time()-t0:.0f}s',flush=True)
E_q=np.load(f'{B}/E_q_test.npy'); z=np.load(f'{B}/E_q_meta.npz',allow_pickle=True); truth=z['truth'].astype(str)
E_tr=np.load(f'{B}/train_real_emb.npy'); ik_tr=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str)
E_pred=np.load(f'{B}/scan_pred.npy'); names=np.load(f'{B}/scan_names.npy',allow_pickle=True); ds=np.load(f'{B}/scan_ds.npy',allow_pickle=True)
te=np.where(ds=='nist20_test')[0]; E_pte,nm_te=E_pred[te],names[te]
sys.path.insert(0,_fp.REPRO_ROOT + '/03_Code'); from train_adapter import BottleneckAdapter
ad=BottleneckAdapter(dim=512,bottleneck_dim=64).to(dev); ad.load_state_dict(torch.load(f'{B}/adapter_full_fixed.pt',map_location=dev)); ad.eval()
with torch.no_grad(): E_cal=ad(torch.from_numpy(E_pte).to(dev)).cpu().numpy()
E_cal/= (np.linalg.norm(E_cal,axis=1,keepdims=True)+1e-8)
ik2mass=json.load(open(f'{B}/ik_mass.json'))
def nm_of(prec,a):
 a=str(a)
 if a.startswith('[M+H]'): return prec-P
 if a.startswith('[M-H]'): return prec+P
 if a.startswith('[M+Na]'): return prec-22.989218
 if a.startswith('[M+K]'): return prec-38.963158
 if a.startswith('[M+NH4]'): return prec-18.033823
 if a.startswith('[M-H2O+H]'): return prec-P+18.010565
 if a.startswith('[M+H2O+H]'): return prec-P-18.010565
 return prec-P
q_nm=np.array([nm_of(p,a) for p,a in zip(z['prec'],z['adduct'])],dtype=np.float32)
lib_ik=np.concatenate([ik_tr,nm_te]); lib_mass=np.array([ik2mass.get(str(k),np.nan) for k in lib_ik],dtype=np.float32)
CACHE_PC=f'{B}/pubchem_ik14.json'; pc_set=set(json.load(open(CACHE_PC))); print('pc cache',len(pc_set),flush=True)
pc_flag_lib=np.array([str(k) in pc_set for k in lib_ik]); print('pc lib share',pc_flag_lib.mean(),flush=True)
K=50; E_lib=np.concatenate([E_tr,E_cal],0).astype(np.float32); E_lib/=(np.linalg.norm(E_lib,axis=1,keepdims=True)+1e-8)
Lt=torch.from_numpy(E_lib).to(dev); Qt=torch.from_numpy(E_q).to(dev); Mt=torch.from_numpy(lib_mass).to(dev)
N=len(E_q); D=np.zeros((N,K),np.float32); I=np.zeros((N,K),np.int32)
for s in range(0,N,256):
 e=min(s+256,N); sim=Qt[s:e]@Lt.T; qm=torch.from_numpy(q_nm[s:e]).to(dev); ppm=torch.abs(Mt[None,:]-qm[:,None])/qm[:,None]*1e6
 sim=sim.masked_fill(torch.nan_to_num(ppm,nan=1e9)>MEM,-1e4); d,i=torch.topk(sim,K,dim=1); D[s:e]=d.cpu().numpy(); I[s:e]=i.cpu().numpy()
print('retrieval done',f'{time.time()-t0:.0f}s',flush=True)
cand=lib_ik[I]; cand_mass=lib_mass[I]; cand_pc=pc_flag_lib[I]; ppm=np.abs(cand_mass-q_nm[:,None])/q_nm[:,None]*1e6; mass_ok=(ppm<=5).astype(np.float32)
# save score inputs for reproducibility (small: 27003*50)
np.savez_compressed(f'{B}/rerank_v2_top50.npz',D=D,I=I,mass_ok=mass_ok,cand_pc=cand_pc.astype(bool),truth=truth,q_nm=q_nm)
def metrics_hit(hit,Ks=(1,5,10,20)):
 out={}; 
 for k in Ks: out[f'R@{k}']=float(hit[:,:k].any(1).mean())
 rr=np.where(hit.any(1),1.0/(np.argmax(hit,1)+1),0.0); out['MRR']=float(rr.mean()); return out
hit=(cand==truth[:,None]); before=metrics_hit(hit); print('before',before,flush=True)
# 5-fold grouped by target compound (truth IK14)
groups=truth; n_groups=len(np.unique(groups)); print('groups',n_groups,flush=True)
gkf=GroupKFold(n_splits=5,shuffle=True,random_state=42)
grid=[(w1,w2) for w1 in (0.0,0.05,0.1,0.2,0.3) for w2 in (0.0,0.02,0.05,0.1,0.2)]
folds=[]; oof_hit=np.zeros_like(hit); all_order=None
for fi,(tr,va) in enumerate(gkf.split(E_q,groups=groups)):
    best=None; bestm=None
    for w1,w2 in grid:
        sc=D[tr]+w1*mass_ok[tr]+w2*cand_pc[tr]; order=np.argsort(-sc,axis=1)[:,:50]; cm=np.take_along_axis(cand[tr],order,1); hitv=(cm==truth[tr,None]);
        # fast R@1 only; tie break on R@5 then MRR
        r1=float(hitv[:,0].mean()); r5=float(hitv[:,:5].any(1).mean()); mm=float(np.where(hitv.any(1),1/(np.argmax(hitv,1)+1),0).mean())
        key=(r1,r5,mm)
        if best is None or key>best: best=key; bestm=(w1,w2)
    w1,w2=bestm; sc=D[va]+w1*mass_ok[va]+w2*cand_pc[va]; order=np.argsort(-sc,axis=1)[:,:50]; cm=np.take_along_axis(cand[va],order,1); hitva=cm==truth[va,None]; oof_hit[va]=hitva
    met=metrics_hit(hitva); folds.append({'fold':fi,'n_test':len(va),'w1':w1,'w2':w2,'train_R1':best[0],'test':met}); print('fold',fi,'w',w1,w2,'test R1',met['R@1'],'n',len(va),f'{time.time()-t0:.0f}s',flush=True)
after=metrics_hit(oof_hit); print('OOF after',after,flush=True)
print('weights selected',[(f['w1'],f['w2']) for f in folds])
res={'design':'5-fold GroupKFold by 14-char InChIKey (target compound); weights chosen on 4 training folds; evaluated only on held-out fold; out-of-fold predictions pooled. grid w1 ∈{0,.05,.1,.2,.3}, w2∈{0,.02,.05,.1,.2}; ties break by R@5 then MRR.','before':before,'after_oof':after,'folds':folds}
json.dump(res,open(f'{B}/rerank_v2_nestedcv.json','w'),indent=2)
print('DONE',f'{time.time()-t0:.0f}s')