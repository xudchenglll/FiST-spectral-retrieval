import fist_paths as _fp
"""Recompute post-MoNA top-1 using exactly the same argsort rule as eval_with_mona.py, for mechanism totals."""
import numpy as np, pandas as pd, pickle, json, time
B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; GL=_fp.ZXF_ROOT + '/realms_test/gnps_lib'; G=_fp.ZXF_ROOT + '/realms_test/gastric'
PPM=10.0; t0=time.time()
meta_a=pd.read_parquet(f'{B}/meta_a.parquet')
E1=np.load(f'{B}/train_real_emb.npy').astype(np.float32); ik1=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); p1=meta_a.precursor_mz.values.astype(np.float64)
zg=np.load(f'{GL}/gnps_emb.npz',allow_pickle=True); E2,ik2,p2=zg['E'].astype(np.float32),zg['keys'].astype(str),zg['prec'].astype(np.float64)
zm=np.load(f'{MB}/massbank_emb3.npz',allow_pickle=True); E3,ik3,p3=zm['E'].astype(np.float32),zm['keys'].astype(str),zm['prec'].astype(np.float64)
zmo=np.load(_fp.ZXF_ROOT + '/realms_test/mona/mona_emb.npz',allow_pickle=True); E4,ik4,p4=zmo['E'].astype(np.float32),zmo['keys'].astype(str),zmo['prec'].astype(np.float64)
SOURCES=[]
for E,ik,pr in ((E1,ik1,p1),(E2,ik2,p2),(E3,ik3,p3),(E4,ik4,p4)):
    o=np.argsort(pr); SOURCES.append((E[o],ik[o],pr[o]))
pre=np.load(f'{G}/migration_perquery.npz'); d0=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); cache=json.load(open(f'{G}/panel_structure_cache.json'))
out={}
for pol,mzs,names in (('POS',np.array(d0['mz_pos']),d0['n_pos']),('NEG',np.array(d0['mz_neg']),d0['n_neg'])):
    tp=np.array([(cache.get(n,{}).get('ik') or '')[:14] or None for n in names],dtype=object)
    t1s=[]; ncs=[]; ncors=[]
    for cell in ('GSE','AGS','HGC'):
        d=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True); E=d['E']; tgt=d['tgt']; pref=mzs[tgt]; truth=tp[tgt]
        n=len(E); t1=np.zeros(n,bool); nc=np.zeros(n,np.int32); ncor=np.zeros(n,np.int32)
        for i in range(n):
            q=float(pref[i]); w=q*PPM*1e-6; parts=[]; ks=[]
            for Es,iks,ps in SOURCES:
                lo,hi=np.searchsorted(ps,q-w),np.searchsorted(ps,q+w)
                if hi>lo: parts.append(Es[lo:hi]@E[i]); ks.append(iks[lo:hi])
            if not parts: continue
            s=np.concatenate(parts); k=np.concatenate(ks); nc[i]=len(s); ncor[i]=int((k==truth[i]).sum())
            order=np.argsort(-s)[:20]; hits=np.where(k[order]==truth[i])[0]
            if len(hits): t1[i]=hits[0]==0
        t1s.append(t1); ncs.append(nc); ncors.append(ncor); print(pol,cell,f'{time.time()-t0:.0f}s',flush=True)
    out[pol+'__top1']=np.concatenate(t1s); out[pol+'__nc']=np.concatenate(ncs); out[pol+'__ncor']=np.concatenate(ncors)
np.savez_compressed(f'{G}/mona_mechanism_official_top1.npz',**out)
for pol in ('POS','NEG'):
    t=out[pol+'__top1']; old=pre[f'NIST20+GNPS+MB|{pol}__top1']; n=len(t)
    print(pol,'after R1',round(t.mean()*100,4),'before',round(old.mean()*100,4))
    oldcor=pre[f'NIST20+GNPS+MB|{pol}__ncor']; newcor=out[pol+'__ncor']; oldcov=oldcor>0; newcov=newcor>0
    print(' cov',round(oldcov.mean()*100,3),round(newcov.mean()*100,3),'cond',round(old[oldcov].mean()*100,3),round(t[newcov].mean()*100,3))
    print(' oldcov top1 before/after',int((oldcov&old).sum()),int((oldcov&t).sum()),'gain',int((oldcov&~old&t).sum()),'loss',int((oldcov&old&~t).sum()),'newlycovered top1',int((~oldcov&newcov&t).sum()),'newlycovered',int((~oldcov&newcov).sum()))