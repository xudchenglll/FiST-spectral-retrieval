import fist_paths as _fp
"""Controlled crowding over ALL covered queries: hold correct entries fixed, retain a random fraction f of wrong in-window candidates.
Exact expected top-1 over random subsets: C(k_below,D)/C(nwrong,D); D=round(f*nwrong)."""
import numpy as np, pandas as pd, pickle, json, time
from math import lgamma, exp
B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; GL=_fp.ZXF_ROOT + '/realms_test/gnps_lib'; G=_fp.ZXF_ROOT + '/realms_test/gastric'
PPM=10.0; t0=time.time(); rng=np.random.default_rng(20261224)
meta_a=pd.read_parquet(f'{B}/meta_a.parquet')
E1=np.load(f'{B}/train_real_emb.npy').astype(np.float32); ik1=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); p1=meta_a.precursor_mz.values.astype(np.float64)
zg=np.load(f'{GL}/gnps_emb.npz',allow_pickle=True); E2,ik2,p2=zg['E'].astype(np.float32),zg['keys'].astype(str),zg['prec'].astype(np.float64)
zm=np.load(f'{MB}/massbank_emb3.npz',allow_pickle=True); E3,ik3,p3=zm['E'].astype(np.float32),zm['keys'].astype(str),zm['prec'].astype(np.float64)
SRC=[]
for E,ik,pr in ((E1,ik1,p1),(E2,ik2,p2),(E3,ik3,p3)):
    o=np.argsort(pr,kind='stable'); SRC.append((E[o],ik[o],pr[o]))
print('sources',sum(len(s[1]) for s in SRC),f'{time.time()-t0:.0f}s',flush=True)
pre=np.load(f'{G}/migration_perquery.npz'); d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); cache=json.load(open(f'{G}/panel_structure_cache.json'))
fractions=np.array([0.10,0.25,0.50,0.75,1.00]); res={'method':'All covered queries; correct entries held fixed; random fraction f of wrong in-window candidates retained. Expected top1=C(k_below,D)/C(nwrong,D), D=round(f*nwrong). Strict-win expectation (ties not counted as wins). Official argmax top1 at f=1 may be slightly higher.','fractions':fractions.tolist(),'polarities':{}}
for pol,mzs,names in (('POS',np.array(d['mz_pos']),d['n_pos']),('NEG',np.array(d['mz_neg']),d['n_neg'])):
    tp=np.array([(cache.get(n,{}).get('ik') or '')[:14] or None for n in names],dtype=object)
    oldt=pre[f'NIST20+GNPS+MB|{pol}__top1'].astype(bool); oldnc=pre[f'NIST20+GNPS+MB|{pol}__nc']; oldncor=pre[f'NIST20+GNPS+MB|{pol}__ncor']
    ps=[]; tk=[]; nwlist=[]; nclist=[]; start=0
    for cell in ('GSE','AGS','HGC'):
        dcell=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True); E=dcell['E']; tgt=dcell['tgt']; qmz=mzs[tgt]; truth=tp[tgt]; n=len(E)
        nc=oldnc[start:start+n]; ncor=oldncor[start:start+n]
        idx=np.where(ncor>0)[0]
        for i in idx:
            q=float(qmz[i]); w=q*PPM*1e-6; parts=[]; ks=[]
            for Es,iks,psrc in SRC:
                lo,hi=np.searchsorted(psrc,q-w),np.searchsorted(psrc,q+w)
                if hi>lo: parts.append(Es[lo:hi]@E[i]); ks.append(iks[lo:hi])
            s=np.concatenate(parts); k=np.concatenate(ks); m=(k==truth[i]); nw=int((~m).sum()); nco=int(m.sum()); c=float(s[m].max()); wsc=s[~m]
            kb=int(np.count_nonzero(wsc<c)); pp=[]
            for f in fractions:
                D=int(round(float(f)*nw))
                if D==0: pp.append(1.0)
                elif kb>=D: pp.append(exp((lgamma(kb+1)-lgamma(kb-D+1))-(lgamma(nw+1)-lgamma(nw-D+1))))
                else: pp.append(0.0)
            ps.append(pp); nwlist.append(nw); nclist.append(nco); tk.append(truth[i])
        start+=n; print(pol,cell,'done',len(tk),f'{time.time()-t0:.0f}s',flush=True)
    P=np.array(ps); nw=np.array(nwlist); nc_=np.array(nclist); tk=np.array(tk)
    uniq,ci=np.unique(tk.astype(str),return_inverse=True); K=len(uniq); n=len(tk); ncl=np.bincount(ci,minlength=K).astype(float); Bt=5000; W=rng.multinomial(K,np.ones(K)/K,size=Bt).astype(float)
    print('\n===',pol,'ncovered',n,'compounds',K,'mean nwrong',nw.mean(),'median',np.median(nw),'mean ncorrect',nc_.mean())
    out={}
    for j,f in enumerate(fractions):
        pj=P[:,j]; sums=np.bincount(ci,weights=pj,minlength=K); bt=(W@sums)/(W@ncl)
        out[str(f)]={'conditional_R1':float(pj.mean()),'lo':float(np.percentile(bt,2.5)),'hi':float(np.percentile(bt,97.5))}
        print('f %.2f Dmean %.1f top1_strict %.2f%% CI [%.2f,%.2f]'%(f,float(np.mean(nw*f)),100*pj.mean(),100*np.percentile(bt,2.5),100*np.percentile(bt,97.5)))
    # contrast f=0.10 vs f=1.00
    diff=P[:,0]-P[:,-1]; sd=np.bincount(ci,weights=diff,minlength=K); bt=(W@sd)/(W@ncl); pval=2*min((1+np.sum(bt<=0))/(Bt+1),(1+np.sum(bt>=0))/(Bt+1))
    out['drop_f10_to_f100_pp']=float(100*diff.mean()); out['drop_lo_pp']=float(100*np.percentile(bt,2.5)); out['drop_hi_pp']=float(100*np.percentile(bt,97.5)); out['p_drop']=float(min(pval,1.0))
    out['official_top1']=float(oldt[(oldncor>0)].mean())
    res['polarities'][pol]={'n_queries':int(n),'n_compounds':int(K),'mean_nwrong':float(nw.mean()),'median_nwrong':float(np.median(nw)),'mean_ncorrect':float(nc_.mean()),'by_f':out}
    print('drop f10→f100',out['drop_f10_to_f100_pp'],out['drop_lo_pp'],out['drop_hi_pp'],'p',out['p_drop'],'official top1',out['official_top1']*100)
    np.savez_compressed(f'{G}/crowding_relative_{pol}.npz',pD=P,nwrong=nw,ncorrect=nc_,truth=tk.astype(str))
json.dump(res,open(f'{G}/crowding_relative.json','w'),indent=2,ensure_ascii=False)
print('\nDONE',f'{time.time()-t0:.0f}s')