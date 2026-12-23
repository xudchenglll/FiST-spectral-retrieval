import fist_paths as _fp
"""Controlled candidate-crowding by subsampling distractors at fixed queries and fixed correct entries.
For every covered query with >=200 wrong candidates in the pre-MoNA full library, hold all correct entries fixed.
For D random distractor draws without replacement, P(top1 correct)=C(k_below,D)/C(nwrong,D).
Report expected conditional R@1 as a function of D, plus compound-cluster bootstrap CIs.
"""
import numpy as np, pandas as pd, pickle, json, time
from math import lgamma, exp
B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; GL=_fp.ZXF_ROOT + '/realms_test/gnps_lib'; G=_fp.ZXF_ROOT + '/realms_test/gastric'
PPM=10.0; t0=time.time(); rng=np.random.default_rng(20261223)
meta_a=pd.read_parquet(f'{B}/meta_a.parquet')
E1=np.load(f'{B}/train_real_emb.npy').astype(np.float32); ik1=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); p1=meta_a.precursor_mz.values.astype(np.float64)
zg=np.load(f'{GL}/gnps_emb.npz',allow_pickle=True); E2,ik2,p2=zg['E'].astype(np.float32),zg['keys'].astype(str),zg['prec'].astype(np.float64)
zm=np.load(f'{MB}/massbank_emb3.npz',allow_pickle=True); E3,ik3,p3=zm['E'].astype(np.float32),zm['keys'].astype(str),zm['prec'].astype(np.float64)
SRC=[]
for E,ik,pr in ((E1,ik1,p1),(E2,ik2,p2),(E3,ik3,p3)):
    o=np.argsort(pr,kind="stable"); SRC.append((E[o],ik[o],pr[o]))
print('sources pre-MoNA',sum(len(s[1]) for s in SRC),f'{time.time()-t0:.0f}s',flush=True)
pre=np.load(f'{G}/migration_perquery.npz')
d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); cache=json.load(open(f'{G}/panel_structure_cache.json'))
Dvals=np.array([10,25,50,100,150,200])
res={'method':'For covered queries with >=200 wrong candidates in pre-MoNA full library; correct entries held fixed; D distractors sampled without replacement from the in-window wrong candidates. Expected R@1 over random subsets computed exactly as C(k_below,D)/C(nwrong,D).','D':Dvals.tolist(),'polarities':{}}
for pol,mzs,names in (('POS',np.array(d['mz_pos']),d['n_pos']),('NEG',np.array(d['mz_neg']),d['n_neg'])):
    tp=np.array([(cache.get(n,{}).get('ik') or '')[:14] or None for n in names],dtype=object)
    oldt=pre[f'NIST20+GNPS+MB|{pol}__top1'].astype(bool); oldnc=pre[f'NIST20+GNPS+MB|{pol}__nc'].astype(np.int32); oldncor=pre[f'NIST20+GNPS+MB|{pol}__ncor'].astype(np.int32)
    ps=[]; fullcalc=[]; nwrong=[]; ncorrect=[]; tk=[]; tgt_all=[]; errcount=0
    start=0
    for cell in ('GSE','AGS','HGC'):
        dcell=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True); E=dcell['E']; tgt=dcell['tgt']; qmz=mzs[tgt]; truth=tp[tgt]; n=len(E)
        nc=oldnc[start:start+n]; ncor=oldncor[start:start+n]
        eligible=np.where((ncor>0)&((nc-ncor)>=Dvals.max()))[0]
        for i in eligible:
            q=float(qmz[i]); w=q*PPM*1e-6; parts=[]; ks=[]
            for Es,iks,psrc in SRC:
                lo,hi=np.searchsorted(psrc,q-w),np.searchsorted(psrc,q+w)
                if hi>lo:
                    parts.append(Es[lo:hi]@E[i]); ks.append(iks[lo:hi])
            if not parts: continue
            s=np.concatenate(parts); k=np.concatenate(ks); m=(k==truth[i]); nw=int((~m).sum()); nco=int(m.sum())
            if nw<Dvals.max(): continue
            c=float(s[m].max()); wsc=s[~m]; kb=int(np.count_nonzero(wsc<c))
            pp=[]
            for D in Dvals:
                if kb>=D:
                    lp=(lgamma(kb+1)-lgamma(kb-D+1))-(lgamma(nw+1)-lgamma(nw-D+1)); pp.append(exp(lp))
                else: pp.append(0.0)
            ps.append(pp); nwrong.append(nw); ncorrect.append(nco); tk.append(truth[i]); tgt_all.append(tgt[i])
            # calc full top1 strict; compare saved argmax top1 (could differ on ties)
            topcalc=bool(c>float(wsc.max()))
            fullcalc.append(bool(k[int(np.argmax(s))]==truth[i]))
            if topcalc != bool(oldt[start+i]): errcount+=1
        start+=n
        print(pol,cell,'eligible',len(eligible),'used',len(tk),f'{time.time()-t0:.0f}s',flush=True)
    P=np.array(ps,np.float64); nwrong=np.array(nwrong); ncorrect=np.array(ncorrect); tk=np.array(tk); fullcalc=np.array(fullcalc,bool)
    print('\n===',pol,'cohort n',len(P),'full top1 saved',round(float(oldt[(oldncor>0)&((oldnc-oldncor)>=Dvals.max())].mean())*100,3),'calc',round(float(fullcalc.mean())*100,3),'mismatch with saved',errcount)
    print('mean nwrong',nwrong.mean(),'median',np.median(nwrong),'mean ncorrect',ncorrect.mean())
    outD={}
    for j,D in enumerate(Dvals):
        pj=P[:,j]; print('D',int(D),'mean expected top1 %.3f%%'%(100*pj.mean()))
        outD[str(int(D))]={'conditional_R1':float(pj.mean()),'delta_vs_D10':float((pj-P[:,0]).mean())}
    # cluster bootstrap by truth compound
    uniq,ci=np.unique(tk.astype(str),return_inverse=True); K=len(uniq); n=len(tk)
    ncl=np.bincount(ci,minlength=K).astype(float); Bt=5000; W=rng.multinomial(K,np.ones(K)/K,size=Bt).astype(float)
    for j,D in enumerate(Dvals):
        sums=np.bincount(ci,weights=P[:,j],minlength=K); bt=(W@sums)/(W@ncl)
        outD[str(int(D))]['lo']=float(np.percentile(bt,2.5)); outD[str(int(D))]['hi']=float(np.percentile(bt,97.5))
    # paired drop D10 to D200
    diff=P[:,0]-P[:,-1]; sd=np.bincount(ci,weights=diff,minlength=K); bt=(W@sd)/(W@ncl)
    pval=2*min((1+np.sum(bt<=0))/(Bt+1),(1+np.sum(bt>=0))/(Bt+1))
    res['polarities'][pol]={'n_queries':int(n),'n_compounds':int(K),'mean_nwrong':float(nwrong.mean()),'median_nwrong':float(np.median(nwrong)),'mean_ncorrect':float(ncorrect.mean()),'full_empirical_top1_on_cohort':float(fullcalc.mean()),'saved_full_top1_on_cohort':float(oldt[(oldncor>0)&((oldnc-oldncor)>=Dvals.max())].mean()),'by_D':outD,'drop_D10_to_D200_pp':float(100*diff.mean()),'drop_lo_pp':float(100*np.percentile(bt,2.5)),'drop_hi_pp':float(100*np.percentile(bt,97.5)),'p_drop':float(min(pval,1.0))}
    np.savez_compressed(f'{G}/crowding_subsampling_{pol}.npz',pD=P,nwrong=nwrong,ncorrect=ncorrect,truth=tk.astype(str),fullcalc=fullcalc)
json.dump(res,open(f'{G}/crowding_subsampling.json','w'),indent=2,ensure_ascii=False)
print('\nDONE',f'{time.time()-t0:.0f}s')