import fist_paths as _fp
"""Structural-similarity-controlled crowding (FiST): at fixed query and correct entries, draw 10 distractors either from the whole pool or the 10 most/least ECFP4-similar wrong candidates."""
import numpy as np, pandas as pd, pickle, json, time, math, h5py
from rdkit import Chem, RDLogger
from rdkit import DataStructs
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
G=_fp.ZXF_ROOT + '/realms_test/gastric'; B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; GL=_fp.ZXF_ROOT + '/realms_test/gnps_lib'
PPM=10.0; NSUB=500; t0=time.time()
libfp=pickle.load(open(f'{G}/library_fp_ecfp4_2048.pkl','rb'))['fp']
d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); cache=json.load(open(f'{G}/panel_structure_cache.json'))
mz={'POS':np.array(d['mz_pos']),'NEG':np.array(d['mz_neg'])}; names={'POS':d['n_pos'],'NEG':d['n_neg']}
meta_a=pd.read_parquet(f'{B}/meta_a.parquet'); p1=meta_a.precursor_mz.values.astype(np.float64); ik1=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); E1=np.load(f'{B}/train_real_emb.npy').astype(np.float32)
zg=np.load(f'{GL}/gnps_emb.npz',allow_pickle=True); ik2=zg['keys'].astype(str); p2=zg['prec'].astype(np.float64); E2=zg['E'].astype(np.float32)
zm=np.load(f'{MB}/massbank_emb3.npz',allow_pickle=True); ik3=zm['keys'].astype(str); p3=zm['prec'].astype(np.float64); E3=zm['E'].astype(np.float32)
SRC=[]
for E,ik,pr in ((E1,ik1,p1),(E2,ik2,p2),(E3,ik3,p3)):
 o=np.argsort(pr,kind='stable'); SRC.append((E[o],ik[o],pr[o]))
print('sources',sum(len(s[1]) for s in SRC),f'{time.time()-t0:.0f}s',flush=True)
qfp={}
for nm in cache:
 s=cache[nm].get('smi')
 if s:
  mol=Chem.MolFromSmiles(s)
  if mol is not None: qfp[nm]=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)
rng=np.random.RandomState(12345); recs=[]; skipped_no_fp=0; skipped_uncovered=0; skipped_small=0
for pol in ('POS','NEG'):
 for cell in ('GSE','AGS','HGC'):
  dcell=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True); Eq=dcell['E']; tgt=dcell['tgt']; n=len(tgt)
  sel=rng.choice(n,min(NSUB,n),replace=False)
  for i in sel:
   nm=names[pol][tgt[i]]; qf=qfp.get(nm)
   if qf is None: skipped_no_fp+=1; continue
   truth=(cache.get(nm,{}).get('ik') or '')[:14]; q=float(mz[pol][tgt[i]]); w=q*PPM*1e-6; parts=[]; ks=[]
   for Es,iks,ps in SRC:
    lo,hi=np.searchsorted(ps,q-w),np.searchsorted(ps,q+w)
    if hi>lo: parts.append(Es[lo:hi]@Eq[i]); ks.append(iks[lo:hi])
   if not parts: skipped_uncovered+=1; continue
   s=np.concatenate(parts); kk=np.concatenate(ks); m=(kk==truth); nco=int(m.sum())
   if nco==0: skipped_uncovered+=1; continue
   wrong=kk[~m]; nw=len(wrong); sw=s[~m]
   if nw<10: skipped_small+=1; continue
   fps=[libfp.get(str(k)) for k in wrong]
   if any(f is None for f in fps): missing=int(sum(f is None for f in fps)); continue
   tan=np.asarray(DataStructs.BulkTanimotoSimilarity(qf,fps),dtype=np.float32)
   order=np.argsort(-tan,kind='stable'); top=order[:10]; bot=order[-10:]
   c=float(s[m].max()); kb=int(np.count_nonzero(sw<c)); D=10
   p_rand=math.exp((math.lgamma(kb+1)-math.lgamma(kb-D+1))-(math.lgamma(nw+1)-math.lgamma(nw-D+1))) if kb>=D else 0.0
   top_hit=float(c>float(sw[top].max())); bot_hit=float(c>float(sw[bot].max()))
   recs.append((pol,truth,nw,c,p_rand,top_hit,bot_hit,float(tan[top].mean()),float(tan[top].max()),float(tan[bot].mean()),float(tan.mean())))
print('kept',len(recs),'no_fp',skipped_no_fp,'uncovered',skipped_uncovered,'small<10',skipped_small,f'{time.time()-t0:.0f}s',flush=True)
# arrays
n=len(recs); pol=np.array([r[0] for r in recs]); truth=np.array([r[1] for r in recs]); nw=np.array([r[2] for r in recs]); pr=np.array([r[4] for r in recs]); th=np.array([r[5] for r in recs]); bh=np.array([r[6] for r in recs]); ttop=np.array([r[7] for r in recs]); tmax=np.array([r[8] for r in recs]); tbot=np.array([r[9] for r in recs]); tmean=np.array([r[10] for r in recs])
np.savez_compressed(f'{G}/structural_distractors_fist.npz',pol=pol,truth=truth,nwrong=nw,p_random10=pr,hit_top10=th,hit_bottom10=bh,tan_top10_mean=ttop,tan_top10_max=tmax,tan_bottom10_mean=tbot,tan_all_mean=tmean)
# aggregate & cluster bootstrap by compound (within polarity or combined)
Bt=5000; rngb=np.random.default_rng(20261224)
def boot_diff(a,b,cl):
 u,ci=np.unique(cl.astype(str),return_inverse=True); K=len(u); ncl=np.bincount(ci,minlength=K).astype(float); W=rngb.multinomial(K,np.ones(K)/K,size=Bt).astype(float); da=np.bincount(ci,weights=a-b,minlength=K); bt=(W@da)/(W@ncl); p=2*min((1+np.sum(bt<=0))/(Bt+1),(1+np.sum(bt>=0))/(Bt+1)); return float((a-b).mean()),np.percentile(bt,[2.5,97.5]).tolist(),float(min(p,1)),K
out={'design':'ECFP4 Morgan (radius2,2048) Tanimoto of wrong candidates to the query true compound; same 500/cell sample; queries with valid query SMILES and >=10 wrong candidates. D=10 fixed: expected random10 exact vs deterministic top-10 most-similar vs bottom-10 least-similar.','n':n,'skipped_no_fp':int(skipped_no_fp),'skipped_uncovered':int(skipped_uncovered),'skipped_small':int(skipped_small),'polarities':{}}
for pp in ('POS','NEG','ALL'):
 m=np.ones(n,bool) if pp=='ALL' else (pol==pp); print('\n===',pp,'n',int(m.sum()),'compounds',len(set(truth[m])))
 print('random10 %.2f%% top10(sim) %.2f%% bottom10 %.2f%%'%(100*pr[m].mean(),100*th[m].mean(),100*bh[m].mean()))
 print('tan top10 mean %.3f max %.3f bottom10 mean %.3f all mean %.3f'%(ttop[m].mean(),tmax[m].mean(),tbot[m].mean(),tmean[m].mean()))
 vals={'n':int(m.sum()),'n_compounds':int(len(set(truth[m]))),'random10_top1':float(pr[m].mean()),'top10_similar_top1':float(th[m].mean()),'bottom10_top1':float(bh[m].mean()),'tan_top10_mean':float(ttop[m].mean()),'tan_top10_max':float(tmax[m].mean()),'tan_bottom10_mean':float(tbot[m].mean()),'tan_all_mean':float(tmean[m].mean())}
 for nm,a,b in [('top10_minus_random10',th[m],pr[m]),('top10_minus_bottom10',th[m],bh[m])]:
  v,et,pv,K=boot_diff(a,b,truth[m]); vals[nm]={'delta_pp':v*100,'lo_pp':et[0]*100,'hi_pp':et[1]*100,'p':pv}; print(nm,vals[nm])
 out['polarities'][pp]=vals
json.dump(out,open(f'{G}/structural_distractors_fist.json','w'),indent=2)
print('DONE',f'{time.time()-t0:.0f}s')