import fist_paths as _fp
"""Controlled crowding with a traditional baseline (Modified Cosine) and FiST on the same sampled gastric queries.
Random subsample 500 queries per cell-line/polarity. Correct entries held fixed; retain random fraction f of wrong candidates.
"""
import json, pickle, time, h5py
import numpy as np, pandas as pd
H5=_fp.REPRO_ROOT + '/data/nist20_processed.hdf5'; B=_fp.REPRO_ROOT + '/bench'; G=_fp.ZXF_ROOT + '/realms_test/gastric'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; GL=_fp.ZXF_ROOT + '/realms_test/gnps_lib'
PPM=10.0; NSUB=500; NBIN=20000; TOL=0.05; t0=time.time(); FR=np.array([0.10,0.25,0.50,0.75,1.00])
data=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); store=data['store']; cache=json.load(open(f'{G}/panel_structure_cache.json'))
mz_pos,n_pos=np.array(data['mz_pos']),data['n_pos']; mz_neg,n_neg=np.array(data['mz_neg']),data['n_neg']
truth_pos=[(cache.get(n,{}).get('ik') or '')[:14] or None for n in n_pos]; truth_neg=[(cache.get(n,{}).get('ik') or '')[:14] or None for n in n_neg]
meta_a=pd.read_parquet(f'{B}/meta_a.parquet')
E1=np.load(f'{B}/train_real_emb.npy').astype(np.float32); ik1=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); p1=meta_a.precursor_mz.values.astype(np.float64)
zg=np.load(f'{GL}/gnps_emb.npz',allow_pickle=True); E2,ik2,p2=zg['E'].astype(np.float32),zg['keys'].astype(str),zg['prec'].astype(np.float64)
gnps_rows=json.load(open(f'{B}/gnps_rows.json'))
zm=np.load(f'{MB}/massbank_emb3.npz',allow_pickle=True); E3,ik3,p3=zm['E'].astype(np.float32),zm['keys'].astype(str),zm['prec'].astype(np.float64)
mb_rows=json.load(open(f'{MB}/massbank_parsed3.json'))
o1=np.argsort(p1,kind='stable'); o2=np.argsort(p2,kind='stable'); o3=np.argsort(p3,kind='stable')
SRC=[(E1[o1],ik1[o1],p1[o1]),(E2[o2],ik2[o2],p2[o2]),(E3[o3],ik3[o3],p3[o3])]
print('sources ready',f'{time.time()-t0:.0f}s',flush=True)

def binvec(mz,it,lo=0.0,hi=1000.0,tol=TOL):
    n=int((hi-lo)/tol); v=np.zeros(n,np.float32); b=((np.asarray(mz,float)-lo)/tol).astype(int); ok=(b>=0)&(b<n); np.maximum.at(v,b[ok],np.asarray(it,np.float32)[ok]); return v
def sparse_cvec(v):
    idx=np.nonzero(v)[0].astype(np.int32); return idx,np.sqrt(v[idx]).astype(np.float32)
def modcos_sparse(qa,cidx,cval,nq):
    if len(cidx)==0: return 0.0
    s=float(np.dot(qa[cidx],cval)); m=cidx+1<NBIN; s+=float(np.dot(qa[cidx[m]+1],cval[m])); m2=cidx>0; s+=float(np.dot(qa[cidx[m2]-1],cval[m2])); nc=float(np.sqrt(np.sum(cval.astype(np.float64)**2))); return s/(nq*nc) if nq>0 and nc>0 else 0.0

def pvec(score,kk,tq):
    m=(kk==tq); nco=int(m.sum())
    if nco==0: return None,None
    nw=len(score)-nco; c=float(score[m].max()); kb=int(np.count_nonzero(score[~m]<c)); pp=np.zeros(len(FR),np.float64)
    for jj,f in enumerate(FR):
        D=int(round(float(f)*nw))
        if D==0: pp[jj]=1.0
        elif kb>=D: pp[jj]=np.exp((__import__('math').lgamma(kb+1)-__import__('math').lgamma(kb-D+1))-(__import__('math').lgamma(nw+1)-__import__('math').lgamma(nw-D+1)))
    return pp,nw

rng=np.random.RandomState(12345); Ps={'FiST':[],'ModCos':[]}; truthlist=[]; oldtop={'FiST':[],'ModCos':[]}; nwrong=[]; # coverage counts
with h5py.File(H5,'r') as f:
    sids=[x.decode() if isinstance(x,bytes) else x for x in f['metadata']['spec_ids'][:]]; sid2i={s:i for i,s in enumerate(sids)}; sp_cache=[{}, {}, {}]
    def get_sp(si,kk):
        c=sp_cache[si]
        if kk in c: return c[kk]
        if si==0:
            j=int(o1[kk]); sid=meta_a.identifier.values[j]; i=sid2i.get(sid)
            if i is None: v=(np.array([],np.int32),np.array([],np.float32))
            else:
                g=f[f'samples/sample_{i}']; v=sparse_cvec(binvec(g['mzs'][:].astype(np.float64),g['intensities'][:].astype(np.float64)))
        elif si==1:
            r=gnps_rows[int(o2[kk])]; v=sparse_cvec(binvec(np.asarray(r['mz'],float),np.asarray(r['int'],float)))
        else:
            r=mb_rows[int(o3[kk])]; v=sparse_cvec(binvec(np.asarray(r['mz'],float),np.asarray(r['int'],float)))
        c[kk]=v; return v
    for pol in ('POS','NEG'):
        pref=mz_pos if pol=='POS' else mz_neg; truth=truth_pos if pol=='POS' else truth_neg
        for cell in ('GSE','AGS','HGC'):
            recs=[r for r in store[f'{pol}_{cell}'] if len(r['mz'])>=5 and truth[r['target']]]
            sel=rng.choice(len(recs),min(NSUB,len(recs)),replace=False)
            Eq=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True)['E']; ncov=0
            for cnt,j in enumerate(sel):
                r=recs[j]; q=float(pref[r['target']]); w=q*PPM*1e-6; vq=binvec(np.asarray(r['mz'],float),np.asarray(r['int'],float)); qa=np.sqrt(vq); nq=float(np.linalg.norm(qa))
                sf=[]; sm=[]; ks=[]; ss=[]
                for si,(sE,sK,sP) in enumerate(SRC):
                    lo,hi=np.searchsorted(sP,q-w),np.searchsorted(sP,q+w)
                    if hi<=lo: continue
                    sf.append(sE[lo:hi]@Eq[j]); arr=np.empty(hi-lo,dtype=np.float32)
                    for t in range(hi-lo):
                        cidx,cval=get_sp(si,lo+t); arr[t]=modcos_sparse(qa,cidx,cval,nq)
                    sm.append(arr); ks.append(sK[lo:hi]); ss.append(np.full(hi-lo,si,dtype=np.int8))
                if not ks: continue
                SF=np.concatenate(sf); SM=np.concatenate(sm); KK=np.concatenate(ks); tq=truth[r['target']]
                p1_,nw1=pvec(SF,KK,tq); p2_,nw2=pvec(SM,KK,tq)
                if p1_ is None: continue
                Ps['FiST'].append(p1_); Ps['ModCos'].append(p2_); nwrong.append(nw1); truthlist.append(tq); ncov+=1
                oldtop['FiST'].append(bool(KK[int(np.argmax(SF))]==tq)); oldtop['ModCos'].append(bool(KK[int(np.argmax(SM))]==tq))
            print(pol,cell,'selected',len(sel),'covered',ncov,'total',len(truthlist),f'{time.time()-t0:.0f}s',flush=True)

P={k:np.array(v) for k,v in Ps.items()}; T=np.array(truthlist); nwrong=np.array(nwrong); oldtop={k:np.array(v) for k,v in oldtop.items()}
uniq,ci=np.unique(T.astype(str),return_inverse=True); K=len(uniq); n=len(T); ncl=np.bincount(ci,minlength=K).astype(float); Bt=5000; rngb=np.random.default_rng(20261224); W=rngb.multinomial(K,np.ones(K)/K,size=Bt).astype(float)
res={'design':'Random sample 500 queries per cell-line/polarity; covered only; fixed correct entries; random fraction f of wrong candidates retained; expected top1 computed exactly. Strict-win (ties not counted as wins).','NSUB_per_cell':NSUB,'n_covered':int(n),'n_compounds':int(K),'fractions':FR.tolist(),'methods':{}}
for method in ('FiST','ModCos'):
    out={}
    print('\n===',method,'n',n,'compounds',K,'mean_nwrong',nwrong.mean(),'top1_argmax',oldtop[method].mean()*100)
    for j,f in enumerate(FR):
        pj=P[method][:,j]; sums=np.bincount(ci,weights=pj,minlength=K); bt=(W@sums)/(W@ncl)
        out[str(f)]={'mean':float(pj.mean()),'lo':float(np.percentile(bt,2.5)),'hi':float(np.percentile(bt,97.5))}
        print(' f %.2f top1 %.2f%% [%.2f,%.2f]'%(f,pj.mean()*100,np.percentile(bt,2.5)*100,np.percentile(bt,97.5)*100))
    diff=P[method][:,0]-P[method][:,-1]; sd=np.bincount(ci,weights=diff,minlength=K); bt=(W@sd)/(W@ncl); out['drop_f10_to_f100_pp']=float(100*diff.mean()); out['drop_lo_pp']=float(100*np.percentile(bt,2.5)); out['drop_hi_pp']=float(100*np.percentile(bt,97.5)); out['top1_argmax']=float(oldtop[method].mean())
    res['methods'][method]=out
# paired method difference at each f: FiST - ModCos
res['paired_FiST_minus_ModCos']={}
for j,f in enumerate(FR):
    diff=P['FiST'][:,j]-P['ModCos'][:,j]; sd=np.bincount(ci,weights=diff,minlength=K); bt=(W@sd)/(W@ncl); p=2*min((1+np.sum(bt<=0))/(Bt+1),(1+np.sum(bt>=0))/(Bt+1)); res['paired_FiST_minus_ModCos'][str(f)]={'delta_pp':float(100*diff.mean()),'lo_pp':float(100*np.percentile(bt,2.5)),'hi_pp':float(100*np.percentile(bt,97.5)),'p':float(min(p,1))}
    print('FiST-ModCos f%.2f Δ %.2f [%.2f,%.2f] p%.4g'%(f,diff.mean()*100,np.percentile(bt,2.5)*100,np.percentile(bt,97.5)*100,p))
json.dump(res,open(f'{G}/baseline_crowding_subsample.json','w'),indent=2)
np.savez_compressed(f'{G}/baseline_crowding_subsample.npz',pF=P['FiST'],pM=P['ModCos'],nwrong=nwrong,truth=T.astype(str),topF=oldtop['FiST'],topM=oldtop['ModCos'])
print('DONE',f'{time.time()-t0:.0f}s')