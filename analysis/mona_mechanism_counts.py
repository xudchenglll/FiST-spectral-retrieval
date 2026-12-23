import fist_paths as _fp
"""Quick MoNA mechanism stats: candidate-count shift after adding MoNA (mass-window only)."""
import numpy as np, pickle, json, time
G=_fp.ZXF_ROOT + '/realms_test/gastric'
B=_fp.REPRO_ROOT + '/bench'
PPM=10.0
t0=time.time()
data=pickle.load(open(f'{G}/gastric_parsed.pkl','rb'))
cache=json.load(open(f'{G}/panel_structure_cache.json'))
z=np.load(_fp.ZXF_ROOT + '/realms_test/mona/mona_emb.npz',allow_pickle=True)
pmo=z['prec'].astype(np.float64); kmo=z['keys'].astype(str)
o=np.argsort(pmo); pmo=pmo[o]; kmo=kmo[o]
print('MoNA loaded',len(pmo),f'{time.time()-t0:.0f}s',flush=True)
pre=np.load(f'{G}/migration_perquery.npz')
for pol,mzs,names in (('POS',np.array(data['mz_pos']),data['n_pos']),('NEG',np.array(data['mz_neg']),data['n_neg'])):
    truth_by_pol=np.array([(cache.get(n,{}).get('ik') or '')[:14] for n in names])
    nold=pre[f'NIST20+GNPS+MB|{pol}__nc']; ncor_old=pre[f'NIST20+GNPS+MB|{pol}__ncor']; top1_old=pre[f'NIST20+GNPS+MB|{pol}__top1']
    all_new=[]; all_correct=[]
    start=0
    for cell in ('GSE','AGS','HGC'):
        d=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True)
        tgt=d['tgt']; qmz=mzs[tgt]
        n=len(qmz)
        newnc=np.zeros(n,np.int32); ncor=np.zeros(n,np.int32)
        for i,q in enumerate(qmz):
            w=float(q)*PPM*1e-6
            lo,hi=np.searchsorted(pmo,q-w),np.searchsorted(pmo,q+w)
            newnc[i]=hi-lo
            if hi>lo:
                ncor[i]=np.sum(kmo[lo:hi]==truth_by_pol[tgt[i]])
        all_new.append(newnc); all_correct.append(ncor)
        print(pol,cell,'done',f'{time.time()-t0:.0f}s',flush=True)
    newnc=np.concatenate(all_new); newcor=np.concatenate(all_correct)
    oldnc=nold.astype(np.int64); oldcor=ncor_old.astype(np.int64); after=oldnc+newnc; aftercor=oldcor+newcor
    assert len(after)==len(oldnc)
    print('\n===',pol,'n',len(after))
    for tag,a in [('before',oldnc),('after',after)]:
        print(tag,'mean',round(float(a.mean()),1),'median',np.median(a),'p90',np.percentile(a,90),'p99',np.percentile(a,99),'share>200',round(float((a>200).mean()*100),1),'share>100',round(float((a>100).mean()*100),1))
        print('  mean covered candidates',round(float(a[oldcor>0].mean()),1) if tag=='before' else round(float(a[aftercor>0].mean()),1))
    print('mean new MoNA candidates per query',round(float(newnc.mean()),2),'median',np.median(newnc),'p90',np.percentile(newnc,90),'max',newnc.max())
    print('query coverage before/after',round(float((oldcor>0).mean()*100),2),round(float((aftercor>0).mean()*100),2))
    print('newly covered queries',int(np.sum((oldcor==0)&(aftercor>0))))
    print('R@1 before (from perquery top1)',round(float(top1_old.mean()*100),2))
    print('conditional hit before',round(float(top1_old.mean()/(oldcor>0).mean()*100),2),'after implied by mona eval R1')
    # new candidates where query was covered before
    print('among already covered, mean new MoNA candidates',round(float(newnc[oldcor>0].mean()),2),'NEG/other')
    print('share of queries with newc>200',round(float((newnc>200).mean()*100),2))
    # old nc by old top1 correct/wrong
    print('old nc among covered top1 correct',round(float(oldnc[top1_old].mean()),1),'wrong',round(float(oldnc[(oldcor>0)&(~top1_old)].mean()),1))
    print('new candidates among covered old top1 correct',round(float(newnc[top1_old].mean()),1),'wrong',round(float(newnc[(oldcor>0)&(~top1_old)].mean()),1))