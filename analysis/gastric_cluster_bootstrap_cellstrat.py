"""Cell-line-stratified compound-cluster bootstrap: resample target compounds within each cell line separately, preserve 3-strata composition."""
import numpy as np, pickle, json
G='/mnt/e/zxf/realms_test/gastric'; BOUT=10000; rng=np.random.default_rng(20261225)
d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb')); cache=json.load(open(f'{G}/panel_structure_cache.json'))
truth={'POS':np.array([(cache.get(n,{}).get('ik') or '')[:14] for n in d['n_pos']],dtype=object),'NEG':np.array([(cache.get(n,{}).get('ik') or '')[:14] for n in d['n_neg']],dtype=object)}
pre=np.load(f'{G}/migration_perquery.npz'); post=np.load(f'{G}/mona_mechanism_official_top1.npz')
out={'method':'cell-line-stratified compound-cluster bootstrap; within each cell line resample target compounds with replacement; B=10000; seed=20261225','polarities':{}}
for pol in ('POS','NEG'):
    slices=[]; off=0; truth_cells=[]
    for cell in ('GSE','AGS','HGC'):
        tgt=np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True)['tgt']; n=len(tgt); slices.append((cell,off,off+n)); truth_cells.append(truth[pol][tgt].astype(str)); off+=n
    n=off
    def top(cfg):
        if cfg=='AFTER': return post[f'{pol}__top1'].astype(bool)
        return pre[f'{cfg}|{pol}__top1'].astype(bool)
    def cov(cfg):
        if cfg=='AFTER': return (post[f'{pol}__ncor']>0)
        return (pre[f'{cfg}|{pol}__ncor']>0)
    configs=['NIST20','NIST20+GNPS','NIST20+GNPS+MB','AFTER']
    # per cell cluster ids and counts; offsets match
    cellinfo=[]
    for ci,(cell,lo,hi) in enumerate(slices):
        u,inv=np.unique(truth_cells[ci],return_inverse=True); K=len(u); ncl=np.bincount(inv,minlength=K).astype(float); W=rng.multinomial(K,np.ones(K)/K,size=BOUT).astype(float); cellinfo.append((lo,hi,inv,K,ncl,W))
    allinfo={}
    for cfg in configs:
        t=top(cfg)[:n].astype(float); c=cov(cfg)[:n].astype(float)
        # accumulate per bootstrap across cells
        bt_num=np.zeros(BOUT); bt_den=np.zeros(BOUT); bt_cnum=np.zeros(BOUT); bt_cden=np.zeros(BOUT)
        for lo,hi,inv,K,ncl,W in cellinfo:
            bt_num+=W@np.bincount(inv,weights=t[lo:hi],minlength=K); bt_den+=W@ncl
            bt_cden+=W@np.bincount(inv,weights=c[lo:hi],minlength=K)
        allinfo[cfg]=(bt_num,bt_den,bt_cden)
        cond=bt_num/bt_cden; # num queries correct divided by covered queries per boot
        # point estimates
        r1=t.mean(); cv=c.mean(); cc=t.sum()/c.sum()
        out['polarities'].setdefault(pol,{}).setdefault('metrics',{})[cfg]={'R1':float(r1),'R1_lo':float(np.percentile(bt_num/bt_den,2.5)),'R1_hi':float(np.percentile(bt_num/bt_den,97.5)),'coverage':float(cv),'coverage_lo':float(np.percentile(bt_cden/bt_den,2.5)),'coverage_hi':float(np.percentile(bt_cden/bt_den,97.5)),'conditional':float(cc),'cond_lo':float(np.percentile(cond,2.5)),'cond_hi':float(np.percentile(cond,97.5))}
    contrasts={'expansion_NIST20_to_full':('NIST20','NIST20+GNPS+MB'),'add_GNPS':('NIST20','NIST20+GNPS'),'add_MassBank':('NIST20+GNPS','NIST20+GNPS+MB'),'MoNA_before_to_after':('NIST20+GNPS+MB','AFTER')}
    for name,(a,b) in contrasts.items():
        # per query deltas
        ta,tb=top(a)[:n].astype(float),top(b)[:n].astype(float); ca,cb=cov(a)[:n].astype(float),cov(b)[:n].astype(float)
        numdR=np.zeros(BOUT); numdC=np.zeros(BOUT); den=np.zeros(BOUT)
        numA=np.zeros(BOUT);numB=np.zeros(BOUT);covA=np.zeros(BOUT);covB=np.zeros(BOUT)
        for lo,hi,inv,K,ncl,W in cellinfo:
            numdR+=W@np.bincount(inv,weights=(tb-ta)[lo:hi],minlength=K)
            numdC+=W@np.bincount(inv,weights=(cb-ca)[lo:hi],minlength=K)
            den+=W@ncl
            numA+=W@np.bincount(inv,weights=ta[lo:hi],minlength=K); numB+=W@np.bincount(inv,weights=tb[lo:hi],minlength=K)
            covA+=W@np.bincount(inv,weights=ca[lo:hi],minlength=K); covB+=W@np.bincount(inv,weights=cb[lo:hi],minlength=K)
        dR=numdR/den; dC=numdC/den
        dCond=numB/covB-numA/covA
        dRpoint=float((tb-ta).mean()); dCpoint=float((cb-ca).mean()); dcondpoint=float(tb.sum()/cb.sum()-ta.sum()/ca.sum())
        out['polarities'][pol].setdefault('contrasts',{})[name]={'delta_R1_pp':dRpoint*100,'lo_pp':float(np.percentile(dR,2.5)*100),'hi_pp':float(np.percentile(dR,97.5)*100),'delta_cov_pp':dCpoint*100,'cov_lo_pp':float(np.percentile(dC,2.5)*100),'cov_hi_pp':float(np.percentile(dC,97.5)*100),'delta_cond_pp':dcondpoint*100,'cond_lo_pp':float(np.percentile(dCond,2.5)*100),'cond_hi_pp':float(np.percentile(dCond,97.5)*100)}
        print(pol,name,'dR %.2f [%.2f,%.2f]'%(dRpoint*100,np.percentile(dR,2.5)*100,np.percentile(dR,97.5)*100),'dcond %.2f [%.2f,%.2f]'%(dcondpoint*100,np.percentile(dCond,2.5)*100,np.percentile(dCond,97.5)*100))
    print()
json.dump(out,open(f'{G}/cluster_bootstrap_cellstrat.json','w'),indent=2,ensure_ascii=False)
print('DONE')