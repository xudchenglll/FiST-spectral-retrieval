import fist_paths as _fp
"""Cluster bootstrap (by target compound, pooling all queries across cells) for main library-expansion and MoNA contrasts."""
import numpy as np, pickle, json
G=_fp.ZXF_ROOT + '/realms_test/gastric'
Bootstrap=10000
rng=np.random.default_rng(20261223)
d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb'))
cache=json.load(open(f'{G}/panel_structure_cache.json'))
def truth_for(names): return np.array([(cache.get(n,{}).get('ik') or '')[:14] for n in names],dtype=object)
truth_by_pol={'POS':truth_for(d['n_pos']),'NEG':truth_for(d['n_neg'])}
pre=np.load(f'{G}/migration_perquery.npz')
post=np.load(f'{G}/mona_mechanism_official_top1.npz')
out={'method':'cluster bootstrap by target compound (14-char InChIKey), pooling all cells in each polarity; B=%d; seed=20261223'%Bootstrap,'polarities':{}}
for pol in ('POS','NEG'):
    tgt=np.concatenate([np.load(f'{G}/emb_{pol}_{cell}.npz',allow_pickle=True)['tgt'] for cell in ('GSE','AGS','HGC')])
    clusters=truth_by_pol[pol][tgt].astype(str)
    uniq,ci=np.unique(clusters,return_inverse=True)
    K=len(uniq)
    n=len(tgt)
    def arr(key,src=pre):
        return src[key].astype(bool)
    configs=['NIST20','NIST20+GNPS','NIST20+GNPS+MB']
    top={c:pre[f'{c}|{pol}__top1'].astype(bool) for c in configs}
    cov={c:(pre[f'{c}|{pol}__ncor']>0) for c in configs}
    # add after MoNA
    top['NIST20+GNPS+MB+MoNA']=post[f'{pol}__top1'].astype(bool)
    cov['NIST20+GNPS+MB+MoNA']=(post[f'{pol}__ncor']>0)
    # pre-aggregate cluster counts and sums
    ncl=np.bincount(ci,minlength=K).astype(np.float64)
    W=rng.multinomial(K,np.ones(K)/K,size=Bootstrap).astype(np.float64)
    def boot_stat(total_cluster):
        return W@total_cluster/(W@ncl)
    def summarize(vals, cluster_sums):
        bt=np.array([W@cluster_sums[:,j] for j in range(cluster_sums.shape[1]) if False])
    # store basic metrics and CIs
    per={}
    for c in configs+['NIST20+GNPS+MB+MoNA']:
        r1=top[c].mean(); cv=cov[c].mean(); cond=top[c].sum()/max(cov[c].sum(),1)
        r1s=np.bincount(ci,weights=top[c].astype(float),minlength=K)
        cents=np.bincount(ci,weights=cov[c].astype(float),minlength=K)
        r1boot=boot_stat(r1s); cboot=boot_stat(cents); condboot=(W@r1s)/(W@cents)
        per[c]={'R1':float(r1),'R1_lo':float(np.percentile(r1boot,2.5)),'R1_hi':float(np.percentile(r1boot,97.5)),
                'query_coverage':float(cv),'cov_lo':float(np.percentile(cboot,2.5)),'cov_hi':float(np.percentile(cboot,97.5)),
                'conditional_hit':float(cond),'cond_lo':float(np.percentile(condboot,2.5)),'cond_hi':float(np.percentile(condboot,97.5))}
    # contrasts: differences in R1 (percentage points); cover difference; conditional difference
    contrasts={
      'expansion_NIST20_to_full':('NIST20','NIST20+GNPS+MB'),
      'add_GNPS_to_NIST20':('NIST20','NIST20+GNPS'),
      'add_MassBank_to_NIST20+GNPS':('NIST20+GNPS','NIST20+GNPS+MB'),
      'MoNA_before_to_after':('NIST20+GNPS+MB','NIST20+GNPS+MB+MoNA'),
    }
    con={}
    for name,(a,b) in contrasts.items():
        dtop=top[b].astype(float)-top[a].astype(float)
        dcov=cov[b].astype(float)-cov[a].astype(float)
        rsum=np.bincount(ci,weights=dtop,minlength=K); csum=np.bincount(ci,weights=dcov,minlength=K)
        dboot=(W@rsum)/(W@ncl)
        dbootcov=(W@csum)/(W@ncl)
        # conditional difference within each replicate: sum top_b/sum cov_b - sum top_a/sum cov_a on same sampled clusters
        ta=np.bincount(ci,weights=top[a].astype(float),minlength=K); tb=np.bincount(ci,weights=top[b].astype(float),minlength=K)
        ca=np.bincount(ci,weights=cov[a].astype(float),minlength=K); cb=np.bincount(ci,weights=cov[b].astype(float),minlength=K)
        condboot=(W@tb)/(W@cb)-(W@ta)/(W@ca)
        p_r=2*min((1+np.sum(dboot<=0))/(Bootstrap+1),(1+np.sum(dboot>=0))/(Bootstrap+1))
        con[name]={'delta_R1_pp':float(100*dtop.mean()),'lo_pp':float(100*np.percentile(dboot,2.5)),'hi_pp':float(100*np.percentile(dboot,97.5)),'p_two_sided_boot':float(min(p_r,1.0)),
                   'delta_coverage_pp':float(100*dcov.mean()),'cov_lo_pp':float(100*np.percentile(dbootcov,2.5)),'cov_hi_pp':float(100*np.percentile(dbootcov,97.5)),
                   'delta_cond_pp':float(100*((top[b].sum()/cov[b].sum())-(top[a].sum()/cov[a].sum()))),'cond_lo_pp':float(100*np.percentile(condboot,2.5)),'cond_hi_pp':float(100*np.percentile(condboot,97.5))}
    out['polarities'][pol]={'n_queries':int(n),'n_compounds':int(K),'cluster_size_queries':{'min':int(ncl.min()),'median':float(np.median(ncl)),'mean':float(ncl.mean()),'max':int(ncl.max())},'metrics':per,'contrasts':con}
    print('\n===',pol,'n',n,'clusters',K,'cluster sizes med/max',np.median(ncl),ncl.max())
    for c,v in per.items(): print(c,'R1 %.2f [%.2f,%.2f] cov %.2f cond %.2f [%.2f,%.2f]'%(v['R1']*100,v['R1_lo']*100,v['R1_hi']*100,v['query_coverage']*100,v['conditional_hit']*100,v['cond_lo']*100,v['cond_hi']*100))
    for k,v in con.items(): print(k,'dR1 %.2f [%.2f,%.2f] p %.4f'%(v['delta_R1_pp'],v['lo_pp'],v['hi_pp'],v['p_two_sided_boot']),'dcond %.2f [%.2f,%.2f]'%(v['delta_cond_pp'],v['cond_lo_pp'],v['cond_hi_pp']))
json.dump(out,open(f'{G}/cluster_bootstrap.json','w'),indent=2,ensure_ascii=False)
print('\nDONE')