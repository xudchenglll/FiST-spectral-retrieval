import fist_paths as _fp
"""NIST20 test leave-one-out with +/-10 ppm precursor prefilter (eligible n expected 26,182): instrument and CE strata, plus restricted cross-instrument retrieval."""
import numpy as np, pandas as pd, json, time
B=_fp.REPRO_ROOT + '/bench'; t0=time.time()
E=np.load(f'{B}/E_q_test.npy').astype(np.float32); E/=(np.linalg.norm(E,axis=1,keepdims=True)+1e-8)
lab=pd.read_csv(_fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/02_Processed_Data/labels_with_split.tsv',sep='\t',usecols=['spec_id','split','instrument','collision_energy','inchikey_2d'])
te=lab[lab.split=='test'].reset_index(drop=True); truth=te.inchikey_2d.astype(str).values; instr=te.instrument.astype(str).values; ce=te.collision_energy.values.astype(float)
z=np.load(f'{B}/E_q_meta.npz',allow_pickle=True); prec=z['prec'].astype(np.float64); assert np.mean(truth==z['truth'].astype(str))==1
N=len(E); top1=np.zeros(N,bool); top5=np.zeros(N,bool); eligible=np.zeros(N,bool)
# compute top5 with mass-window mask and self excluded
for s in range(0,N,256):
 e=min(s+256,N); sm=E[s:e]@E.T; ppm=np.abs(prec[None,:]-prec[s:e,None])/prec[s:e,None]*1e6; ok=np.isfinite(ppm)&(ppm<=10); sm=np.where(ok,sm,-1e9); sm[np.arange(e-s),np.arange(s,e)]=-np.inf
 ok_self=ok.copy(); ok_self[np.arange(e-s),np.arange(s,e)]=False; has=ok_self.any(1); eligible[s:e]=has
 idx=np.argpartition(-sm,5,axis=1)[:,:5]; rows=np.arange(e-s)[:,None]; vals=sm[rows,idx]; order=np.argsort(-vals,axis=1); idx2=idx[rows,order]; k=truth[idx2]
 top1[s:e]=(k[:,0]==truth[s:e]) & has; top5[s:e]=((k==truth[s:e,None]).any(1)) & has
print('eligible',eligible.sum(),'R1 eligible %.4f R5 eligible %.4f'%(100*top1[eligible].mean(),100*top5[eligible].mean()),f'{time.time()-t0:.0f}s')
out={'overall':{'n_total':N,'n_eligible':int(eligible.sum()),'R1_eligible':float(top1[eligible].mean()),'R5_eligible':float(top5[eligible].mean())},'by_instrument':{},'by_CE':{},'cross_instrument':{}}
for v in ['HCD','QTOF']:
 m=eligible&(instr==v); out['by_instrument'][v]={'n_eligible':int(m.sum()),'R1':float(top1[m].mean()),'R5':float(top5[m].mean())}; print('inst',v,int(m.sum()),'R1 %.2f R5 %.2f'%(100*top1[m].mean(),100*top5[m].mean()))
for v in ['HCD','QTOF']:
 for lo,hi in zip([0,10,20,30,40,50,70,100],[10,20,30,40,50,70,100,400]):
  m=eligible&(instr==v)&(ce>=lo)&(ce<hi)
  if m.sum(): out['by_CE'][f'{v}_{lo}_{hi}']={'n':int(m.sum()),'R1':float(top1[m].mean()),'R5':float(top5[m].mean())}; print('CE',v,lo,hi,int(m.sum()),'R1 %.2f'%(100*top1[m].mean()))
# cross-instrument restricted to opposite instrument and mass window, excluding self automatically because other instrument
for v,other in [('HCD','QTOF'),('QTOF','HCD')]:
 qi=np.where(instr==v)[0]; li=np.where(instr==other)[0]
 hit=np.zeros(len(qi),bool); avail_correct=np.zeros(len(qi),bool)
 for st in range(0,len(qi),128):
  ee=min(st+128,len(qi)); ids=qi[st:ee]; sm=E[ids]@E[li].T; pp=np.abs(prec[li][None,:]-prec[ids,None])/prec[ids,None]*1e6; sm=np.where(pp<=10,sm,-1e9); idx=np.argmax(sm,axis=1); hit[st:ee]=truth[li[idx]]==truth[ids]; avail_correct[st:ee]=(truth[li][None,:]==truth[ids,None]).any(1) & (pp<=10).any(1)
 # paired baseline: same-instrument restricted candidates excluding self for these queries, only on queries with other-instrument correct availability
 hit_same=np.zeros(len(qi),bool)
 for st in range(0,len(qi),128):
  ee=min(st+128,len(qi)); ids=qi[st:ee]; sm=E[ids]@E[qi].T; pp=np.abs(prec[qi][None,:]-prec[ids,None])/prec[ids,None]*1e6; sm=np.where(pp<=10,sm,-1e9); # local indices
  sm[np.arange(ee-st),np.arange(st,ee)]=-np.inf; idx=np.argmax(sm,axis=1); hit_same[st:ee]=truth[qi[idx]]==truth[ids]
 out['cross_instrument'][f'{v}_to_{other}']={'n_queries':int(len(qi)),'n_with_correct_other_instrument':int(avail_correct.sum()),'R1_other_instrument_all':float(hit.mean()),'R1_other_instrument_among_available':float(hit[avail_correct].mean()),'R1_same_instrument_among_available':float(hit_same[avail_correct].mean()),'R1_same_instrument_all':float(hit_same.mean())}
 print('cross',v,'->',other,'available',int(avail_correct.sum()),'R1 other available %.2f same available %.2f all other %.2f'%(100*hit[avail_correct].mean(),100*hit_same[avail_correct].mean(),100*hit.mean()))
json.dump(out,open(f'{B}/nist20_instrument_ce_analysis.json','w'),indent=2)
print('DONE',f'{time.time()-t0:.0f}s')