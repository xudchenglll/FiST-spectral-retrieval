import fist_paths as _fp
import numpy as np, pandas as pd, pickle, json, time, copy
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
B=_fp.REPRO_ROOT + '/bench'; G=_fp.ZXF_ROOT + '/realms_test/gastric'; t0=time.time()
z=np.load(f'{B}/rerank_v2_top50.npz',allow_pickle=True); D=z['D']; I=z['I']; mass_ok=z['mass_ok']; cand_pc=z['cand_pc']; truth=z['truth'].astype(str)
ik_tr=np.load(f'{B}/train_real_ik.npy',allow_pickle=True).astype(str); names=np.load(f'{B}/scan_names.npy',allow_pickle=True); ds=np.load(f'{B}/scan_ds.npy',allow_pickle=True); nm_te=names[np.where(ds=='nist20_test')[0]]
lib_ik=np.concatenate([ik_tr,nm_te]).astype(str)
# build fingerprints from existing experimental map + NIST20 label table
fp=pickle.load(open(f'{G}/library_fp_ecfp4_2048.pkl','rb'))['fp']; print('existing fps',len(fp),f'{time.time()-t0:.0f}s')
labels=pd.read_csv(_fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/02_Processed_Data/labels_with_split.tsv',sep='\t',usecols=['smiles','inchikey_2d'])
need=set(truth)|set(lib_ik[np.unique(I)])
missing=[k for k in need if k not in fp]
print('need',len(need),'missing fps',len(missing),f'{time.time()-t0:.0f}s')
sub=labels.drop_duplicates('inchikey_2d'); m=sub[sub.inchikey_2d.astype(str).isin(missing)]; print('label smiles available',len(m),f'{time.time()-t0:.0f}s')
bad=0
for k,s in zip(m.inchikey_2d.astype(str),m.smiles):
 if k in fp: continue
 mol=Chem.MolFromSmiles(str(s))
 if mol is None: bad+=1; continue
 fp[k]=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)
print('fps now',len(fp),'bad',bad,f'{time.time()-t0:.0f}s')
def t1_tanimoto(order=None):
 vals=[]; miss=0
 for i in range(len(truth)):
  ci=I[i,int(np.argmax(D[i]))] if order is None else I[i,int(order[i,0])]
  ck=str(lib_ik[ci]); qk=str(truth[i])
  if qk not in fp or ck not in fp: miss+=1; continue
  vals.append(DataStructs.TanimotoSimilarity(fp[qk],fp[ck]))
 return np.array(vals),miss
before,miss=t1_tanimoto(); print('before tanimoto mean',before.mean(),'miss',miss)
# original tuned on all (w1=.3,w2=0)
sc_all=D+0.3*mass_ok; ord_all=np.argsort(-sc_all,axis=1)[:,:50]; aft,_=t1_tanimoto(ord_all); print('after tuned-on-test tanimoto mean',aft.mean())
# OOF from saved folds weights
from sklearn.model_selection import GroupKFold
res=json.load(open(f'{B}/rerank_v2_nestedcv.json'))
weights=[(f['w1'],f['w2']) for f in res['folds']]
gkf=GroupKFold(n_splits=5,shuffle=True,random_state=42); ord_oof=np.zeros_like(I)
for fi,(tr,va) in enumerate(gkf.split(np.zeros(len(truth)),groups=truth)):
 w1,w2=weights[fi]; sc=D[va]+w1*mass_ok[va]+w2*cand_pc[va]; order=np.argsort(-sc,axis=1)[:,:50]; ord_oof[va]=I[va][np.arange(len(va))[:,None],order]
 # not actually need normalized indices, t1 func uses order indices wrongly; compute values directly below
vals=[]; miss=0
for i in range(len(truth)):
 ck=str(lib_ik[int(ord_oof[i,0])]); qk=str(truth[i])
 if qk not in fp or ck not in fp: miss+=1; continue
 vals.append(DataStructs.TanimotoSimilarity(fp[qk],fp[ck]))
oof=np.array(vals); print('after OOF tanimoto mean',oof.mean(),'miss',miss,'n',len(oof))
out={'before_tanimoto':float(before.mean()),'after_tuned_on_test_tanimoto':float(aft.mean()),'after_oof_tanimoto':float(oof.mean()),'n':int(len(oof)),'missing':int(miss)}
json.dump(out,open(f'{B}/rerank_v2_tanimoto_nested.json','w'),indent=2); print(out)