import fist_paths as _fp
import os, json, pickle, time, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog('rdApp.*')
B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'; G=_fp.ZXF_ROOT + '/realms_test/gastric'
t0=time.time()
m=pd.read_parquet(f'{B}/meta_a.parquet',columns=['ik14','smiles']).drop_duplicates('ik14')
print('NIST unique',len(m)); smi={str(k):str(v) for k,v in zip(m.ik14,m.smiles) if isinstance(v,str) and v.strip()}
r=json.load(open(f'{B}/gnps_rows.json')); print('GNPS',len(r));
for x in r:
    k=str(x.get('key',''))[:14]; s=x.get('smi')
    if k and isinstance(s,str) and s.strip() and k not in smi: smi[k]=s
# MassBank MSP smiles (InChIKey then SMILES in each record)
ik=None; ns=0
for line in open(f'{MB}/MassBank_NISTformat.msp',encoding='utf-8',errors='ignore'):
    if line.startswith('InChIKey:'):
        ik=line.split(':',1)[1].strip().split('-')[0][:14]
    elif line.startswith('SMILES:') and ik:
        s=line.split(':',1)[1].strip()
        if s and ik not in smi: smi[ik]=s; ns+=1
print('added MB smiles',ns,'total',len(smi),f'{time.time()-t0:.0f}s',flush=True)
# fingerprints
fp={}; bad=0
for k,s in smi.items():
    mol=Chem.MolFromSmiles(s)
    if mol is None: bad+=1; continue
    fp[k]=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)
print('fingerprints',len(fp),'bad',bad,f'{time.time()-t0:.0f}s',flush=True)
# query smiles coverage
cache=json.load(open(f'{G}/panel_structure_cache.json')); d=pickle.load(open(f'{G}/gastric_parsed.pkl','rb'))
for pol in ('POS','NEG'):
    names=d['n_pos'] if pol=='POS' else d['n_neg']; tgt=np.load(f'{G}/emb_{pol}_GSE.npz',allow_pickle=True)['tgt']; 
    valid=[]; qf={}
    for nm in names:
        s=cache.get(nm,{}).get('smi'); 
        if s:
            mol=Chem.MolFromSmiles(s)
            if mol is not None: qf[nm]=AllChem.GetMorganFingerprintAsBitVect(mol,2,nBits=2048)
    print(pol,'target ions',len(names),'valid query fp',len(qf),'queries coverage proxy full example',sum(1 for n in names if n in qf)/len(names))
pickle.dump({'fp':fp},open(f'{G}/library_fp_ecfp4_2048.pkl','wb'),protocol=4)
print('saved',os.path.getsize(f'{G}/library_fp_ecfp4_2048.pkl')/1e6,'MB')