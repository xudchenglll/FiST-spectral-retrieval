import fist_paths as _fp
import pickle,json,numpy as np,pandas as pd,collections,os
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
G=_fp.ZXF_ROOT + '/realms_test/gastric'
d=pickle.load(open(G+'/gastric_parsed.pkl','rb')); cache=json.load(open(G+'/panel_structure_cache.json',encoding='utf-8'))
names={'POS':d['n_pos'],'NEG':d['n_neg']}; z=np.load(G+'/migration_perquery.npz')
agg=collections.defaultdict(lambda:{'n':0,'covered':0,'top1':0,'nc':0,'nwrong_sum':0,'pol':set(),'ions':set()})
for pol in ('POS','NEG'):
 top=z[f'NIST20+GNPS+MB|{pol}__top1'].astype(bool); ncor=z[f'NIST20+GNPS+MB|{pol}__ncor']; nc=z[f'NIST20+GNPS+MB|{pol}__nc']
 tgt=np.concatenate([np.load(G+f'/emb_{pol}_{c}.npz',allow_pickle=True)['tgt'] for c in ('GSE','AGS','HGC')]); assert len(tgt)==len(top)
 for i in range(len(tgt)):
  nm=names[pol][int(tgt[i])]; a=agg[nm]; a['n']+=1; a['pol'].add(pol); a['ions'].add((pol,int(tgt[i])))
  if ncor[i]>0:
   a['covered']+=1; a['top1']+=int(top[i]); a['nc']+=int(nc[i]); a['nwrong_sum']+=int(nc[i])-int(ncor[i])
from rdkit.Chem import rdMolDescriptors
rows=[]
for nm,a in agg.items():
 s=cache.get(nm,{}).get('smi'); mol=Chem.MolFromSmiles(s) if s else None
 formula=rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ''
 rows.append({'compound':nm,'formula':formula,'has_POS':'POS' in a['pol'],'has_NEG':'NEG' in a['pol'],'n_queries':a['n'],'n_covered':a['covered'],'conditional_top1':round(a['top1']/a['covered'],4) if a['covered'] else None,'mean_wrong_candidates_covered':round(a['nwrong_sum']/a['covered'],1) if a['covered'] else None,'n_target_ions':len(a['ions'])})
df=pd.DataFrame(rows); fc=df[df.formula!=''].formula.value_counts(); df['same_formula_compounds_in_panel']=df.formula.map(lambda x:int(fc.get(x,0))); df['both_pol']=df.has_POS&df.has_NEG
score=(df.both_pol.astype(int)*3)+(df.n_queries>=500)*2+(df.conditional_top1<0.58).astype(int)*2+(df.same_formula_compounds_in_panel>=2).astype(int)*2+(df.mean_wrong_candidates_covered>=100).astype(int)
df['priority_score']=score
short=df.sort_values(['priority_score','n_queries'],ascending=[False,False]).head(100).copy(); short.insert(0,'rank',range(1,len(short)+1))
def rationale(r):
 x=[]
 if r.both_pol: x.append('both POS/NEG')
 if r.n_queries>=500: x.append('frequent queries')
 if pd.notna(r.conditional_top1) and r.conditional_top1<0.58: x.append('conditional top1<58%')
 if r.same_formula_compounds_in_panel>=2: x.append('same-formula isomers in panel')
 if r.mean_wrong_candidates_covered>=100: x.append('crowded window ≥100 wrong')
 return '; '.join(x)
short['rationale']=short.apply(rationale,axis=1)
out=_fp.ZXF_ROOT + '/标准品验证候选_前100.csv'; short.to_csv(out,index=False,encoding='utf-8-sig')
print('wrote',out,'n',len(short)); print(short.head(20)[['rank','compound','has_POS','has_NEG','n_queries','conditional_top1','mean_wrong_candidates_covered','same_formula_compounds_in_panel','priority_score']].to_string(index=False)); print('both',int(short.both_pol.sum()),'isomers',int((short.same_formula_compounds_in_panel>=2).sum()))