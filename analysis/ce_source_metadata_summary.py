import fist_paths as _fp
import json, numpy as np, pandas as pd, collections, re
B=_fp.REPRO_ROOT + '/bench'; MB=_fp.ZXF_ROOT + '/realms_test/massbank'
r=json.load(open(f'{B}/gnps_rows.json'))
print('GNPS fields with ce/instrument?', any('ce' in x.lower() or 'collision' in x.lower() for x in r[0]), any('instrument' in x.lower() for x in r[0]))
mb=json.load(open(f'{MB}/massbank_parsed3.json'))
print('MB n',len(mb),'ce nonempty',sum(bool(x.get('ce')) for x in mb),'mode counts',collections.Counter(x.get('mode') for x in mb))
vals=[]; missing=0
for x in mb:
 s=str(x.get('ce','') or '')
 try: v=float(''.join(ch for ch in s.split('(')[0] if ch.isdigit() or ch=='.')); vals.append(v)
 except: missing+=1
print('MB ce parseable',len(vals),'missing',missing,'range',min(vals),max(vals),'median',np.median(vals))
# by mode missing
for mode in set(x.get('mode') for x in mb):
 sub=[x for x in mb if x.get('mode')==mode]; miss=sum(1 for x in sub if not str(x.get('ce') or '') or not any(ch.isdigit() for ch in str(x.get('ce')))); print(mode,len(sub),'ce missing',miss)
# NIST training missing count from labels
lab=pd.read_csv(_fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/02_Processed_Data/labels_with_split.tsv',sep='\t',usecols=['split','collision_energy','instrument']); tr=lab[lab.split=='train']; print('NIST train ce missing',tr.collision_energy.isna().sum(),'n',len(tr),'instr',tr.instrument.value_counts().to_dict())
# ce sweep summary means by pol from file
ce=json.load(open(_fp.ZXF_ROOT + '/realms_test/gastric/ce_sweep.json'))
for p in ('POS','NEG'):
 print(p)
 for val in sorted(set(x['gnps_ce'] for x in ce if x['pol']==p)):
  xs=[x['R@1'] for x in ce if x['pol']==p and x['gnps_ce']==val]; print(' ',val,round(100*np.mean(xs),2))