import fist_paths as _fp
"""预计算 HMDB 预测嵌入的校准版本（float16 存盘），供检索时直接查表。"""
import pickle, sys
import numpy as np
import torch

sys.path.insert(0, _fp.REPRO_ROOT + '/03_Code')
from train_adapter import BottleneckAdapter

IDX = _fp.ZXF_ROOT + '/NIST20_MSMS_Retrieval_Repro/05_Predicted_Spectra_and_Index/Unified_Vector_Index'
B = _fp.REPRO_ROOT + '/bench'
dev = "cuda"

md = pickle.load(open(f"{IDX}/metadata.pkl", "rb"))
src = np.array([m["source"] for m in md])
hmdb_rows = np.where(src == "hmdb")[0]
print("HMDB 行数:", len(hmdb_rows), flush=True)

emb = np.load(f"{IDX}/embeddings.npy", mmap_mode="r")
adapter = BottleneckAdapter(dim=512, bottleneck_dim=64).to(dev)
adapter.load_state_dict(torch.load(f"{B}/adapter_full_fixed.pt", map_location=dev)); adapter.eval()

out = np.empty((len(hmdb_rows), 512), dtype=np.float16)
CH = 32768
for s0 in range(0, len(hmdb_rows), CH):
    rows = hmdb_rows[s0:s0 + CH]
    X = np.asarray(emb[rows], dtype=np.float32)
    X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    with torch.no_grad():
        Y = adapter(torch.from_numpy(X).to(dev)).cpu().numpy().astype(np.float32)
    Y /= (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-8)
    out[s0:s0 + len(rows)] = Y.astype(np.float16)
    if (s0 // CH) % 8 == 0:
        print("  ", s0 + len(rows), flush=True)

np.save(f"{B}/hmdb_E_cal.npy", out)
np.save(f"{B}/hmdb_rows.npy", hmdb_rows)
print("saved", out.shape, out.dtype, flush=True)
