import fist_paths as _fp
"""量化评估 S5/S6 图所示结论：轮廓系数、跨 CE 一致性、1-NN 判别准确率。"""
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

D5 = np.load(_fp.ZXF_ROOT + '/figs/s56_dense.npz')
D6 = np.load(_fp.ZXF_ROOT + '/figs/s6_iso.npz')


def ce_bin(c):
    return 0 if c < 20 else (1 if c < 40 else (2 if c < 60 else 3))


def metrics(binX, embX, labels, ces, name):
    lab = np.asarray(labels)
    cb = np.array([ce_bin(float(c)) for c in ces])
    out = {}
    for tag, X in (("binned", binX), ("FiST", embX)):
        Xn = normalize(X.astype(np.float64))
        S = Xn @ Xn.T
        np.fill_diagonal(S, np.nan)
        same = lab[:, None] == lab[None, :]
        cross_ce = cb[:, None] != cb[None, :]
        m_same_cross = np.nanmean(S[same & cross_ce])
        m_diff = np.nanmean(S[(~same)])
        sil = silhouette_score(Xn, lab, metric="cosine")
        # 1-NN 留一
        Sm = np.nan_to_num(S, nan=-2)
        nn = Sm.argmax(1)
        acc = float((lab[nn] == lab).mean())
        out[tag] = dict(cross_ce_same=m_same_cross, diff=m_diff, margin=m_same_cross - m_diff,
                        sil=sil, acc1nn=acc)
    print(f"== {name} ==")
    for tag, v in out.items():
        print(f"  {tag:6s} 同化合物跨CE余弦 {v['cross_ce_same']:.3f} | 异化合物 {v['diff']:.3f} "
              f"| 间距 {v['margin']:.3f} | 轮廓 {v['sil']:.3f} | 1-NN {v['acc1nn']*100:.1f}%")
    return out


m5 = metrics(D5["b5"], D5["e5"], D5["l5"], D5["c5"], "S5 碰撞能量不变性（8 化合物 / 653 谱）")
m6 = metrics(D6["b6"], D6["e6"], D6["l6"], D6["c6"], "S6 异构体区分（4 异构体 / 179 谱）")
