# Analysis script index

One-line purpose of each script in `analysis/` (from the script docstring). All scripts resolve data roots from environment variables through `fist_paths.py`; see the repository README for the variables.

| Script | Purpose |
|---|---|
| `A_bench_baseline.py` | 以 bench 嵌入为统一口径，重算「仅 NIST20」基线（胃癌全量查询）。 |
| `B_nist_3src.py` | B：NIST20 测试集在三源实验库（NIST20+GNPS+MassBank）上的评估。 |
| `E1_modcos_merged.py` | E1：ModCos 在合并库（NIST20+GNPS）上的胃癌检索（含真实峰表）。 |
| `E2_attribution_2x2.py` | 2x2 归因：FiST vs Modified Cosine × 三种库配置（同一批 300/系查询，±10 ppm 窗内全部候选）。 |
| `binned_all.py` | 按原文数据量口径重算分箱余弦：每个化合物的预测谱 vs 其全部实验谱。 |
| `binned_full.py` | 全量重算原始谱图层面的 0.1 Da 分箱余弦分布（与原文同口径）。 |
| `bladder_eval.py` | 膀胱癌：FiST vs ModCos 一致性（复用已细化谱）。 |
| `calib_5k.py` | 按原文数据量（约 5,000 对）重算校准前后的配对余弦分布。 |
| `coverage_curve.py` | C：覆盖率–精度曲线（逐步加入 GNPS，观察胃癌 R@1 与面板覆盖率）。 |
| `coverage_three3.py` | B1（最终口径）：以"±10 ppm 中性质量窗口内存在正确化合物条目"定义覆盖率。 |
| `defense_batch1.py` | 第一批防守实验：质量窗随机对照、质量容差敏感性、峰数分层、bootstrap CI。 |
| `encode_massbank.py` | 编码 MassBank 实验谱。 |
| `encode_mona.py` | 编码 MoNA：1.36M 条 MS2 用 FiST 编码。 |
| `eval_massbank.py` | 合并库（NIST20 + GNPS + MassBank）上的胃癌与 NIST20 测试集评估。 |
| `eval_s5_s6_quality.py` | 量化评估 S5/S6 图所示结论：轮廓系数、跨 CE 一致性、1-NN 判别准确率。 |
| `eval_with_mona.py` | 加入 MoNA 后的检索评估：胃癌（POS/NEG）与 NIST20 测试集（逐源候选搜索，避开整体拼接的内存峰值）。 |
| `gastric_confound.py` | 检查三细胞系的信号强度是否系统性不同（混杂检验）。 |
| `gastric_coverage.py` | 胃癌面板在统一索引中的覆盖率：实验库 vs 完整索引。 |
| `gastric_eval.py` | 胃癌三细胞系：FiST 编码 + 统一索引检索，按面板真值评价。 |
| `gastric_fist_sub.py` | 在 ModCos 使用的同一 3,000 条子集上评估 FiST（真实库，公平对比）。 |
| `gastric_gaps.py` | 更细致地找样本边界：扫描间隔分布 + 最大间隔的位置。 |
| `gastric_gnps_layer.py` | 决断性实验：NIST20 实验谱 + GNPS 实验谱 组成的实验层库，重跑胃癌检索。 |
| `gastric_gnps_pred.py` | 胃癌：在 NIST20+GNPS 实验层之上再叠加校准预测谱（是否引入预校准预测谱的对照）。 |
| `gastric_modcos.py` | 胃癌传统基线：Modified Cosine（实验库）vs FiST，同一批查询子集。 |
| `gastric_parse.py` | 胃癌：解析 MS2 → 匹配面板靶标 → 保存可用谱（整文件口径）。 |
| `gastric_segments.py` | 分析胃癌 MS2 的 RT 结构，找出 bk / Cell 分段（按 RT 空档切分）。 |
| `gnps_coverage.py` | GNPS 能带来多少实验谱覆盖增量（相对 NIST20 训练集与 HMDB）。 |
| `gnps_encode_all.py` | 编码 GNPS 实验谱（作为实验层加入索引）。 |
| `gnps_eval.py` | 外部验证：GNPS MassBank/LIBRARY（独立实验谱库）在统一索引上的检索精度。 |
| `gnps_eval2.py` | 外部验证：GNPS 公共实验谱库（ALL_GNPS.mgf）在统一索引上的检索精度。 |
| `gnps_eval3.py` | GNPS 外部验证评估（用预计算的校准嵌入，快速查表）。 |
| `gnps_eval4.py` | 细化：只在“正确条目确实存在于库中”的子集上评估。 |
| `gnps_hmdb_only.py` | 仅计算 GNPS 查询集在 NIST20+MassBank+HMDB 库上的 R@1（单独进程，降低峰值内存）。 |
| `gnps_r1_cfg.py` | GNPS 查询集（库中不含 GNPS）在 NIST20 与 +MassBank 两配置下的 R@1。 |
| `mb_final.py` | MassBank 最终解析（MS2 + ExactMass）并编码。 |
| `migration_stats.py` | 瓶颈迁移分析 1：查询级覆盖 + 兑现率 + 候选密度（干扰）曲线。 |
| `mmd_5k.py` | 在 5,000 对样本上计算校准后的跨域 MMD²（留出化合物口径）。 |
| `mona_cov.py` | MoNA 对胃癌面板与 NIST20 测试集的覆盖增量。 |
| `mona_overlap.py` | MoNA 与现有实验层的重叠与增量。 |
| `nist_hmdb.py` | 补一个点：NIST20 + HMDB 校准预测谱（不含 GNPS）的胃癌 R@1 与面板覆盖。 |
| `ovar_bladder_eval.py` | 卵巢癌 + 膀胱癌：无真值场景下的覆盖率与方法一致性对比（FiST vs ModCos）。 |
| `ovarian_AC.py` | 卵巢癌：A（仅实验库）vs C（+校准预测谱）覆盖率与 Top-1。 |
| `ovarian_stats.py` |  |
| `parse_mona.py` | 解析 MoNA Experimental MSP（10.7 GB），筛选 MS2 记录并保存为压缩数组。 |
| `plot_final_s56.py` | 最终版 S5/S6：与原图同版式，面板标题含 FiST，点数尽量多。 |
| `plot_s1_s2_style.py` | 按论文原图风格重绘 S1（余弦分布）与 S2（校准前后）。 |
| `plot_s1_s2_win.py` | Windows 端：按论文原图风格绘制 S1/S2。 |
| `precompute_cal.py` | 预计算 HMDB 预测嵌入的校准版本（float16 存盘），供检索时直接查表。 |
| `real_encode.py` | 真实 LC-MS/MS 数据（4 组膀胱癌细胞系）在统一索引上的可注释性评估。 |
| `real_eval_refined2.py` | 细化前体版评测（排序质量 + 二分查找候选，向量化，避免大矩阵）。 |
| `real_final2.py` | 真实数据最终实验：A(实验库) / B(实验+未校准预测) / C(实验+校准预测) + Modified Cosine + McNemar。 |
| `real_mc.py` | 补充：Modified Cosine 基线（对真实库）与 B/C 配对比较。 |
| `realms_stats.py` | 统计 4 组真实 LC-MS/MS 数据的 MS2 谱质量。 |
| `recompute_gap.py` | 在修正 precursor 缺陷后，重算域差距：MMD、配对余弦、Adapter 效果。 |
| `refine_precursor.py` | 用 MS1 精确质量细化 MS2 的整数前体。 |
| `reproduce_s5_s6.py` | 复现补充图 S5/S6（标题改为 FiST）。 |
| `retrieval_calib_test.py` | 在正确嵌入上重训 Adapter，检验"校准是否提升留出化合物的检索"。 |
| `table2_5k.py` | 按原文数据量（5,000 对）重算表 2：MMD、配对余弦、质量匹配对照。 |
| `taskA_mb3.py` | 任务A：胃癌三源库（NIST20+GNPS+MassBank3）重跑，统一 MassBank 编码版本。 |
| `taskB_ce_sweep.py` | 任务B：GNPS 在不同碰撞能量（20/35/50）下重编码，评估胃癌检索。 |
| `three_method.py` | 膀胱 + 卵巢：三方法（FiST / ModCos / BinnedCos）在真实数据上的对比（无真值代理指标）。 |
| `top1_cos_dist.py` | 胃癌查询在四种库配置下的 Top-1 余弦分布（20k 子集）。 |
| `top1_cos_pred.py` | 单独计算 +predicted 配置下的 Top-1 余弦（降低峰值内存）。 |
| `train_eval_2k.py` | 用 2,000 个 train 化合物训练 Adapter，在 300 个 test 化合物上无泄漏评测。 |
| `train_eval_full.py` | 全量复刻：21k train 化合物训练 Adapter，在 27,003 条 test 查询上评测。 |
| `why_calib_no_gain.py` | 诊断：校准在真实数据上为何没有增益。 |
| `gastric_crowding_relative.py` | Controlled crowding: all covered gastric queries; fix correct entries, retain a random fraction of wrong candidates (exact expected Top-1). |
| `gastric_crowding_subsampling.py` | Controlled crowding: fixed high-crowd cohort with at least 200 wrong candidates, D=10-200 absolute distractor count. |
| `gastric_baseline_crowding.py` | Same controlled crowding for FiST and Modified Cosine on a random 500/cell-line sample. |
| `gastric_structural_distractors_fist.py` | ECFP4 Tanimoto-stratified distractors: random10 vs 10 most/least structurally similar wrong candidates. |
| `build_library_fp.py` | Build Morgan ECFP4 fingerprints for the experimental library compounds (input for the structural-distractor analysis). |
| `gastric_cluster_bootstrap.py` | Target-compound cluster bootstrap for expansion/MoNA R@1, coverage and conditional hit rate. |
| `gastric_cluster_bootstrap_cellstrat.py` | Cell-line-stratified compound-cluster bootstrap sensitivity analysis. |
| `mona_mechanism_counts.py` | MoNA candidate-count and coverage shift by polarity. |
| `mona_mechanism_official_top1.py` | Per-query post-MoNA Top-1 recomputation used for the rescue/crowding decomposition. |
| `rerank_v2_nestedcv.py` | PubChem re-ranking with compound-grouped 5-fold tuning (fixes test-set weight selection). |
| `rerank_v2_tanimoto_oof.py` | Top-1 Tanimoto under the nested-CV re-ranking weights. |
| `nist20_instrument_ce_analysis.py` | NIST20 test instrument/true-CE stratification and opposite-instrument library analysis. |
| `ce_source_metadata_summary.py` | CE/instrument metadata coverage and GNPS CE-sweep summary by polarity. |
| `make_standards_shortlist.py` | Prioritized standards-validation candidate shortlist from existing gastric target statistics. |
| `gastric_pred_decomp.py` | Per-query NIST20-only vs NIST20+HMDB-predicted decomposition: newly rescued coverage, conditional-hit change and Top-1 gains/losses. |
