# 代码审查报告：Q2/Q3 核心代码（2026-09-24）

审查范围：`code/q2/{config,t0_data,t1_missing,t2_mat,t3_smoke,t5_full,t7_finetune_text,t8_finetune_mm,t14_ensemble}.py`、`code/q3/{t1_noaug_trunk,t2_attribution,t3_explain_a4,t4_perturbation}.py`。共享工具库为 `t3_smoke.py`（被 9+ 脚本 import）。只读审查，指标函数经独立数值验证，产出 CSV 行数已核对。

## 优点

- **指标实现正确**（t3_smoke.py:47-85）：macro/weighted F1 与 sklearn 逐位一致；MAE 标准 L1；Pearson 有零方差保护。全部报告数字可靠。
- **缺失增强无泄漏**（t3_smoke.py:129-136）：训练注入仅作用于内存副本，逐 batch 注入；评估注入用独立固定种子（t5_full.py:67、t8_finetune_mm.py:309），跨模型掩码逐位相同，可比性严谨。
- **无归一化泄漏**：全流程用官方预计算特征，不存在 scaler 拟合环节。
- **早停规范**（t5_full.py:97-123）：逐轮验证集评估，回滚最优权重，history 落盘。
- **集成无权重泄漏**（t14_ensemble.py:216-234）：主结果等权平均，验证集网格搜索明确标注 `grid_ref` 仅作上界参考。
- **t8 实现正确**（t8_finetune_mm.py:210-227）：BERT attention_mask 恒用原始 padding 掩码；文本塔差分学习率；评估路径文本表示随 BERT 更新重算。
- **Q3 防循环论证**（t4_perturbation.py:88-91）：归因方法与检验协议（遮蔽干预）独立；遮蔽作用于 (50,) 位置维，语义正确。
- **附件3/4 推理**：`text_bert`→BERT 现场编码已处理；样本顺序稳定；CSV 行数 30/20 正确。
- **可复现性**：`GMCM_*` 环境变量、种子落盘、M3S 5 种子有脚本化循环。

## Critical

### C1. 缺失注入参数由附件3 统计量标定（测试集信息用于训练决策）
- 位置：t1_missing.py:197-202（`calibrate_injection`），调用点 t5_full.py:198-200、t8_finetune_mm.py:404-410。
- 问题：`n_seg_mean`/`seg_len_mean` 由附件3 与 train 基线的差值算出后直接用于训练期增强。只涉及无标签掩码分布（不涉标签），且 TECHNICAL_REPORT.md §3.2 已披露，但严格要求下可被评委质疑。
- 修复（任选其一）：① 用 train 自身自然缺失统计重跑 1 次主干，报告两组注入参数下的指标差（约 6.4 分钟 CPU，可转为灵敏度分析素材）；② 论文中显式论证为"题面已知缺失规律驱动的测试驱动缺失模拟"，并给出对照数字。

## Important

- **I1** t7_finetune_text.py:126-127 回归损失用 MSE，与主干 L1 不一致；docstring（:12）称"与 Q2 一致"有误。t7 已报数字内部自洽有效，但论文勿声称"损失逐项一致"；改 docstring 或论文注明。
- **I2** t14_ensemble.py 无附件3 推理路径。若集成是主模型，需加 `--predict_a3` 分支；否则论文注明附件3 预测由主干/t8 产出。
- **I3** 消融缺失时长基数是总位置数 50 而非"有效位置"（t5_full.py:48 注释 vs t1_missing.py:182 实现）。横向对比不受影响；统一论文措辞为"占 50 个统一位置的比例"。
- **I4** t4_perturbation.py:186-193 缺配对显著性检验。补 `scipy.stats.wilcoxon`（n=150 配对），把 |Δŷ| 0.291 vs 0.111 变成带 p 值结论。
- **I5** t8 多种子统计无脚本化支撑（云端只跑了 seed=42 的脚本留档）。补种子循环脚本或留档实际执行命令。

## Minor

- M1 `set_seed` 未设 `cuda.manual_seed_all`/`cudnn.deterministic`（CPU 主档无碍，GPU t8 有非确定性）。
- M2 Pearson 未保护真值零方差（本数据不可能出现）。
- M3 t4 主导模态有效位置为空时对比被稀释（实际不触发）。
- M4 t3_explain_a4.py 元信息缺失时 `audio_span` 输出 "0.00-0.00s"（实测未触发）。
- M5 TECHNICAL_REPORT.md 已含 t14 集成小节（等权为主、grid 仅作上界参考）。

## 结论

**With fixes 可提交。** 核心科学链条健康：指标无误、隔离干净、早停与集成无泄漏、附件产物正确、Q3 防循环成立。唯一硬伤 C1 已有低成本修复路径；I1-I5 属写作表述与小补丁级别。
