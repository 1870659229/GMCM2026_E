# 待办事项

> 目标：产出赛题第四章（二）要求的支撑材料（本轮不出论文）。
> 每完成一项即勾选，并同步更新 `plan.md` 的现状盘点。

## 已完成（背景）
- [x] Q1 特征提取与时序对齐（汇总表 / 特征文件 / 典型样本验证 / 复现说明）
- [x] Q2 主干 + 32 组消融 + 附件3 推理 + 补充分析
- [x] Q3 归因模块 + 解释卡 + 关键帧 + 留一遮蔽验证
- [x] 云端实验：t7 文本微调、t8 多模态联合微调（6 种子）、t17 四变体（6/12 种子）
- [x] 数据结构探查（t20）与若干负面结论归档（M3S / 模块消融 / Self-MM / DLFR / TTA / 阈值 / LoRA）

## A. 指标锁定
- [x] A1 `code/q2/t18_super_ensemble.py` — 超级集成完成：**Corr 0.6997 / MAE 0.5523**（历史最好），推荐 t14_plus_selfmm
- [x] A2 Q3 归因主干**决定保留**无缺失增强主干（解释稳定性已在 3 种子上验证；切换无指标收益，理由已记录）

## B. 赛题明文要求的分析
- [x] B1 `code/q2/t23_degradation_law.py` — **ΔCorr = a·r^0.759±0.011（R²≈0.997）**；κ=81.6；head 1.50×；t8 敏感度降 14.5×
- [x] B2 `code/q2/t24_error_attribution.py` — 相邻错误 76%、Neutral 瓶颈（F1 0.41）、|y| 相关 −0.432
- [x] B3 `code/q3/t7_word_level_evidence.py` — 词级证据 18/20（映射到原句词）；词典重合率未升（诚实记录：话题词为主）

## C. Q3 可复核性
- [x] C1 `code/q3/t8_explain_stability.py` — 主导模态一致率 **1.000**、top-5 重合率 0.36~0.57（随机基线 0.1 的 3.6~5.7 倍）

## D. 支撑材料打包与验收
- [ ] D1 `code/t25_pack_submission.py` — 按赛题要求打包 ≤50MB 支撑材料
- [ ] D2 身份信息扫描 + 体积核算
- [ ] D3 `6verity` skill — 提交就绪验收 → `reports/VERIFY_REPORT.md`

## E. 可选
- [ ] E1 `code/_archive/q2/t22_corn.py` — CORN 序数回归（本机 CPU；取回：`mv code/_archive/q2/t22_corn.py code/q2/`）
- [ ] E2 unaligned_500 位置输入改造

## F. 代码结构与文档（已完成）
- [x] F1 归档 25 个过程/探索/云端脚本到 `code/_archive/`，清理编译缓存 → `code/` 只留在册 41 个支撑材料脚本
- [x] F2 生成 `reports/CODE_OUTPUTS_MANIFEST.md` — 脚本→运行方式→产物→关键数值 的唯一索引
- [x] F3 同步更新 `CODEBUDDY.md`(=`AGENTS.md`) 目录结构与云端路径说明

## 暂缓（用户指定）
- [ ] 论文正文与 docx（`5writing`）
- [ ] 流程与架构图（`4drawio`）—— 若要出说明书再启用
