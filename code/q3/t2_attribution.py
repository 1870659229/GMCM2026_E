"""Q3-T2 归因模块：模态级作用程度 + 时间级关键证据（建模报告 §7.2）。

两级归因：

**模态级作用程度** —— 采用**模态消融敏感度**（leave-one-modality-out）。
`§7.2` 原拟"跨模态注意力质量聚合"经实测**被推翻**：注意力按行做 softmax，每行概率和为 1，
故"指向某源模态的注意力质量均值"对任意路径恒等于 1，再按模态归一化必然得到 (1/3, 1/3, 1/3)，
无判别力（Q3 实测：20 条样本的注意力质量全为 0.3333）。改用：
  Δ_m = |ŷ_complete − ŷ_{mask m}|，作用程度 = Δ_m / Σ_j Δ_j
即"整体屏蔽该模态后预测强度的变化量"，因果语义明确、量纲可比。

**时间级关键证据** —— attention rollout × gradient：
  模态内自注意力矩阵逐层连乘（含残差恒等项、行归一化）得 rollout R，
  取列质量 r_j（有效 query 位置对位置 j 的注意力质量）；再对预测目标求 h_{m,j} 的梯度范数 s_j，
  时间级重要度 I_j ∝ r_j·s_j。理由：纯注意力存在"注意力≠解释"的质疑（Jain & Wallace, 2019），
  乘梯度后仅保留对预测敏感的位置。另附"跨模态关注度"（其他模态指向位置 j 的注意力质量），
  作为辅助证据列。

实现说明：torch 的 `TransformerEncoderLayer` 内部自注意力固定 `need_weights=False`，
无法用 forward hook 取权重，故本模块按 MHA 参数（in_proj_weight/bias、num_heads）解析重算。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "q2"))

import config as C  # noqa: E402
from t2_mat import MAT  # noqa: E402


# ---------------------------------------------------------------- 自注意力解析重算
def self_attention_weights(module: nn.MultiheadAttention, x: torch.Tensor,
                           key_padding_mask: torch.Tensor | None) -> torch.Tensor:
    """按 MHA 参数重算 (B,L,L) 头平均自注意力分布。"""
    b, seq_len, _ = x.shape
    heads = int(module.num_heads)
    head_dim = int(module.embed_dim // heads)
    qkv = F.linear(x, module.in_proj_weight, module.in_proj_bias)
    q, k, _ = qkv.chunk(3, dim=-1)
    q = q.reshape(b, seq_len, heads, head_dim).transpose(1, 2)
    k = k.reshape(b, seq_len, heads, head_dim).transpose(1, 2)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
    if key_padding_mask is not None:
        # torch 内部会把 bool 掩码按 src.dtype 规范化为 0/1 浮点，这里还原布尔语义
        pad = key_padding_mask.bool()[:, None, None, :]
        scores = scores.masked_fill(pad, torch.finfo(scores.dtype).min)
    return scores.softmax(dim=-1).mean(dim=1)


def rollout_matrices(attn_list: List[torch.Tensor], identity: bool = True) -> torch.Tensor:
    """注意力 rollout：(A + I) 行归一化后逐层连乘（Abnar & Zuidema, 2020）。

    本方案模态内编码器层数可配置；层数为 1 时退化为单层归一化矩阵，公式自然推广。
    """
    out: torch.Tensor | None = None
    for a in attn_list:
        m = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype) if identity else a
        m = m / m.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        out = m if out is None else out @ m
    if out is None:
        raise ValueError("attn_list 不能为空")
    return out


def normalized_entropy(p: torch.Tensor, eps: float = 1e-9) -> float:
    """归一化熵（0=完全集中，1=完全均匀），用于诊断注意力是否退化。"""
    q = p.clamp(min=eps)
    ent = -(q * q.log()).sum(dim=-1)
    n = p.shape[-1]
    return float((ent / math.log(max(n, 2))).mean().item())


# ---------------------------------------------------------------- 探针
class Attributor:
    """挂在 MAT 上的归因探针：逐样本输出模态级与时间级归因。"""

    def __init__(self, model: MAT) -> None:
        self.model = model
        self.model.eval()
        self._sa_inputs: Dict[str, List[Tuple[torch.Tensor, Any]]] = {
            m: [] for m in C.MODALITIES}
        self._enc_out: Dict[str, List[torch.Tensor]] = {m: [] for m in C.MODALITIES}
        self._handles: List[Any] = []
        for m in C.MODALITIES:
            enc = self.model.encoders[m]
            for layer in enc.enc.layers:
                self._handles.append(layer.self_attn.register_forward_pre_hook(
                    self._pre_hook(m), with_kwargs=True))
            self._handles.append(enc.norm.register_forward_hook(self._out_hook(m)))

    def _pre_hook(self, modality: str):
        def hook(module: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
            self._sa_inputs[modality].append((args[0].detach(), kwargs.get("key_padding_mask")))

        return hook

    def _out_hook(self, modality: str):
        def hook(module: nn.Module, args: Tuple[Any, ...], output: torch.Tensor):
            # 仅记录带梯度的那次前向（消融/推理档在 no_grad 下不进梯度图）
            if output.requires_grad:
                output.retain_grad()
                self._enc_out[modality].append(output)

        return hook

    def close(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def _reset(self) -> None:
        for m in C.MODALITIES:
            self._sa_inputs[m].clear()
            self._enc_out[m].clear()

    # ---------------- 主流程 ----------------
    def explain(self, feats: Dict[str, np.ndarray], masks: Dict[str, np.ndarray],
                target: str = "cls") -> Dict[str, Any]:
        """单样本归因。

        feats/masks: 单样本数组（(L,D) / (L,)）；target: 'cls' 用预测类 logit，'reg' 用回归输出。
        """
        self._reset()
        t_feats = {m: torch.as_tensor(np.asarray(feats[m])[None], dtype=torch.float32)
                   for m in C.MODALITIES}
        t_masks = {m: torch.as_tensor(np.asarray(masks[m])[None], dtype=torch.bool)
                   for m in C.MODALITIES}
        with torch.enable_grad():
            out = self.model(t_feats, t_masks, need_attn=True)
            pred_cls = int(out["cls"].argmax(dim=-1).item())
            score = out["cls"][0, pred_cls] if target == "cls" else out["reg"][0]
            self.model.zero_grad(set_to_none=True)
            score.backward()

        valid = {m: np.asarray(masks[m], dtype=bool) for m in C.MODALITIES}
        base_reg = float(out["reg"].item())
        base_conf = float(torch.softmax(out["cls"], dim=-1)[0, pred_cls].item())
        # 顺序敏感：rollout×gradient 必须在任何 no_grad 前向之前取（依赖梯度图）
        grad_raw, grad_mass = {}, {}
        for m in C.MODALITIES:
            grad_raw[m], grad_mass[m] = self._raw_importance(m, valid[m])
        cross = self._cross_received(out["attn"], valid)
        entropy = {k: normalized_entropy(w[0]) for k, w in out["attn"].items()}

        occ = self._occlusion_sensitivity(t_feats, t_masks, base_reg, valid)
        occ_mass = {m: float(occ[m].sum()) for m in C.MODALITIES}
        return {
            "pred_cls": pred_cls,
            "pred_polarity": C.CLASS_NAMES[pred_cls],
            "pred_score": base_reg,
            "confidence": base_conf,
            "gate": {m: float(out["gate"][0, i].item()) for i, m in enumerate(C.MODALITIES)},
            # 因果层：逐位置遮蔽敏感度（模态作用程度 / 关键证据定位）
            "modality_mass": occ_mass,
            "contribution": _normalize([occ_mass[m] for m in C.MODALITIES]),
            "importance": {m: (occ[m] / occ_mass[m] if occ_mass[m] > 0 else occ[m])
                           for m in C.MODALITIES},
            # 梯度层：rollout × gradient（§7.2 原方法，作为一致性交叉验证）
            "modality_mass_grad": grad_mass,
            "contribution_grad": _normalize([grad_mass[m] for m in C.MODALITIES]),
            "importance_grad": {m: (grad_raw[m] / grad_mass[m] if grad_mass[m] > 0 else grad_raw[m])
                                for m in C.MODALITIES},
            "attn_entropy": entropy,
            "cross_received": cross,
            "valid": valid,
        }

    def _occlusion_sensitivity(self, t_feats: Dict[str, torch.Tensor],
                               t_masks: Dict[str, torch.Tensor], base_reg: float,
                               valid: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """逐位置遮蔽的因果敏感度 Δ_j = |ŷ_complete − ŷ_{mask j}|（仅在有效位置计算）。

        相比梯度法是严格因果量，且单位置遮蔽不构成分布外输入（自然缺失即此形态）；
        模态级作用程度取 Δ 的模态内求和，位置级证据取 Δ 的模态内归一化。
        """
        out = {m: np.zeros(C.MAX_POS, dtype=np.float64) for m in C.MODALITIES}
        with torch.no_grad():
            for m in C.MODALITIES:
                for j in np.where(valid[m])[0]:
                    mk = {k: v.clone() for k, v in t_masks.items()}
                    mk[m][0, int(j)] = False
                    res = self.model(t_feats, mk)
                    out[m][int(j)] = abs(base_reg - float(res["reg"].item()))
        return out

    # ---------------- 子过程 ----------------
    def _cross_received(self, attn: Dict[str, torch.Tensor],
                        valid: Dict[str, np.ndarray]) -> Dict[str, List[float]]:
        """其他模态对模态 m 各位置的平均注意力质量（按模态内有效位置归一化）。"""
        recv: Dict[str, List[float]] = {}
        for m in C.MODALITIES:
            acc = None
            for key, w in attn.items():
                target_m, source_m = key.split("->")
                if source_m != m:
                    continue
                rows = torch.as_tensor(valid[target_m][None], dtype=torch.bool)
                col = w[0] * rows[0].unsqueeze(-1).to(w.dtype)
                col = col.sum(dim=0)
                cnt = rows[0].sum().clamp(min=1).to(w.dtype)
                col = (col / cnt).detach().numpy()
                acc = col if acc is None else acc + col
            col = np.zeros(C.MAX_POS, dtype=np.float64) if acc is None else np.asarray(acc, np.float64)
            col = np.where(valid[m], col, 0.0)
            total = float(col.sum())
            recv[m] = (col / total).tolist() if total > 0 else col.tolist()
        return recv

    def _raw_importance(self, modality: str, valid: np.ndarray) -> Tuple[np.ndarray, float]:
        """未归一化的位置重要度 (L,) 与其总量。

        位置分数 s_j = 列质量_j × ‖∂y/∂h_j‖₂；模态总量 M = Σ_j s_j 即该模态对预测的
        梯度敏感度质量，用作"模态作用程度"（与时间级同源，见模块 docstring）。
        """
        layers = self.model.encoders[modality].enc.layers
        attn_list = [self_attention_weights(layer.self_attn, x, kpm)
                     for layer, (x, kpm) in zip(layers, self._sa_inputs[modality])]
        roll = rollout_matrices(attn_list)                       # (1,L,L)
        q_valid = torch.as_tensor(valid[None], dtype=torch.bool)
        roll = roll * q_valid.unsqueeze(-1).to(roll.dtype)       # 只保留有效 query 行的贡献
        col_mass = roll.sum(dim=1)[0].detach().numpy()           # (L,) 位置 j 收到的注意力质量

        grad = self._enc_out[modality][-1].grad
        sal = np.zeros_like(col_mass) if grad is None else grad[0].norm(dim=-1).detach().numpy()
        score = np.where(valid, col_mass * sal, 0.0)
        return score, float(score.sum())


def _normalize(values: List[float]) -> List[float]:
    """非负向量归一化为分布；全零时回落到均匀分布。"""
    arr = np.asarray(values, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0:
        return [1.0 / len(values)] * len(values)
    return (arr / total).tolist()


# ---------------------------------------------------------------- 便捷入口
def load_trunk(ckpt: Path | None = None, device: str | None = None) -> MAT:
    """加载 Q3 主干权重（缺省 = 对照主干 `mat_q3_noaug.pt`，与 Q3_HANDOFF_GUIDE 口径一致）。

    2026-09-25 口径更正：此前缺省返回 `mat_full.pt`（含缺失增强），导致 t3/t4/t7 的
    解释卡与扰动验证实际用了 Q2 主干；现统一为无缺失增强主干（解释不含对零输入的
    鲁棒性伪迹）。如需 Q2 主干请显式传 `C.FULL_CKPT`。
    """
    dev = torch.device(device or C.DEVICE)
    model = MAT()
    model.load_state_dict(torch.load(ckpt or C.Q3_NOAUG_CKPT, map_location=dev))
    return model.to(dev).eval()


def topk_positions(importance: np.ndarray, valid: np.ndarray, k: int) -> List[int]:
    """在有效位置中取重要度 top-k 的位置索引（按重要度降序）。"""
    idx = np.where(valid)[0]
    if idx.size == 0:
        return []
    order = idx[np.argsort(-importance[idx])]
    return [int(i) for i in order[:k]]


# ---------------------------------------------------------------- 自检
def main() -> int:
    """自检：在附件4 前 3 条上跑归因，校验归一性并输出注意力熵诊断。"""
    import t1_missing as M
    from t0_data import load_a4_aligned

    probe = Attributor(load_trunk())
    items = load_a4_aligned()[:3]
    try:
        for it in items:
            audio = np.asarray(it["audio"], dtype=np.float32)
            vision = np.asarray(it["vision"], dtype=np.float32)
            tb = np.asarray(it["text_bert"], dtype=np.int64)
            masks = {"text": tb[1].astype(bool),
                     "audio": M.signal_mask(audio[None])[0],
                     "vision": M.signal_mask(vision[None])[0]}
            feats = {"text": np.asarray(it["text"], dtype=np.float32), "audio": audio,
                     "vision": vision}
            r = probe.explain(feats, masks)
            print(f"[{it['id']}] pred={r['pred_polarity']} score={r['pred_score']:+.3f} "
                  f"conf={r['confidence']:.3f}")
            print("    门控=%s" % {k: round(v, 3) for k, v in r["gate"].items()})
            print("    作用程度(因果遮蔽)=%s" % {k: round(v, 3) for k, v in
                                                zip(C.MODALITIES, r["contribution"])})
            print("    作用程度(梯度)=%s" % {k: round(v, 3) for k, v in
                                            zip(C.MODALITIES, r["contribution_grad"])})
            print("    遮蔽敏感度质量=%s" % {k: round(v, 4) for k, v in
                                            r["modality_mass"].items()})
            print("    跨模态注意力熵(归一)=%s" % {k: round(v, 3) for k, v in
                                                  r["attn_entropy"].items()})
            for m in C.MODALITIES:
                s = float(r["importance"][m].sum())
                assert abs(s - 1.0) < 1e-6 or not masks[m].any(), f"{m} 重要度未归一"
    finally:
        probe.close()
    print("自检通过：作用程度与位置重要度均归一化。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
