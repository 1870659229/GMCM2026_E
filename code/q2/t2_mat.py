"""Q2-T2：MAT（缺失感知跨模态 Transformer）模型定义。Q3 复用同一主干 + 归因。

四个组件（对应建模报告 §6.3）：
  1. 模态编码器：逐模态 Linear 投影 + 位置编码 + TransformerEncoder 自注意力
  2. 缺失感知注入：缺失位置替换为可学习"缺失嵌入"（mask-as-input），而非仅做注意力屏蔽
  3. 跨模态融合：MulT 风格 6 路定向 cross-attention（每目标模态顺序聚合另两模态）
     + 动态模态门控（门控由各模态实测可用率驱动，缺失越多权重越低）
  4. 多任务头：回归（L1）+ 分类（CE）
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402


def safe_key_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    """(B,T) bool（True=有效）→ key_padding_mask（True=屏蔽）。

    若某样本该模态全位置无效（完全缺失），则该样本行不屏蔽（改由缺失嵌入表达），
    避免 softmax 在全 -inf 上产生 NaN。
    """
    pad = ~valid.bool()
    all_pad = pad.all(dim=1, keepdim=True)
    return pad & ~all_pad


class ModalityEncoder(nn.Module):
    """单模态编码器：投影 + 位置编码 + 缺失嵌入 + 自注意力。

    use_miss_embed=False 时退化为"缺失仅做注意力屏蔽"的朴素结构（模块级消融 G0 用），
    此时不注册 miss 参数。use_miss_embed=True 时前向与原始实现逐位等价。
    """

    def __init__(self, d_in: int, d_model: int, n_heads: int, n_layers: int, dropout: float,
                 use_miss_embed: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.zeros(1, C.MAX_POS, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.miss = nn.Parameter(torch.zeros(1, 1, d_model)) if use_miss_embed else None
        if self.miss is not None:
            nn.init.normal_(self.miss, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, feat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        v = valid.unsqueeze(-1).to(feat.dtype)
        x = self.proj(feat) * v + self.pos
        if self.miss is not None:
            x = x + self.miss * (1.0 - v)
        x = self.enc(x, src_key_padding_mask=safe_key_padding_mask(valid))
        x = x * v
        if self.miss is not None:
            x = x + self.miss * (1.0 - v)   # 缺失位置编码后仍保留"缺失"标识
        return self.norm(x)


class CrossAttn(nn.Module):
    """定向跨模态注意力：query 来自目标模态，key/value 来自源模态。"""

    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(2 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_valid: torch.Tensor,
                need_weights: bool = False) -> Tuple[torch.Tensor, Any]:
        out, w = self.attn(q, kv, kv, key_padding_mask=safe_key_padding_mask(kv_valid),
                           need_weights=need_weights, average_attn_weights=True)
        x = self.norm1(q + self.drop(out))
        x = self.norm2(x + self.ff(x))
        return x, w


class MAT(nn.Module):
    """缺失感知跨模态 Transformer（Q2 主干，Q3 复用 + need_attn 取归因权重）。"""

    def __init__(self, d_model: int = C.D_MODEL, n_heads: int = C.N_HEADS,
                 n_layers: int = C.N_ENCODER_LAYERS, dropout: float = C.DROPOUT,
                 gate_mode: str = "learned", use_miss_embed: bool = True) -> None:
        super().__init__()
        self.gate_mode = gate_mode
        d_in = {"text": C.D_TEXT, "audio": C.D_AUDIO, "vision": C.D_VISION}
        self.encoders = nn.ModuleDict({
            m: ModalityEncoder(d_in[m], d_model, n_heads, n_layers, dropout,
                               use_miss_embed=use_miss_embed) for m in C.MODALITIES
        })
        self.cross = nn.ModuleDict({
            f"{t}->{s}": CrossAttn(d_model, n_heads, dropout)
            for t in C.MODALITIES for s in C.MODALITIES if t != s
        })
        self.gate_w = nn.Parameter(torch.ones(len(C.MODALITIES)))
        self.gate_b = nn.Parameter(torch.zeros(len(C.MODALITIES)))
        self.miss_pool = nn.Parameter(torch.zeros(len(C.MODALITIES), d_model))
        nn.init.normal_(self.miss_pool, std=0.02)
        self.reg = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, 1))
        self.cls = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model, C.N_CLASSES))

    def forward(self, feats: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor],
                need_attn: bool = False) -> Dict[str, Any]:
        h = {m: self.encoders[m](feats[m], masks[m]) for m in C.MODALITIES}

        h2: Dict[str, torch.Tensor] = {}
        attn: Dict[str, torch.Tensor] = {}
        for t in C.MODALITIES:
            x = h[t]
            for s in C.MODALITIES:
                if s == t:
                    continue
                x, w = self.cross[f"{t}->{s}"](x, h[s], masks[s], need_weights=need_attn)
                if need_attn:
                    attn[f"{t}->{s}"] = w.detach()
            h2[t] = x

        pooled = []
        valid_rate = []
        for i, m in enumerate(C.MODALITIES):
            v = masks[m].unsqueeze(-1).to(h2[m].dtype)
            cnt = v.sum(dim=1).clamp(min=1.0)
            p = (h2[m] * v).sum(dim=1) / cnt
            no_valid = (masks[m].sum(dim=1) == 0).unsqueeze(-1)
            p = torch.where(no_valid, self.miss_pool[i].unsqueeze(0).expand_as(p), p)
            pooled.append(p)
            valid_rate.append(masks[m].to(h2[m].dtype).mean(dim=1))

        pooled_t = torch.stack(pooled, dim=1)                     # (B,3,D)
        vr = torch.stack(valid_rate, dim=1)                       # (B,3) 可用率
        if self.gate_mode == "learned":
            g = torch.sigmoid(self.gate_w * vr + self.gate_b)     # 可用率越高门控越大
            g_norm = g / g.sum(dim=1, keepdim=True).clamp(min=1e-6)
        else:
            # "uniform"：固定等权，作为"无动态门控"的模块级消融控制组
            g_norm = torch.full_like(vr, 1.0 / len(C.MODALITIES))
        fused = (pooled_t * g_norm.unsqueeze(-1)).sum(dim=1)      # (B,D)

        out: Dict[str, Any] = {
            "reg": self.reg(fused).squeeze(-1),
            "cls": self.cls(fused),
            "gate": g_norm,
            "pooled": pooled_t,
        }
        if need_attn:
            out["attn"] = attn
        return out


def count_params(model: nn.Module) -> int:
    """可训练参数量。"""
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))