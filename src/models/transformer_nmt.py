from __future__ import annotations

from typing import Optional

import math
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """简单 RMSNorm 实现，用于和 LayerNorm 做对比实验"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim]
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        x = x / rms
        return x * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    """Transformer 经典正余弦绝对位置编码"""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        T = x.size(1)
        return x + self.pe[:, :T]


class LearnableRelativePosEncoding(nn.Module):
    """
    非严格意义的“相对位置”编码：这里用一个可学习表 lookup，按距离 clip，
    主要用于做架构消融实验，而不追求完全复现论文细节。
    """

    def __init__(self, d_model: int, max_relative: int = 16):
        super().__init__()
        self.max_relative = max_relative
        self.rel_emb = nn.Embedding(2 * max_relative + 1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.size()
        device = x.device
        pos = torch.arange(T, device=device)
        rel = pos[None, :] - pos[:, None]  # [T, T]
        rel = rel.clamp(-self.max_relative, self.max_relative) + self.max_relative
        rel_vec = self.rel_emb(rel)  # [T, T, D]
        # 简化：只加对角线（即每个位置自己的偏置），用于对比实验
        diag = torch.diagonal(rel_vec, dim1=0, dim2=1).transpose(0, 1)  # [T, D]
        return x + diag.unsqueeze(0)


class TransformerNMT(nn.Module):
    """
    使用 PyTorch 自带 nn.Transformer 的 Encoder-Decoder NMT 模型。
    通过参数控制：
    - 位置编码：absolute (Sinusoidal) / relative (简化实现) / none
    - 归一化：LayerNorm / RMSNorm
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        pos_encoding: str = "absolute",  # absolute / relative / none
        norm_type: str = "layernorm",  # layernorm / rmsnorm
        pad_id: int = 0,
    ):
        super().__init__()
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding_type = pos_encoding
        self.pad_id = pad_id

        if pos_encoding == "absolute":
            self.pos_encoder = SinusoidalPositionalEncoding(d_model)
            self.pos_decoder = SinusoidalPositionalEncoding(d_model)
        elif pos_encoding == "relative":
            self.pos_encoder = LearnableRelativePosEncoding(d_model)
            self.pos_decoder = LearnableRelativePosEncoding(d_model)
        else:
            self.pos_encoder = nn.Identity()
            self.pos_decoder = nn.Identity()

        if norm_type == "layernorm":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            encoder_norm = nn.LayerNorm(d_model)
            decoder_norm = nn.LayerNorm(d_model)
        else:
            # 使用 LayerNorm 的层结构，但在最外层用 RMSNorm
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            encoder_norm = RMSNorm(d_model)
            decoder_norm = RMSNorm(d_model)

        self.encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm)
        self.output_proj = nn.Linear(d_model, tgt_vocab_size)

    def make_src_key_padding_mask(self, src_ids: torch.Tensor) -> torch.Tensor:
        # True 表示需要 mask
        return src_ids.eq(self.pad_id)

    def make_tgt_key_padding_mask(self, tgt_ids: torch.Tensor) -> torch.Tensor:
        return tgt_ids.eq(self.pad_id)

    def make_subsequent_mask(self, size: int, device: torch.device) -> torch.Tensor:
        # [T, T]，True 表示 mask
        mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
        return mask

    def forward(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        训练阶段：tgt_ids 已经带有 <bos> 开头，丢掉最后一个 token 作为输入。
        返回 logits: [B, T_tgt-1, V]
        """
        device = src_ids.device
        src_emb = self.src_embed(src_ids)  # [B, T_src, D]
        tgt_inp = tgt_ids[:, :-1]
        tgt_out = tgt_ids[:, 1:]
        tgt_emb = self.tgt_embed(tgt_inp)  # [B, T_tgt-1, D]

        src_emb = self.pos_encoder(src_emb)
        tgt_emb = self.pos_decoder(tgt_emb)

        src_key_padding_mask = self.make_src_key_padding_mask(src_ids)  # [B, T_src]
        tgt_key_padding_mask = self.make_tgt_key_padding_mask(tgt_inp)  # [B, T_tgt-1]
        tgt_mask = self.make_subsequent_mask(tgt_inp.size(1), device=device)  # [T,T]

        memory = self.encoder(
            src_emb, src_key_padding_mask=src_key_padding_mask
        )  # [B, T_src, D]
        output = self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )  # [B, T_tgt-1, D]
        logits = self.output_proj(output)  # [B, T_tgt-1, V]
        return logits, tgt_out

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 64,
    ) -> torch.Tensor:
        device = src_ids.device
        src_emb = self.src_embed(src_ids)
        src_emb = self.pos_encoder(src_emb)
        src_key_padding_mask = self.make_src_key_padding_mask(src_ids)
        memory = self.encoder(
            src_emb, src_key_padding_mask=src_key_padding_mask
        )  # [B,T,D]

        B = src_ids.size(0)
        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_emb = self.tgt_embed(ys)
            tgt_emb = self.pos_decoder(tgt_emb)
            tgt_mask = self.make_subsequent_mask(ys.size(1), device=device)
            tgt_key_padding_mask = self.make_tgt_key_padding_mask(ys)
            output = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            logits = self.output_proj(output[:, -1])  # [B, V]
            next_token = logits.argmax(dim=-1)  # [B]
            ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
            finished = finished | next_token.eq(eos_id)
            if finished.all():
                break
        return ys


