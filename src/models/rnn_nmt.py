from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.rnn = nn.GRU(
            emb_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self, src_ids: torch.Tensor, src_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # src_ids: [B, T]
        emb = self.embedding(src_ids)  # [B, T, E]
        lengths = src_mask.sum(dim=1).long()
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.rnn(packed)
        # 显式指定total_length，确保恢复到原始输入长度
        max_len = src_ids.size(1)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            outputs, batch_first=True, total_length=max_len
        )
        # outputs: [B, T, H], hidden: [num_layers, B, H]
        return outputs, hidden


class Attention(nn.Module):
    """支持 dot-product, multiplicative, additive 三种对齐函数"""

    def __init__(self, hidden_size: int, method: str = "dot"):
        super().__init__()
        # 支持 "general" 作为 "multiplicative" 的别名（向后兼容）
        if method == "general":
            method = "multiplicative"
        assert method in {"dot", "multiplicative", "additive"}
        self.method = method
        if method == "multiplicative":
            self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        elif method == "additive":
            self.Wq = nn.Linear(hidden_size, hidden_size, bias=False)
            self.Wk = nn.Linear(hidden_size, hidden_size, bias=False)
            self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(
        self, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # query: [B, H], keys: [B, T, H], mask: [B, T]
        if self.method == "dot":
            scores = torch.bmm(keys, query.unsqueeze(-1)).squeeze(-1)  # [B, T]
        elif self.method == "multiplicative":
            q = self.W(query)  # [B, H]
            scores = torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1)
        else:  # additive
            q = self.Wq(query).unsqueeze(1)  # [B, 1, H]
            k = self.Wk(keys)  # [B, T, H]
            scores = self.v(torch.tanh(q + k)).squeeze(-1)  # [B, T]

        scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)  # [B, T]
        context = torch.bmm(attn.unsqueeze(1), keys).squeeze(1)  # [B, H]
        return context, attn


class DecoderRNNWithAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_size: int,
        hidden_size: int,
        num_layers: int = 2,
        dropout: float = 0.1,
        attn_method: str = "dot",
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_size, padding_idx=0)
        self.rnn = nn.GRU(
            emb_size + hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = Attention(hidden_size, method=attn_method)
        self.fc_out = nn.Linear(hidden_size * 2, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        last_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        标准的 forward 方法，单步解码
        input_ids: [B] - 当前时间步的输入 token IDs
        last_hidden: [L, B, H] - 上一时间步的 hidden state
        encoder_outputs: [B, T_src, H] - 编码器输出
        src_mask: [B, T_src] - 源序列 mask
        
        Returns:
            logits: [B, V] - 当前时间步的 logits
            hidden: [L, B, H] - 新的 hidden state
            attn: [B, T_src] - attention 权重
        """
        return self.forward_step(input_ids, last_hidden, encoder_outputs, src_mask)
    
    def forward_step(
        self,
        input_ids: torch.Tensor,
        last_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # input_ids: [B], last_hidden: [L, B, H]
        emb = self.embedding(input_ids).unsqueeze(1)  # [B, 1, E]
        query = last_hidden[-1]  # [B, H]
        context, attn = self.attn(query, encoder_outputs, src_mask)  # [B, H]
        rnn_input = torch.cat([emb, context.unsqueeze(1)], dim=-1)  # [B, 1, E+H]
        output, hidden = self.rnn(rnn_input, last_hidden)  # output: [B,1,H]
        output = output.squeeze(1)  # [B, H]
        logits = self.fc_out(torch.cat([output, context], dim=-1))  # [B, V]
        return logits, hidden, attn


class RNNAttentionNMT(nn.Module):
    """封装好的 Seq2Seq 模型，便于训练/推理"""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        emb_size: int = 256,
        hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
        attn_method: str = "dot",
    ):
        super().__init__()
        self.encoder = EncoderRNN(
            src_vocab_size, emb_size, hidden_size, num_layers=num_layers, dropout=dropout
        )
        self.decoder = DecoderRNNWithAttention(
            tgt_vocab_size,
            emb_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            attn_method=attn_method,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> torch.Tensor:
        """
        训练阶段：
        - teacher_forcing_ratio=1.0 对应 Teacher Forcing
        - teacher_forcing_ratio=0.0 接近 Free Running
        """
        device = src_ids.device
        B, T_tgt = tgt_ids.size()
        encoder_outputs, hidden = self.encoder(src_ids, src_mask)
        # 第一个输入为 <bos>
        input_ids = tgt_ids[:, 0]  # [B]
        logits_list = []
        for t in range(1, T_tgt):
            logits, hidden, _ = self.decoder.forward_step(
                input_ids, hidden, encoder_outputs, src_mask
            )
            logits_list.append(logits.unsqueeze(1))
            teacher_force = torch.rand(1).item() < teacher_forcing_ratio
            if teacher_force:
                input_ids = tgt_ids[:, t]
            else:
                input_ids = logits.argmax(dim=-1)
        logits_all = torch.cat(logits_list, dim=1)  # [B, T_tgt-1, V]
        return logits_all

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 64,
    ) -> torch.Tensor:
        """贪心解码，返回 [B, T_out]"""
        B = src_ids.size(0)
        encoder_outputs, hidden = self.encoder(src_ids, src_mask)
        input_ids = torch.full((B,), bos_id, dtype=torch.long, device=src_ids.device)
        outputs = [input_ids.unsqueeze(1)]
        for _ in range(max_len):
            logits, hidden, _ = self.decoder.forward_step(
                input_ids, hidden, encoder_outputs, src_mask
            )
            input_ids = logits.argmax(dim=-1)
            outputs.append(input_ids.unsqueeze(1))
        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def beam_search_decode(
        self,
        src_ids: torch.Tensor,
        src_mask: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 64,
        beam_size: int = 4,
    ) -> torch.Tensor:
        """
        非批量化的简单 beam search，为了代码清晰，这里用 for 循环按句子处理。
        返回形状 [B, T_out]
        """
        device = src_ids.device
        B = src_ids.size(0)
        results = []
        for i in range(B):
            sample_src_ids = src_ids[i : i + 1]  # [1, T_max] - batch中的最大长度
            sample_src_mask = src_mask[i : i + 1]  # [1, T_max]
            enc_out, hidden = self.encoder(sample_src_ids, sample_src_mask)  # [1, T_out, H]
            
            # pad_packed_sequence会恢复到原始输入的最大长度
            # 所以enc_out的长度应该等于sample_src_ids的长度
            # 但为了确保mask长度与encoder_outputs长度一致，我们根据实际输出长度重新创建mask
            enc_len = enc_out.size(1)
            
            # 计算实际序列长度（非padding部分）
            actual_len = int(sample_src_mask.sum().item())
            
            # 创建新的mask，长度等于encoder_outputs的长度
            # 前actual_len个位置设为1，其余为0（padding）
            new_mask = torch.zeros((1, enc_len), dtype=sample_src_mask.dtype, device=sample_src_mask.device)
            if actual_len > 0:
                actual_len = min(actual_len, enc_len)  # 确保不超过enc_len
                new_mask[:, :actual_len] = 1.0
            sample_src_mask = new_mask
            
            beams = [
                (0.0, [bos_id], hidden)
            ]  # list of (log_prob, token_ids, hidden_state)
            for _ in range(max_len):
                new_beams = []
                for log_p, seq, h in beams:
                    last_tok = seq[-1]
                    if last_tok == eos_id:
                        new_beams.append((log_p, seq, h))
                        continue
                    inp = torch.tensor(
                        [last_tok], dtype=torch.long, device=device
                    )  # [1]
                    logits, new_h, _ = self.decoder.forward_step(
                        inp, h, enc_out, sample_src_mask
                    )  # [1,V]
                    log_probs = F.log_softmax(logits, dim=-1).squeeze(0)  # [V]
                    topk_logp, topk_idx = torch.topk(log_probs, beam_size)
                    for k in range(beam_size):
                        new_seq = seq + [topk_idx[k].item()]
                        new_beams.append(
                            (log_p + topk_logp[k].item(), new_seq, new_h)
                        )
                # 保留前 beam_size 个
                new_beams.sort(key=lambda x: x[0], reverse=True)
                beams = new_beams[:beam_size]
            best_seq = max(beams, key=lambda x: x[0])[1]
            results.append(torch.tensor(best_seq, dtype=torch.long, device=device))
        max_len_out = max(len(r) for r in results)
        padded = []
        for r in results:
            if len(r) < max_len_out:
                r = torch.cat(
                    [r, r.new_full((max_len_out - len(r),), eos_id)], dim=0
                )
            padded.append(r.unsqueeze(0))
        return torch.cat(padded, dim=0)


