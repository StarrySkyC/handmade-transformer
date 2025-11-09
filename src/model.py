import torch
import torch.nn as nn
import torch.nn.functional as F
from utils import generate_positional_encoding, create_future_mask

class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention"""
    def forward(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
        
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights

class MultiHeadAttention(nn.Module):
    """Multi-Head Attention"""
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model必须能被n_heads整除"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        
        self.attention = ScaledDotProductAttention()

    def forward(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = Q.size(0)
        
        Q_proj = self.W_Q(Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K_proj = self.W_K(K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V_proj = self.W_V(V).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        if mask is not None:
            assert mask.dim() == 4, f"Mask必须是4D，当前形状{mask.shape}"
        
        attn_output, attn_weights = self.attention(Q_proj, K_proj, V_proj, mask)
        
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, -1, self.d_model)
        output = self.W_O(attn_output)
        
        return output, attn_weights

class PositionWiseFFN(nn.Module):
    """Position-Wise Feed-Forward Network"""
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.relu(self.fc1(x))))

class EncoderLayer(nn.Module):
    """Encoder Block"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, use_residual: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.use_residual = use_residual

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        if mask is not None:
            src_len = x.size(1)
            expanded_mask = mask.expand(-1, -1, src_len, -1)
        else:
            expanded_mask = None
        
        attn_output, _ = self.self_attn(x, x, x, expanded_mask)
        if self.use_residual:
            x = x + self.dropout1(attn_output)
        else:
            x = self.dropout1(attn_output)
        x = self.norm1(x)
        
        ffn_output = self.ffn(x)
        if self.use_residual:
            x = x + self.dropout2(ffn_output)
        else:
            x = self.dropout2(ffn_output)
        x = self.norm2(x)
        
        return x

class DecoderLayer(nn.Module):
    """Decoder Block"""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1, use_residual: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.masked_self_attn = MultiHeadAttention(d_model, n_heads)
        self.enc_dec_attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = PositionWiseFFN(d_model, d_ff, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.use_residual = use_residual
    
    def forward(
        self, x: torch.Tensor, enc_output: torch.Tensor, tgt_mask: torch.Tensor = None, src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        tgt_len = x.size(1)
        src_len = enc_output.size(1)
        
        # 1. Masked Self-Attention
        attn1, _ = self.masked_self_attn(x, x, x, tgt_mask)
        if self.use_residual:
            x = x + self.dropout1(attn1)
        else:
            x = self.dropout1(attn1)
        x = self.norm1(x)
        
        # 2. Encoder-Decoder Attention
        if src_mask is not None:
            expanded_src_mask = src_mask.expand(-1, -1, tgt_len, -1)
        else:
            expanded_src_mask = None
        
        attn2, _ = self.enc_dec_attn(x, enc_output, enc_output, expanded_src_mask)
        if self.use_residual:
            x = x + self.dropout2(attn2)
        else:
            x = self.dropout2(attn2)
        x = self.norm2(x)
        
        # 3. FFN
        ffn_output = self.ffn(x)
        if self.use_residual:
            x = x + self.dropout3(ffn_output)
        else:
            x = self.dropout3(ffn_output)
        x = self.norm3(x)
        
        return x

class Transformer(nn.Module):
    """完整Transformer"""
    def __init__(
        self, src_vocab_size: int, tgt_vocab_size: int, d_model: int = 256,
        n_layers: int = 4, n_heads: int = 8, d_ff: int = 1024, dropout: float = 0.1,
        max_len: int = 128, ablation: str = None
    ):
        super().__init__()
        self.ablation = ablation
        
        # 1. 词嵌入层
        self.src_emb = nn.Embedding(src_vocab_size, d_model)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model)
        
        # 2. 位置编码
        if self.ablation != "no_pos_enc":
            self.pos_enc = generate_positional_encoding(d_model, max_len)
        else:
            self.pos_enc = torch.zeros(1, max_len, d_model)
        
        # 3. Encoder
        n_heads_enc = 1 if (self.ablation == "single_head") else n_heads
        use_residual = self.ablation != "no_residual"
        self.encoder = nn.ModuleList([
            EncoderLayer(d_model, n_heads_enc, d_ff, dropout, use_residual=use_residual) for _ in range(n_layers)
        ])
        
        # 4. Decoder
        n_heads_dec = 1 if (self.ablation == "single_head") else n_heads
        self.decoder = nn.ModuleList([
            DecoderLayer(d_model, n_heads_dec, d_ff, dropout, use_residual=use_residual) for _ in range(n_layers)
        ])
        
        # 5. 输出层 - 使用完整词汇表（T5-small的vocab_size是32128，不需要限制）
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.effective_vocab_size = tgt_vocab_size
        
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    def forward(
        self, src: torch.Tensor, tgt: torch.Tensor, src_mask: torch.Tensor = None, tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        batch_size = src.size(0)
        src_len = src.size(1)
        tgt_len = tgt.size(1)
        
        # 1. 词嵌入 + 位置编码
        src_emb = self.dropout(self.src_emb(src) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32)))
        tgt_emb = self.dropout(self.tgt_emb(tgt) * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32)))
        
        if self.ablation != "no_pos_enc":
            src_emb += self.pos_enc[:, :src_len, :].to(src.device)
            tgt_emb += self.pos_enc[:, :tgt_len, :].to(tgt.device)
        
        # 2. Encoder前向传播
        enc_output = src_emb
        for enc_layer in self.encoder:
            enc_output = enc_layer(enc_output, src_mask)
        
        # 3. Decoder前向传播
        dec_output = tgt_emb
        for dec_layer in self.decoder:
            dec_output = dec_layer(dec_output, enc_output, tgt_mask, src_mask)
        
        # 4. 输出层 - 限制词汇表范围
        output = self.fc_out(dec_output)  # (B, tgt_len, effective_vocab_size)
        return output

    def generate(self, src: torch.Tensor, src_mask: torch.Tensor, tokenizer, max_len: int = 128, temperature: float = 1.0) -> torch.Tensor:
        """生成推理 - 改进版本：使用正确的起始token和更好的解码策略"""
        batch_size = src.size(0)
        device = src.device
        
        # 确定起始token - 与训练时一致
        # 训练时：decoder输入 = [pad_token, token1, token2, ...]
        # 生成时：也从pad_token开始，这样训练和推理完全一致
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        end_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id
        
        # 初始化：使用pad_token作为第一个token（与训练时一致）
        tgt = torch.full((batch_size, 1), pad_token_id, device=device, dtype=torch.long)
        
        # 跟踪哪些序列已完成
        unfinished = torch.ones(batch_size, device=device, dtype=torch.bool)
        
        # 防止重复生成的简单机制：记录最近生成的token
        recent_tokens = []
        max_recent = 5  # 记录最近5个token
        
        for step in range(max_len - 1):
            if not unfinished.any():
                break
                
            tgt_len = tgt.size(1)
            
            # 生成未来掩码（防止看到未来的token）
            future_mask = create_future_mask(tgt_len, device)
            tgt_mask = future_mask.unsqueeze(0).expand(batch_size, 1, -1, -1)
            
            # 注意：在生成时，第一个token是pad_token（起始token），这是有意为之的
            # 不应该被mask掉，所以不需要添加padding mask
            
            # 模型前向传播
            output = self.forward(src, tgt, src_mask, tgt_mask)
            
            # 获取最后一个位置的logits
            logits = output[:, -1, :]  # (batch_size, vocab_size)
            
            # 对于已完成的序列，将logits设为很小的值，避免继续生成
            if not unfinished.all():
                # 为已完成的序列设置很小的logits
                finished_mask = ~unfinished
                logits[finished_mask] = float('-inf')
                logits[finished_mask, end_token_id] = 0  # 允许end_token
            
            # 屏蔽pad_token，避免生成pad_token（pad_token只在序列开始使用）
            # 但要注意：如果所有logits都是-inf，会导致问题，所以保留pad_token作为后备
            # 实际上，我们应该让模型学习不生成pad_token，而不是强制屏蔽
            # 暂时不屏蔽pad_token，让模型自然学习（在训练时已经通过ignore_index处理了）
            # logits[:, pad_token_id] = float('-inf')
            
            # 应用温度缩放
            if temperature != 1.0:
                logits = logits / temperature
            
            # 贪婪解码：选择概率最高的token
            next_token = logits.argmax(dim=-1, keepdim=True)  # (batch_size, 1)
            
            # 只更新未完成的序列
            next_token = torch.where(unfinished.unsqueeze(1), next_token, 
                                   torch.full_like(next_token, end_token_id))
            
            # 添加到序列
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # 更新完成状态：遇到EOS token就完成
            unfinished = unfinished & (next_token.squeeze(1) != end_token_id)
            
            # 简单重复检测：如果最近生成的token都是同一个，可能是陷入循环
            # 这里我们只做记录，不强制中断（让模型自然学习）
            if step >= max_recent:
                recent_tokens.append(next_token.squeeze(1).cpu().numpy())
                if len(recent_tokens) > max_recent:
                    recent_tokens.pop(0)
        
        return tgt