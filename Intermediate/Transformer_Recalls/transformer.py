import math
import torch
import torch.nn as nn
import torch.nn.functional as func

def attention(q, k, v, mask=None):
    """ Scaled dot-product attention
    q, k, v: (batch, heads, seq, d_k);
    mask: (batch, 1, 1, seq) bool, True = real token.
    returns: (batch, heads, seq, d_k)."""

    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = func.softmax(scores, dim=-1)

    return weights @ v

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        """(batch, seq, d_model) -> (batch, heads, seq, d_k)"""
        batch, seq, _ = x.shape
        return x.view(batch, seq, self.n_heads, self.d_k).transpose(1, 2)
    
    def forward(self, x, mask):
        batch, seq, d_model = x.shape
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))
        out = attention(q, k, v, mask)
        out = out.transpose(1, 2).contiguous().view(batch, seq, d_model)

        return self.dropout(self.out_proj(out))

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
            
    def forward(self, x):
        x = func.gelu(self.fc1(x))
        x = self.fc2(x)
        x = self.dropout(x)

        return x

class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(self, x, mask):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.ffn(self.ln2(x))
        return x

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, dropout=0.1, pad_id=0, pos_type='learned'):
        super().__init__()
        if pos_type not in ("learned", "sinusoidal"):
            raise ValueError(f"unknown pos_type: {pos_type}")
        self.d_model = d_model
        self.max_len = max_len
        self.pos_type = pos_type
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        if pos_type == "learned":
            self.pos_emb = nn.Embedding(max_len, d_model)
        else:
            position = torch.arange(max_len).unsqueeze(1)
            freq = torch.exp(torch.arange(0, d_model, 2) * -math.log(10000) / d_model)
            pe = torch.zeros(max_len, d_model)
            pe[:, 0::2] = torch.sin(position * freq)
            pe[:, 1::2] = torch.cos(position * freq)
            self.register_buffer("pe", pe)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        seq = input_ids.size(1)
        assert seq <= self.max_len, f"sequence length {seq} is longer than max_len {self.max_len}"
        x = self.tok_emb(input_ids)
        if self.pos_type == "learned":
            positions = torch.arange(seq, device=input_ids.device)
            x = x + self.pos_emb(positions)
        else:
            x = x * math.sqrt(self.d_model) + self.pe[:seq]
        x = self.dropout(x)

        return x

class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, pad_id, n_classes, d_model, n_layers, n_heads, d_ff,
                 dropout, max_len, pos_type='learned', pool='mean'):
        super().__init__()
        if pool not in ('mean', 'cls'):
            raise ValueError(f"unknown pool {pool}")
        self.pad_id = pad_id
        self.pool = pool
        self.embed = Embeddings(vocab_size, d_model, max_len, dropout, pad_id, pos_type)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)]
        )
        self.final_ln = nn.LayerNorm(d_model)
        self.head_dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)
        self.apply(self._init_weights)
        with torch.no_grad():
            self.embed.tok_emb.weight[pad_id].zero_()

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, attention_mask):
        mask = attention_mask[:, None, None, :]
        x = self.embed(input_ids)
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_ln(x)
        if self.pool == 'mean':
            m = attention_mask.unsqueeze(-1).to(x.dtype)
            pooled = (x*m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        else:
            pooled = x[:, 0]

        return self.head(self.head_dropout(pooled))