"""A small ALBERT encoder whose layer names match Hugging Face transformers' AlbertModel, so
Kokoro's text-encoder weights load into it by name.

Kokoro-82M's PL-BERT text encoder is an ALBERT (Lan et al. 2019, arXiv:1909.11942).
hexgrad/kokoro imports it from the transformers library, which would bring that whole library,
and the Hugging Face download code it depends on, into the runtime. This is the same network in
plain PyTorch: token, position and token-type embeddings with a layer norm, a linear map up to
the hidden size, then one shared transformer layer applied num_hidden_layers times (self-attention
with a residual and layer norm, a feed-forward block with a residual and layer norm).

Checked against the quarantined ONNX export of Kokoro, which contains the original encoder: the
same tokens give the same durations and audio (research/quarantine/kokoro-torch/README.md).
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


class AlbertConfig:
    """The settings Kokoro passes, with ALBERT's defaults for the rest. Unknown keys (Kokoro's
    plbert section has "dropout") are kept as attributes and otherwise ignored."""

    def __init__(self, vocab_size=30000, embedding_size=128, hidden_size=4096, num_hidden_layers=12,
                 num_hidden_groups=1, num_attention_heads=64, intermediate_size=16384, inner_group_num=1,
                 hidden_act="gelu_new", max_position_embeddings=512, type_vocab_size=2,
                 layer_norm_eps=1e-12, **extra):
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_hidden_groups = num_hidden_groups
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.inner_group_num = inner_group_num
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.layer_norm_eps = layer_norm_eps
        for k, v in extra.items():
            setattr(self, k, v)


def gelu_new(x):
    """GELU's tanh approximation, ALBERT's default activation."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


ACTIVATIONS = {"gelu_new": gelu_new, "gelu": F.gelu, "relu": F.relu}


class Embeddings(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.word_embeddings = nn.Embedding(c.vocab_size, c.embedding_size)
        self.position_embeddings = nn.Embedding(c.max_position_embeddings, c.embedding_size)
        self.token_type_embeddings = nn.Embedding(c.type_vocab_size, c.embedding_size)
        self.LayerNorm = nn.LayerNorm(c.embedding_size, eps=c.layer_norm_eps)
        self.dropout = nn.Dropout(0.0)

    def forward(self, input_ids, token_type_ids=None):
        n = input_ids.shape[1]
        positions = torch.arange(n, device=input_ids.device)[None]
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        e = self.word_embeddings(input_ids) + self.token_type_embeddings(token_type_ids) + self.position_embeddings(positions)
        return self.dropout(self.LayerNorm(e))


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.num_attention_heads
        self.head_size = c.hidden_size // c.num_attention_heads
        self.query = nn.Linear(c.hidden_size, c.hidden_size)
        self.key = nn.Linear(c.hidden_size, c.hidden_size)
        self.value = nn.Linear(c.hidden_size, c.hidden_size)
        self.dense = nn.Linear(c.hidden_size, c.hidden_size)
        self.LayerNorm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)

    def forward(self, h, mask_add):
        b, n, _ = h.shape

        def split(t):
            return t.view(b, n, self.heads, self.head_size).transpose(1, 2)

        q, k, v = split(self.query(h)), split(self.key(h)), split(self.value(h))
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_size) + mask_add
        context = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(b, n, -1)
        return self.LayerNorm(h + self.dense(context))


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = Attention(c)
        self.ffn = nn.Linear(c.hidden_size, c.intermediate_size)
        self.ffn_output = nn.Linear(c.intermediate_size, c.hidden_size)
        self.full_layer_layer_norm = nn.LayerNorm(c.hidden_size, eps=c.layer_norm_eps)
        self.activation = ACTIVATIONS[c.hidden_act]

    def forward(self, h, mask_add):
        a = self.attention(h, mask_add)
        return self.full_layer_layer_norm(self.ffn_output(self.activation(self.ffn(a))) + a)


class LayerGroup(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.albert_layers = nn.ModuleList([Layer(c) for _ in range(c.inner_group_num)])


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embedding_hidden_mapping_in = nn.Linear(c.embedding_size, c.hidden_size)
        self.albert_layer_groups = nn.ModuleList([LayerGroup(c) for _ in range(c.num_hidden_groups)])

    def forward(self, e, mask_add):
        c = self.config
        h = self.embedding_hidden_mapping_in(e)
        for i in range(c.num_hidden_layers):
            group = self.albert_layer_groups[int(i / (c.num_hidden_layers / c.num_hidden_groups))]
            for layer in group.albert_layers:
                h = layer(h, mask_add)
        return h


@dataclass
class Output:
    last_hidden_state: torch.Tensor


class AlbertModel(nn.Module):
    """forward(input_ids, attention_mask) -> Output(last_hidden_state), like transformers'."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embeddings = Embeddings(config)
        self.encoder = Encoder(config)
        self.pooler = nn.Linear(config.hidden_size, config.hidden_size)  # unused; present so the weights load

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        dtype = self.embeddings.word_embeddings.weight.dtype
        mask_add = (1.0 - attention_mask[:, None, None, :].to(dtype)) * torch.finfo(dtype).min
        return Output(self.encoder(self.embeddings(input_ids, token_type_ids), mask_add))
