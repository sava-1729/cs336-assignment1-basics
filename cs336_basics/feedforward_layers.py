import torch
import einops
from math import sqrt

class Linear_cs336(torch.nn.Module):
    def __init__(self,
                 in_features: int,
                 out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device = device
        self.dtype = dtype
        self.W = torch.nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype), requires_grad=True)
        sigma = sqrt(2 / (in_features + out_features))
        torch.nn.init.trunc_normal_(self.W, mean=0, std=sigma, a=-3*sigma, b=3*sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.size(-1) == self.in_features, "Tensor feature dimension does not match"
        # assert x.device == self.device, "Tensor device does not match"
        return einops.einsum(self.W, x, "d_out d_in, ... d_in -> ... d_out")

class Embedding_cs336(torch.nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.embedding_LUT = torch.nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype), requires_grad=True)
        torch.nn.init.trunc_normal_(self.embedding_LUT, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # assert token_ids.dtype == int, "Token IDs must have type `int`"
        return self.embedding_LUT[token_ids]

class RMSNorm_cs336(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.device = device
        self.dtype = dtype
        self.gain = torch.nn.Parameter(torch.ones((d_model, ), dtype=dtype, device=device), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        rms_inv = 1 / torch.sqrt(self.eps + ((1 / self.d_model) * einops.einsum(x, x, "... d_model, ... d_model -> ...")))
        rms_norm = einops.einsum(rms_inv, x, self.gain, "..., ... d_model, d_model -> ... d_model")
        return rms_norm.to(in_dtype)

class SwiGLU_cs336(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int = 0, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff if d_ff != 0 else int(torch.round((8/3 * d_model) / 64) * 64)
        self.device = device
        self.dtype = dtype
        self.W1 = Linear_cs336(self.d_model, self.d_ff, device=device, dtype=dtype)
        self.W2 = Linear_cs336(self.d_ff, self.d_model, device=device, dtype=dtype)
        self.W3 = Linear_cs336(self.d_model, self.d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        silu = einops.einsum(self.W1(x), torch.sigmoid(self.W1(x)), "... d_ff, ... d_ff -> ... d_ff")
        gate = self.W3(x)
        return self.W2(einops.einsum(silu, gate, "... d_ff, ... d_ff -> ... d_ff"))

class RotaryPositionalEmbedding_cs336(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None, **kwargs):
        super().__init__()
        self.register_buffer("theta", torch.tensor(theta).to(device=device), persistent=False)
        self.d_k = d_k
        assert d_k % 2 == 0
        self.max_seq_len = max_seq_len
        self.device = device
        token_pos = torch.arange(max_seq_len).to(device=device)
        element_pos = 1 / torch.pow(self.theta, torch.tensor([(2*k - 2) / d_k for k in range(1, int(d_k/2) + 1)])).to(device=device)
        angles = einops.einsum(token_pos, element_pos, "i, k -> i k")
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        rotations1 = einops.rearrange([cos, -sin], "w i k -> i k w")
        rotations2 = einops.rearrange([sin,  cos], "w i k -> i k w")
        rotations = einops.rearrange([rotations1, rotations2], "h i k w -> i k h w")
        # print("Rotations:", rotations.shape)
        # print(einops.rearrange(rotations, "i k h w -> (i h) (k w)")[2:4, ...])
        self.register_buffer("rotations", rotations.to(device=device), persistent=False)
        # print(f"theta, d_k, max_seq_len:", theta, d_k, max_seq_len)
        # print(rotations.shape)
        assert rotations.shape == (max_seq_len, int(d_k/2), 2, 2)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        token_positions # (..., seq_len)
        x # (..., seq_len, d_k)
        n_t = len(token_positions.shape)
        n_x = len(x.shape)-1
        # print("x:", x.shape)
        # print("token_positions:", token_positions.shape)
        token_positions = token_positions.broadcast_to(x.shape[:-1])
        # token_positions = einops.repeat(token_positions,
        #                                 " ".join(reversed(["d"+str(a) for a in range(1, n_t+1)])) + " -> " + \
        #                                 " ".join(reversed(["d"+str(a) for a in range(1, n_x+1)])),
        #                                 **{"d"+str(a) : x.shape[-a-1] for a in range(n_t+1, n_x+1)})
        # print("token_positions (broadcast):", token_positions.shape)
        assert token_positions.shape == x.shape[:-1]
        x_rotations = self.rotations[token_positions]
        # print("token_positions:", token_positions)
        assert x_rotations.shape[-3:] == (int(self.d_k / 2), 2, 2) # (..., seq_len, int(d_k/2), 2, 2)
        x_2 = einops.rearrange(x, "... (k h) -> ... k h", h=2)
        # print("x_rotations:", x_rotations.shape)
        # print("x_2:", x_2.shape)
        return einops.rearrange(einops.einsum(x_rotations, x_2, "... h w, ... w -> ... h"), "... k h -> ... (k h)")

def softmax_cs336(tensor: torch.Tensor, dimension: int) -> torch.Tensor:
    n = len(tensor.shape)
    dimension = dimension if dimension >= 0 else n + dimension
    dim_reduce_pattern = " ".join("d"+str(i) for i in range(n)) + " -> " + " ".join("d"+str(i) for i in range(n)).replace(f"d{dimension}", "1")
    tensor_reduced = tensor - einops.reduce(tensor, dim_reduce_pattern, "max")
    exps = torch.exp(tensor_reduced)
    return exps / einops.reduce(exps, dim_reduce_pattern, "sum")

def scaled_dot_product_attention_cs336(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    d_k = Q.shape[-1]
    qk_dot_product = einops.einsum(Q, K, "... q d, ... k d -> ... q k")
    if mask is not None:
        qk_dot_product[..., ~mask] = -torch.inf
    attention_scores = softmax_cs336(qk_dot_product / sqrt(d_k), -1)
    return einops.einsum(attention_scores, V, "... q k, ... k d_v -> ... q d_v")

class CausalMultiHeadSelfAttention_cs336(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, apply_rope: bool = False, **kwargs):
        super().__init__()
        self.d_k = d_model // num_heads
        self.d_v = d_model // num_heads
        self.num_heads = num_heads
        self.W_Q = Linear_cs336(d_model, num_heads * self.d_k)
        self.W_K = Linear_cs336(d_model, num_heads * self.d_k)
        self.W_V = Linear_cs336(d_model, num_heads * self.d_v)
        self.W_O = Linear_cs336(num_heads * self.d_v, d_model)
        # print((num_heads * self.d_v, d_model))
        self.apply_rope = apply_rope
        if apply_rope:
            # print(kwargs)
            self.position_embedding = RotaryPositionalEmbedding_cs336(kwargs.get("theta"), self.d_k, kwargs.get("max_seq_len"))

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        Q = einops.rearrange(self.W_Q(x), "... q (h d) -> ... h q d", h=self.num_heads)
        K = einops.rearrange(self.W_K(x), "... k (h d) -> ... h k d", h=self.num_heads)
        V = einops.rearrange(self.W_V(x), "... v (h d) -> ... h v d", h=self.num_heads)
        if self.apply_rope:
            Q = self.position_embedding(Q, token_positions)
            K = self.position_embedding(K, token_positions)
        num_queries = Q.shape[-2]
        num_keys = K.shape[-2]
        # print(Q.shape, K.shape, V.shape)
        causal_mask = torch.tril(torch.ones((num_queries, num_keys), dtype=torch.bool))
        attn_out = einops.rearrange(scaled_dot_product_attention_cs336(Q, K, V, mask=causal_mask), "... h v d -> ... v (h d)")
        # print(attn_out.shape)
        return self.W_O(attn_out)


class TransformerBlock_cs336(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float):
        super().__init__()
        self.layernorm1 = RMSNorm_cs336(d_model)
        self.attn = CausalMultiHeadSelfAttention_cs336(d_model, num_heads, apply_rope=True, max_seq_len=max_seq_len, theta=theta)
        self.layernorm2 = RMSNorm_cs336(d_model)
        self.ffn = SwiGLU_cs336(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x + self.attn(self.layernorm1(x), token_positions=torch.arange(x.shape[-2]))
        z = y + self.ffn(self.layernorm2(y))
        return z


class TransformerLM_cs336(torch.nn.Module):
    def __init__(self, vocab_size: int, context_length: int, num_layers: int, d_model: int, num_heads: int, d_ff: int, rope_theta: float):
        super().__init__()
        self.input_embedding = Embedding_cs336(vocab_size, d_model)
        self.transformer_blocks = [TransformerBlock_cs336(d_model, num_heads, d_ff, context_length, rope_theta) for i in range(num_layers)]
        self.layer_norm = RMSNorm_cs336(d_model)
        self.lm_head = Linear_cs336(d_model, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.input_embedding(x)
        for block in self.transformer_blocks:
            y = block(y)
        y = self.lm_head(self.layer_norm(y))
        return y #softmax_cs336(y, -1)
