"""Exact A1111-Parity Dual CLIP (CLIP-L + OpenCLIP ViT-bigG-14) for SDXL.
Features:
- 100% offline BPE tokenization (zero HuggingFace network downloads)
- Loads weights directly from SDXL .safetensors checkpoint
- Dual CUDA Stream concurrent execution (CLIP-L & OpenCLIP-bigG run in parallel)
- 77-Token Chunk-Level LRU Deduplication Cache (accelerates [A|B|[C]|D] schedules)
- Exact A1111 parity: Clip skip, sdxl_clip_l_skip, comma_padding_backtrack=20,
  Original mean-preserving emphasis, id_pad=0 on OpenCLIP, empty-neg force_zero, and ADM 2816-d vector.
"""

from __future__ import annotations

from collections import OrderedDict, namedtuple
import gzip
import math
from typing import Any

import open_clip.tokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.clip.tokenization_clip import CLIPTokenizer

from sdwebui_ng.kernels import fused_layernorm


PromptChunk = namedtuple("PromptChunk", ["tokens", "multipliers", "fixes"])
PromptChunkFix = namedtuple("PromptChunkFix", ["offset", "embedding"])


def build_offline_hf_clip_tokenizer() -> CLIPTokenizer:
    """Construct exact HuggingFace CLIPTokenizer from OpenCLIP's bundled local BPE file (0 network calls)."""
    bpe_path = open_clip.tokenizer.default_bpe()
    with gzip.open(bpe_path, "rb") as f:
        merges_lines = f.read().decode("utf-8").split("\n")
    merges = [tuple(m.split()) for m in merges_lines[1 : 49152 - 256 - 2 + 1]]
    b2u = open_clip.tokenizer.bytes_to_unicode()
    vocab_list = list(b2u.values())
    vocab_list = vocab_list + [v + "</w>" for v in vocab_list]
    for m in merges:
        vocab_list.append("".join(m))
    vocab_list.extend(["<|startoftext|>", "<|endoftext|>"])
    vocab_dict = {v: i for i, v in enumerate(vocab_list)}
    return CLIPTokenizer(vocab=vocab_dict, merges=merges)


def sdxl_timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Exact sgm timestep_embedding ([cos, sin] concatenation in float32)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half
    )
    args = timesteps[:, None].float() * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


# ==============================================================================
# Pure PyTorch CLIP-L/14 Text Model matching HF state_dict keys 1:1
# ==============================================================================
class _CLIPLAttention(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 12) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, c))


class _CLIPLMLP(nn.Module):
    def __init__(self, dim: int = 768, hidden: int = 3072) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        # QuickGELU used by OpenAI CLIP-ViT-L/14
        h = h * torch.sigmoid(1.702 * h)
        return self.fc2(h)


class _CLIPLLayer(nn.Module):
    def __init__(self, dim: int = 768, heads: int = 12, hidden: int = 3072) -> None:
        super().__init__()
        self.self_attn = _CLIPLAttention(dim, heads)
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _CLIPLMLP(dim, hidden)
        self.layer_norm2 = nn.LayerNorm(dim, eps=1e-5)

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        n1 = fused_layernorm(x, self.layer_norm1.weight, self.layer_norm1.bias, 1e-5) if use_triton and x.is_cuda else self.layer_norm1(x)
        x = x + self.self_attn(n1)
        n2 = fused_layernorm(x, self.layer_norm2.weight, self.layer_norm2.bias, 1e-5) if use_triton and x.is_cuda else self.layer_norm2(x)
        x = x + self.mlp(n2)
        return x


class _CLIPLTextEmbeddings(nn.Module):
    def __init__(self, vocab_size: int = 49408, dim: int = 768, max_pos: int = 77) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, dim)
        self.position_embedding = nn.Embedding(max_pos, dim)
        self.register_buffer("position_ids", torch.arange(max_pos).expand((1, -1)), persistent=False)

    def forward(self, tokens: torch.Tensor, fixes: list[list[PromptChunkFix]] | None = None) -> torch.Tensor:
        emb = self.token_embedding(tokens)
        if fixes:
            for b_idx, b_fixes in enumerate(fixes):
                for offset, ti_emb in b_fixes:
                    vec = ti_emb["clip_l"].to(device=emb.device, dtype=emb.dtype)
                    emb[b_idx, offset + 1 : offset + 1 + vec.shape[0]] = vec
        pos = self.position_embedding.weight[: tokens.shape[1]].unsqueeze(0)
        return emb + pos


class _CLIPLTextEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_CLIPLLayer() for _ in range(12)])


class _CLIPLTextTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = _CLIPLTextEmbeddings()
        self.encoder = _CLIPLTextEncoder()
        self.final_layer_norm = nn.LayerNorm(768, eps=1e-5)


class SDXLClipLModel(nn.Module):
    """Matches state_dict prefix `conditioner.embedders.0.transformer.` 1:1."""

    def __init__(self) -> None:
        super().__init__()
        self.text_model = _CLIPLTextTransformer()

    def forward(
        self,
        tokens: torch.Tensor,
        clip_skip: int = 2,
        sdxl_clip_l_skip: bool = False,
        fixes: list[list[PromptChunkFix]] | None = None,
        use_triton: bool = True,
    ) -> torch.Tensor:
        # Match HF hidden_states: [0] = embeddings, [1..12] = after layer 0..11 (before final_layer_norm)
        target_idx = (13 - clip_skip) if sdxl_clip_l_skip else 11
        target_idx = max(1, min(12, target_idx))
        x = self.text_model.embeddings(tokens, fixes=fixes)
        for i in range(target_idx):
            x = self.text_model.encoder.layers[i](x, use_triton=use_triton)
        return x


# ==============================================================================
# Pure PyTorch OpenCLIP ViT-bigG-14 Text Model matching sgm state_dict keys 1:1
# ==============================================================================
class _OpenCLIPAttn(nn.Module):
    def __init__(self, dim: int = 1280, heads: int = 20) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * dim))
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        qkv = qkv.view(b, n, 3, self.heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out_proj(out.transpose(1, 2).reshape(b, n, c))


class _OpenCLIPMLP(nn.Module):
    def __init__(self, dim: int = 1280, hidden: int = 5120) -> None:
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden)
        self.c_proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x)))


class _OpenCLIPResBlock(nn.Module):
    def __init__(self, dim: int = 1280, heads: int = 20, hidden: int = 5120) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = _OpenCLIPAttn(dim, heads)
        self.ln_2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _OpenCLIPMLP(dim, hidden)

    def forward(self, x: torch.Tensor, use_triton: bool = True) -> torch.Tensor:
        n1 = fused_layernorm(x, self.ln_1.weight, self.ln_1.bias, 1e-5) if use_triton and x.is_cuda else self.ln_1(x)
        x = x + self.attn(n1)
        n2 = fused_layernorm(x, self.ln_2.weight, self.ln_2.bias, 1e-5) if use_triton and x.is_cuda else self.ln_2(x)
        x = x + self.mlp(n2)
        return x


class _OpenCLIPTransformer(nn.Module):
    def __init__(self, layers: int = 32) -> None:
        super().__init__()
        self.resblocks = nn.ModuleList([_OpenCLIPResBlock() for _ in range(layers)])


class SDXLOpenCLIPBigGModel(nn.Module):
    """Matches state_dict prefix `conditioner.embedders.1.model.` 1:1."""

    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(49408, 1280)
        self.positional_embedding = nn.Parameter(torch.empty(77, 1280))
        self.transformer = _OpenCLIPTransformer(32)
        self.ln_final = nn.LayerNorm(1280, eps=1e-5)
        self.text_projection = nn.Parameter(torch.empty(1280, 1280))

    def forward(
        self,
        tokens: torch.Tensor,
        fixes: list[list[PromptChunkFix]] | None = None,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embedding(tokens)
        if fixes:
            for b_idx, b_fixes in enumerate(fixes):
                for offset, ti_emb in b_fixes:
                    vec = ti_emb["clip_g"].to(device=x.device, dtype=x.dtype)
                    x[b_idx, offset + 1 : offset + 1 + vec.shape[0]] = vec
        x = x + self.positional_embedding[: tokens.shape[1]].unsqueeze(0)
        penultimate = x
        num_blocks = len(self.transformer.resblocks)
        for i, block in enumerate(self.transformer.resblocks):
            if i == num_blocks - 1:
                penultimate = x
            x = block(x, use_triton=use_triton)
        o = self.ln_final(x)
        eot_indices = tokens.argmax(dim=-1)
        pooled = o[torch.arange(o.shape[0], device=o.device), eot_indices] @ self.text_projection
        return penultimate, pooled


# ==============================================================================
# High-Speed Dual-Stream Conditioner with 77-Token Chunk Deduplication Cache
# ==============================================================================
class SDXLDualConditioner(nn.Module):
    def __init__(self, clip_l: SDXLClipLModel, clip_g: SDXLOpenCLIPBigGModel) -> None:
        super().__init__()
        self.clip_l = clip_l
        self.clip_g = clip_g
        self.tokenizer_l = build_offline_hf_clip_tokenizer()
        self.tokenizer_g = open_clip.tokenizer._tokenizer

        self.comma_token_l = self.tokenizer_l.get_vocab().get(",</w>", 267)
        self.id_start_l = self.tokenizer_l.bos_token_id
        self.id_end_l = self.tokenizer_l.eos_token_id

        self.comma_token_g = self.tokenizer_g.encoder[",</w>"]
        self.id_start_g = self.tokenizer_g.encoder["<start_of_text>"]
        self.id_end_g = self.tokenizer_g.encoder["<end_of_text>"]
        self.id_pad_g = 0

        self._stream_g: torch.cuda.Stream | None = None
        self._chunk_cache_l: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()
        self._chunk_cache_g: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._max_cache_entries = 512
        self.embeddings_db: dict[str, dict[str, Any]] = {}

    def clear_cache(self) -> None:
        """Must be called whenever checkpoint or Text-Encoder LoRAs change."""
        self._chunk_cache_l.clear()
        self._chunk_cache_g.clear()

    def move_to_device(self, device: torch.device | str) -> None:
        target = torch.device(device)
        cur = next(self.clip_l.parameters()).device
        if cur == target:
            return
        self.clip_l.to(target)
        self.clip_g.to(target)
        if target.type == "cpu":
            self.clear_cache()

    @staticmethod
    def _apply_emphasis(z: torch.Tensor, multipliers: torch.Tensor, mode: str) -> torch.Tensor:
        if mode in ("None", "Ignore"):
            return z
        orig_mean = z.mean()
        z_weighted = z * multipliers.unsqueeze(-1).to(dtype=z.dtype)
        if mode == "No norm":
            return z_weighted
        # Default: A1111 "Original" mean-restoring emphasis
        new_mean = z_weighted.mean()
        return z_weighted * (orig_mean / new_mean)

    def _tokenize_to_chunks(
        self,
        parsed_segments: list[list[Any]],
        is_openclip: bool,
        comma_padding_backtrack: int = 20,
    ) -> list[PromptChunk]:
        texts = [seg[0] for seg in parsed_segments]
        if is_openclip:
            tokenized = [self.tokenizer_g.encode(t) for t in texts]
            comma_tok = self.comma_token_g
            id_start, id_end = self.id_start_g, self.id_end_g
        else:
            tokenized = self.tokenizer_l(texts, truncation=False, add_special_tokens=False)["input_ids"] if texts else []
            comma_tok = self.comma_token_l
            id_start, id_end = self.id_start_l, self.id_end_l

        chunk_len = 75
        chunks: list[PromptChunk] = []
        cur_tokens: list[int] = []
        cur_mults: list[float] = []
        cur_fixes: list[PromptChunkFix] = []
        last_comma = -1

        def flush_chunk() -> None:
            nonlocal cur_tokens, cur_mults, cur_fixes, last_comma
            pad_n = chunk_len - len(cur_tokens)
            if pad_n > 0:
                cur_tokens.extend([id_end] * pad_n)
                cur_mults.extend([1.0] * pad_n)
            full_tokens = [id_start] + cur_tokens + [id_end]
            full_mults = [1.0] + cur_mults + [1.0]
            if is_openclip:
                # Exact A1111 process_tokens behavior for OpenCLIP (id_end != id_pad=0)
                first_end = full_tokens.index(id_end)
                for k in range(first_end + 1, len(full_tokens)):
                    full_tokens[k] = self.id_pad_g
            chunks.append(PromptChunk(full_tokens, full_mults, cur_fixes))
            cur_tokens, cur_mults, cur_fixes = [], [], []
            last_comma = -1

        for tokens, (text, weight) in zip(tokenized, parsed_segments):
            if text == "BREAK" and weight == -1:
                flush_chunk()
                continue
            pos = 0
            while pos < len(tokens):
                tok = tokens[pos]
                if tok == comma_tok:
                    last_comma = len(cur_tokens)
                elif (
                    comma_padding_backtrack != 0
                    and len(cur_tokens) == chunk_len
                    and last_comma != -1
                    and len(cur_tokens) - last_comma <= comma_padding_backtrack
                ):
                    brk = last_comma + 1
                    reloc_t = cur_tokens[brk:]
                    reloc_m = cur_mults[brk:]
                    cur_tokens = cur_tokens[:brk]
                    cur_mults = cur_mults[:brk]
                    flush_chunk()
                    cur_tokens = reloc_t
                    cur_mults = reloc_m

                if len(cur_tokens) == chunk_len:
                    flush_chunk()

                cur_tokens.append(tok)
                cur_mults.append(float(weight))
                pos += 1

        if cur_tokens or not chunks:
            flush_chunk()
        return chunks

    def _empty_chunk(self, is_openclip: bool) -> PromptChunk:
        if is_openclip:
            toks = [self.id_start_g, self.id_end_g] + [self.id_pad_g] * 75
        else:
            toks = [self.id_start_l] + [self.id_end_l] * 76
        return PromptChunk(toks, [1.0] * 77, [])

    @torch.inference_mode()
    def encode_prompts(
        self,
        parsed_prompts: list[list[list[Any]]],
        raw_texts: list[str],
        width: int,
        height: int,
        is_negative: bool = False,
        clip_skip: int = 2,
        sdxl_clip_l_skip: bool = False,
        crop_top: int = 0,
        crop_left: int = 0,
        emphasis_mode: str = "Original",
        comma_padding_backtrack: int = 20,
        use_triton: bool = True,
    ) -> dict[str, torch.Tensor]:
        device = next(self.clip_l.parameters()).device
        dtype = next(self.clip_l.parameters()).dtype
        batch_size = len(parsed_prompts)

        # Build ADM size micro-conditioning [B, 1536]
        orig_sz = torch.tensor([[float(height), float(width)]], device=device).repeat(batch_size, 1)
        crop_xy = torch.tensor([[float(crop_top), float(crop_left)]], device=device).repeat(batch_size, 1)
        targ_sz = torch.tensor([[float(height), float(width)]], device=device).repeat(batch_size, 1)

        def embed_2d(coords: torch.Tensor) -> torch.Tensor:
            flat = coords.reshape(-1)
            emb = sdxl_timestep_embedding(flat, 256)
            return emb.reshape(batch_size, 512)

        adm_tail = torch.cat([embed_2d(orig_sz), embed_2d(crop_xy), embed_2d(targ_sz)], dim=-1).to(dtype=dtype)

        # Exact A1111 SDXL empty negative prompt behavior: force_zero_embeddings=['txt']
        if is_negative and all(t == "" for t in raw_texts):
            crossattn = torch.zeros((batch_size, 77, 2048), device=device, dtype=dtype)
            pooled_zero = torch.zeros((batch_size, 1280), device=device, dtype=dtype)
            vector = torch.cat([pooled_zero, adm_tail], dim=-1)
            return {"crossattn": crossattn, "vector": vector}

        chunks_l_batch = [
            self._tokenize_to_chunks(p, is_openclip=False, comma_padding_backtrack=comma_padding_backtrack)
            for p in parsed_prompts
        ]
        chunks_g_batch = [
            self._tokenize_to_chunks(p, is_openclip=True, comma_padding_backtrack=comma_padding_backtrack)
            for p in parsed_prompts
        ]
        num_chunks = max(
            max(len(c) for c in chunks_l_batch),
            max(len(c) for c in chunks_g_batch),
        )

        # Prepare chunk-level deduplicated evaluation for CLIP-L and OpenCLIP-bigG
        if self._stream_g is None and device.type == "cuda":
            self._stream_g = torch.cuda.Stream(device=device)

        empty_l = self._empty_chunk(is_openclip=False)
        empty_g = self._empty_chunk(is_openclip=True)

        # Collect unique uncached 77-token chunks across the entire batch * num_chunks!
        use_triton_flag = bool(use_triton and device.type == "cuda")
        missing_l: dict[tuple[Any, ...], PromptChunk] = {}
        keys_l: list[list[tuple[Any, ...]]] = []
        for c_idx in range(num_chunks):
            row_keys = []
            for b_idx in range(batch_size):
                ch = chunks_l_batch[b_idx][c_idx] if c_idx < len(chunks_l_batch[b_idx]) else empty_l
                key = (
                    tuple(ch.tokens),
                    tuple(round(m, 6) for m in ch.multipliers),
                    clip_skip if sdxl_clip_l_skip else -1,
                    emphasis_mode,
                    use_triton_flag,
                )
                row_keys.append(key)
                if key not in self._chunk_cache_l and key not in missing_l:
                    missing_l[key] = ch
            keys_l.append(row_keys)

        missing_g: dict[tuple[Any, ...], PromptChunk] = {}
        keys_g: list[list[tuple[Any, ...]]] = []
        for c_idx in range(num_chunks):
            row_keys = []
            for b_idx in range(batch_size):
                ch = chunks_g_batch[b_idx][c_idx] if c_idx < len(chunks_g_batch[b_idx]) else empty_g
                key = (
                    tuple(ch.tokens),
                    tuple(round(m, 6) for m in ch.multipliers),
                    emphasis_mode,
                    use_triton_flag,
                )
                row_keys.append(key)
                if key not in self._chunk_cache_g and key not in missing_g:
                    missing_g[key] = ch
            keys_g.append(row_keys)

        main_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None

        # Launch OpenCLIP-bigG (32 layers, 1280d) on parallel CUDA Stream G while CLIP-L runs on Main Stream!
        if missing_g:
            g_keys_list = list(missing_g.keys())
            g_toks = torch.tensor([missing_g[k].tokens for k in g_keys_list], device=device, dtype=torch.long)
            g_mults = torch.tensor([missing_g[k].multipliers for k in g_keys_list], device=device, dtype=torch.float32)
            if self._stream_g is not None and main_stream is not None:
                self._stream_g.wait_stream(main_stream)
                with torch.cuda.stream(self._stream_g):
                    z_g_raw, pooled_g_raw = self.clip_g(g_toks, use_triton=use_triton)
                    z_g_out = torch.stack(
                        [self._apply_emphasis(z_g_raw[i], g_mults[i], emphasis_mode) for i in range(len(g_keys_list))]
                    )
            else:
                z_g_raw, pooled_g_raw = self.clip_g(g_toks, use_triton=use_triton)
                z_g_out = torch.stack(
                    [self._apply_emphasis(z_g_raw[i], g_mults[i], emphasis_mode) for i in range(len(g_keys_list))]
                )

        if missing_l:
            l_keys_list = list(missing_l.keys())
            l_toks = torch.tensor([missing_l[k].tokens for k in l_keys_list], device=device, dtype=torch.long)
            l_mults = torch.tensor([missing_l[k].multipliers for k in l_keys_list], device=device, dtype=torch.float32)
            z_l_raw = self.clip_l(
                l_toks,
                clip_skip=clip_skip,
                sdxl_clip_l_skip=sdxl_clip_l_skip,
                use_triton=use_triton,
            )
            for i, k in enumerate(l_keys_list):
                self._chunk_cache_l[k] = self._apply_emphasis(z_l_raw[i], l_mults[i], emphasis_mode)
                if len(self._chunk_cache_l) > self._max_cache_entries:
                    self._chunk_cache_l.popitem(last=False)

        if missing_g:
            if self._stream_g is not None and main_stream is not None:
                main_stream.wait_stream(self._stream_g)
            for i, k in enumerate(g_keys_list):
                self._chunk_cache_g[k] = (z_g_out[i], pooled_g_raw[i])
                if len(self._chunk_cache_g) > self._max_cache_entries:
                    self._chunk_cache_g.popitem(last=False)

        # Assemble [B, 77 * num_chunks, 768] and [B, 77 * num_chunks, 1280] + pooled from chunk 0
        zs_l = [
            torch.stack([self._chunk_cache_l[keys_l[c_idx][b_idx]] for b_idx in range(batch_size)])
            for c_idx in range(num_chunks)
        ]
        zs_g = [
            torch.stack([self._chunk_cache_g[keys_g[c_idx][b_idx]][0] for b_idx in range(batch_size)])
            for c_idx in range(num_chunks)
        ]
        pooled = torch.stack([self._chunk_cache_g[keys_g[0][b_idx]][1] for b_idx in range(batch_size)])

        z_l_cat = torch.cat(zs_l, dim=1)
        z_g_cat = torch.cat(zs_g, dim=1)
        crossattn = torch.cat([z_l_cat, z_g_cat], dim=-1).to(dtype=dtype)
        vector = torch.cat([pooled.to(dtype=dtype), adm_tail], dim=-1)
        return {"crossattn": crossattn, "vector": vector}
