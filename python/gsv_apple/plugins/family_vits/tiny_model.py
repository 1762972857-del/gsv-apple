from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gsv_apple.core.contract import ensure_output_outside_git_worktree
from gsv_apple.plugins.family_vits.upstream import (
    VARIANT_TO_SOVITS_HEADER_TAG,
    load_sovits_checkpoint,
    save_sovits_checkpoint,
)


ATTN_MASK_VALUE: float = -10000.0

DEFAULT_TINY_GPT_CONFIG: dict[str, Any] = {
    "synthetic": True,
    "model": {
        "num_layers": 2,
        "num_head": 4,
        "model_dim": 64,
        "linear_units": 128,
        "vocab_size": 1025,
        "eos_token": 1024,
        "phoneme_vocab_size": 128,
        "bert_dim": 32,
        "max_pe_len": 1024,
        "kv_capacity": 128,
    },
}

DEFAULT_TINY_SOVITS_CONFIG: dict[str, Any] = {
    "synthetic": True,
    "data": {
        "sampling_rate": 32000,
    },
    "model": {
        "version": "v2ProPlus",
        "semantic_frame_rate": "25hz",
        "latent_frames_per_code": 2,
        "codebook_size": 1024,
        "phoneme_vocab_size": 128,
        "inter_channels": 16,
        "hidden_channels": 16,
        "gin_channels": 32,
        "ge_text_channels": 16,
        "ref_spec_channels": 32,
        "sv_dim": 32,
        "upsample_rates": [10, 8, 2, 2, 2],
        "upsample_kernel_sizes": [20, 16, 4, 4, 4],
        "upsample_initial_channel": 64,
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "conv_pre_kernel_size": 7,
        "conv_post_kernel_size": 7,
    },
}


class _PositionalEncoding(nn.Module):
    def __init__(self, max_len: int, width: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        self.register_buffer("pe", torch.randn(1, max_len, width, dtype=torch.float32) * 0.1)


class _EncoderStack(nn.Module):
    def __init__(self, num_layers: int, model_dim: int, num_head: int, linear_units: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=model_dim,
                nhead=num_head,
                dim_feedforward=linear_units,
                dropout=0.0,
                activation="relu",
                batch_first=True,
                norm_first=False,
            )
            for _ in range(num_layers)
        )


class TinyStatefulGPT(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        m = cfg["model"]
        self.num_layers = int(m["num_layers"])
        self.num_head = int(m["num_head"])
        self.model_dim = int(m["model_dim"])
        self.linear_units = int(m["linear_units"])
        self.vocab_size = int(m["vocab_size"])
        self.eos_token = int(m["eos_token"])
        self.phoneme_vocab_size = int(m["phoneme_vocab_size"])
        self.bert_dim = int(m["bert_dim"])
        self.max_pe_len = int(m["max_pe_len"])
        self.kv_capacity = int(m["kv_capacity"])

        self.ar_text_embedding = nn.Embedding(self.phoneme_vocab_size, self.model_dim)
        self.ar_audio_embedding = nn.Embedding(self.vocab_size, self.model_dim)
        self.bert_proj = nn.Linear(self.bert_dim, self.model_dim)
        self.ar_text_position = _PositionalEncoding(self.max_pe_len, self.model_dim)
        self.ar_audio_position = _PositionalEncoding(self.max_pe_len, self.model_dim)
        self.h = _EncoderStack(self.num_layers, self.model_dim, self.num_head, self.linear_units)
        self.ar_predict_layer = nn.Linear(self.model_dim, self.vocab_size, bias=False)

    def forward_full(self, phones: Tensor, audio_tokens: Tensor) -> Tensor:
        text_len = int(phones.shape[1])
        audio_len = int(audio_tokens.shape[1])
        total_len = text_len + audio_len

        text_pos = torch.arange(text_len, device=phones.device, dtype=torch.long)
        audio_pos = torch.arange(audio_len, device=audio_tokens.device, dtype=torch.long)
        text_x = (
            self.ar_text_embedding(phones.long())
            + self.bert_proj.bias
            + self.ar_text_position.alpha * self.ar_text_position.pe[:, text_pos, :]
        )
        audio_x = (
            self.ar_audio_embedding(audio_tokens.long())
            + self.ar_audio_position.alpha * self.ar_audio_position.pe[:, audio_pos, :]
        )
        x = torch.cat((text_x, audio_x), dim=1)

        blocked = torch.ones((total_len, total_len), dtype=torch.bool, device=x.device)
        blocked[:text_len, :text_len] = False
        blocked[text_len:, :text_len] = False
        blocked[text_len:, text_len:] = torch.triu(
            torch.ones((audio_len, audio_len), dtype=torch.bool, device=x.device), diagonal=1
        )
        attn_bias = torch.where(blocked, ATTN_MASK_VALUE, 0.0).to(torch.float32)[None, None]

        head_dim = self.model_dim // self.num_head
        scale = 1.0 / math.sqrt(head_dim)
        for layer in self.h.layers:
            proj = F.linear(x, layer.self_attn.in_proj_weight, layer.self_attn.in_proj_bias)
            q, k, v = proj.chunk(3, dim=-1)
            q = q.reshape(1, total_len, self.num_head, head_dim).transpose(1, 2)
            k = k.reshape(1, total_len, self.num_head, head_dim).transpose(1, 2)
            v = v.reshape(1, total_len, self.num_head, head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) * scale + attn_bias
            out = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(1, total_len, self.model_dim)
            x = layer.norm1(x + layer.self_attn.out_proj(out))
            x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))

        return self.ar_predict_layer(x[:, text_len:, :])


class _TinyQuantizer(nn.Module):
    def __init__(self, codebook_size: int, channels: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(codebook_size, channels)

    def decode(self, codes: Tensor) -> Tensor:
        # [1, 1, B] -> [1, C, B]
        return self.embedding(codes.squeeze(1)).transpose(1, 2)


class _TinyPriorEncoder(nn.Module):
    def __init__(
        self,
        phoneme_vocab_size: int,
        inter_channels: int,
        ge_text_channels: int,
        num_heads: int = 2,
    ) -> None:
        super().__init__()
        self.inter_channels = inter_channels
        self.num_heads = num_heads
        self.head_dim = inter_channels // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.phone_emb = nn.Embedding(phoneme_vocab_size, inter_channels)
        self.text_cond = nn.Conv1d(ge_text_channels, inter_channels, kernel_size=1)
        self.phone_conv = nn.Conv1d(inter_channels, inter_channels, kernel_size=3, padding=1)
        self.phone_qkv = nn.Linear(inter_channels, inter_channels * 3)
        self.phone_out = nn.Linear(inter_channels, inter_channels)
        self.phone_norm = nn.LayerNorm(inter_channels)

        self.cross_q = nn.Linear(inter_channels, inter_channels)
        self.cross_kv = nn.Linear(inter_channels, inter_channels * 2)
        self.cross_out = nn.Linear(inter_channels, inter_channels)
        self.cross_norm = nn.LayerNorm(inter_channels)

        self.refine_conv = nn.Conv1d(inter_channels, inter_channels, kernel_size=3, padding=1)
        self.proj = nn.Conv1d(inter_channels, inter_channels * 2, kernel_size=1)
        # Precomputed index buffer avoids aten::arange and aten::eye during TorchScript export.
        self.register_buffer("pos_indices", torch.arange(2048, dtype=torch.int32))

    def forward(
        self,
        quantized: Tensor,
        code_frame_lengths: Tensor,
        phones: Tensor,
        phone_lengths: Tensor,
        ge_text: Tensor,
        speed: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        del speed
        c_len = quantized.shape[2]
        p_len = phones.shape[1]

        c_idx = self.pos_indices[:c_len].view(1, 1, c_len)
        p_idx = self.pos_indices[:p_len].view(1, 1, p_len)
        c_mask = (c_idx < code_frame_lengths.to(torch.int32).view(1, 1, 1)).to(torch.float32)
        p_mask = (p_idx < phone_lengths.to(torch.int32).view(1, 1, 1)).to(torch.float32)

        # Mask phone activations before/after every conv and projection so padded slots stay exact zero.
        p_x = self.phone_emb(phones.long()).transpose(1, 2) * p_mask
        p_x = (self.phone_conv(p_x) + self.text_cond(ge_text)) * p_mask
        p_x = F.gelu(p_x) * p_mask

        p_bt = p_x.transpose(1, 2)
        p_mask_bt = p_mask.transpose(1, 2)
        pq, pk, pv = self.phone_qkv(p_bt).chunk(3, dim=-1)
        pk = pk * p_mask_bt
        pv = pv * p_mask_bt
        pq = pq.reshape(1, p_len, self.num_heads, self.head_dim).transpose(1, 2)
        pk = pk.reshape(1, p_len, self.num_heads, self.head_dim).transpose(1, 2)
        pv = pv.reshape(1, p_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Valid queries attend strictly to valid keys; padded queries self-attend to stay finite.
        p_valid_k = p_mask.view(1, 1, 1, p_len)
        p_eye = (p_idx.view(1, 1, p_len, 1) == p_idx.view(1, 1, 1, p_len)).to(torch.float32)
        p_allow = torch.clamp(p_valid_k + (1.0 - p_mask.view(1, 1, p_len, 1)) * p_eye, 0.0, 1.0)
        p_bias = (1.0 - p_allow) * ATTN_MASK_VALUE
        p_scores = (pq @ pk.transpose(-2, -1)) * self.scale + p_bias
        p_attn = (torch.softmax(p_scores, dim=-1) @ pv).transpose(1, 2).reshape(1, p_len, self.inter_channels)
        p_bt = self.phone_norm(p_bt + self.phone_out(p_attn)) * p_mask_bt

        # Cross-attend 50 Hz code stream to valid phoneme representations.
        c_x = quantized * c_mask
        c_bt = c_x.transpose(1, 2)
        c_mask_bt = c_mask.transpose(1, 2)
        cq = self.cross_q(c_bt) * c_mask_bt
        ck, cv = self.cross_kv(p_bt).chunk(2, dim=-1)
        ck = ck * p_mask_bt
        cv = cv * p_mask_bt
        cq = cq.reshape(1, c_len, self.num_heads, self.head_dim).transpose(1, 2)
        ck = ck.reshape(1, p_len, self.num_heads, self.head_dim).transpose(1, 2)
        cv = cv.reshape(1, p_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Valid code positions attend only to valid phone keys; padded queries attend to key 0 (then zeroed).
        c_bias = (1.0 - p_valid_k) * ATTN_MASK_VALUE
        c_scores = (cq @ ck.transpose(-2, -1)) * self.scale + c_bias
        c_attn = (torch.softmax(c_scores, dim=-1) @ cv).transpose(1, 2).reshape(1, c_len, self.inter_channels)
        c_bt = self.cross_norm(c_bt + self.cross_out(c_attn)) * c_mask_bt

        h = c_bt.transpose(1, 2)
        h = F.silu(self.refine_conv(h * c_mask)) * c_mask
        stats = self.proj(h) * c_mask
        mean, log_scale = stats.chunk(2, dim=1)
        mean = mean * c_mask
        log_scale = log_scale * c_mask
        return h, mean, log_scale, c_mask, p_bt.transpose(1, 2), p_mask


class _TinyCouplingBlock(nn.Module):
    def __init__(self, channels: int, gin_channels: int, kernel_size: int = 5, dilation: int = 1) -> None:
        super().__init__()
        half = channels // 2
        pad = dilation * (kernel_size - 1) // 2
        self.pre = nn.Conv1d(half, half, kernel_size=1)
        self.in_conv = nn.Conv1d(half, half * 2, kernel_size=kernel_size, padding=pad, dilation=dilation)
        self.cond = nn.Conv1d(gin_channels, half * 2, kernel_size=1)
        self.post = nn.Conv1d(half, half, kernel_size=1)

    def forward(self, x: Tensor, x_mask: Tensor, g: Tensor, reverse: bool = True) -> Tensor:
        x0, x1 = x.chunk(2, dim=1)
        h = self.pre(x0 * x_mask) * x_mask
        acts = (self.in_conv(h) + self.cond(g)) * x_mask
        a, b = acts.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b) * x_mask
        shift = self.post(h) * x_mask
        x1 = (x1 - shift) * x_mask if reverse else (x1 + shift) * x_mask
        return torch.cat((x0, x1), dim=1) * x_mask


class _TinyFlow(nn.Module):
    def __init__(self, channels: int, gin_channels: int, num_flows: int = 4) -> None:
        super().__init__()
        self.flows = nn.ModuleList(
            _TinyCouplingBlock(channels, gin_channels, kernel_size=5, dilation=1 if i % 2 == 0 else 2)
            for i in range(num_flows)
        )

    def forward(self, x: Tensor, x_mask: Tensor, g: Tensor, reverse: bool = True) -> Tensor:
        x = x * x_mask
        if reverse:
            for block in reversed(self.flows):
                x0, x1 = x.chunk(2, dim=1)
                x = torch.cat((x1, x0), dim=1)
                x = block(x, x_mask, g, reverse=True)
        else:
            for block in self.flows:
                x = block(x, x_mask, g, reverse=False)
                x0, x1 = x.chunk(2, dim=1)
                x = torch.cat((x1, x0), dim=1)
        return x * x_mask


class TinyResBlock1(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=d,
                padding=(kernel_size * d - d) // 2,
            )
            for d in dilation
        )
        self.convs2 = nn.ModuleList(
            nn.Conv1d(
                channels,
                channels,
                kernel_size,
                stride=1,
                dilation=1,
                padding=(kernel_size - 1) // 2,
            )
            for _ in dilation
        )

    def forward(self, x: Tensor, x_mask: Tensor | None = None) -> Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = F.leaky_relu(x, 0.1)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c1(xt)
            xt = F.leaky_relu(xt, 0.1)
            if x_mask is not None:
                xt = xt * x_mask
            xt = c2(xt)
            x = xt + x
            if x_mask is not None:
                x = x * x_mask
        return x


class TinyGenerator(nn.Module):
    def __init__(self, m: Mapping[str, Any]) -> None:
        super().__init__()
        inter_channels = int(m["inter_channels"])
        gin_channels = int(m["gin_channels"])
        upsample_rates = tuple(int(v) for v in m["upsample_rates"])
        upsample_kernels = tuple(int(v) for v in m["upsample_kernel_sizes"])
        resblock_kernels = tuple(int(v) for v in m["resblock_kernel_sizes"])
        resblock_dilations = tuple(tuple(int(d) for d in ds) for ds in m["resblock_dilation_sizes"])
        init_ch = int(m["upsample_initial_channel"])
        k_pre = int(m.get("conv_pre_kernel_size", 7))
        k_post = int(m.get("conv_post_kernel_size", 7))

        self.num_kernels = len(resblock_kernels)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = nn.Conv1d(inter_channels, init_ch, k_pre, stride=1, padding=(k_pre - 1) // 2)
        self.cond = nn.Conv1d(gin_channels, init_ch, kernel_size=1)

        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        cur_ch = init_ch
        for u, k in zip(upsample_rates, upsample_kernels):
            next_ch = cur_ch // 2
            self.ups.append(
                nn.ConvTranspose1d(cur_ch, next_ch, kernel_size=k, stride=u, padding=(k - u) // 2)
            )
            for rk, rd in zip(resblock_kernels, resblock_dilations):
                self.resblocks.append(TinyResBlock1(next_ch, rk, rd))
            cur_ch = next_ch

        self.conv_post = nn.Conv1d(cur_ch, 1, k_post, stride=1, padding=(k_post - 1) // 2)

    def remove_weight_norm(self) -> None:
        return None


class _TinyRefEncoder(nn.Module):
    def __init__(self, in_channels: int, gin_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(in_channels, gin_channels, kernel_size=3, padding=1)

    def forward(self, refer: Tensor, mask: Tensor) -> Tensor:
        h = F.silu(self.conv(refer * mask)) * mask
        denom = torch.clamp(mask.sum(dim=-1, keepdim=True), min=1.0)
        return h.sum(dim=-1, keepdim=True) / denom


class TinySynthesizerTrn(nn.Module):
    def __init__(self, cfg: Mapping[str, Any]) -> None:
        super().__init__()
        m = cfg["model"]
        self.ref_spec_channels = int(m["ref_spec_channels"])
        self.sv_dim = int(m["sv_dim"])
        self.inter_channels = int(m["inter_channels"])
        self.gin_channels = int(m["gin_channels"])
        self.ge_text_channels = int(m["ge_text_channels"])

        self.quantizer = _TinyQuantizer(int(m["codebook_size"]), self.inter_channels)
        self.enc_p = _TinyPriorEncoder(
            int(m["phoneme_vocab_size"]), self.inter_channels, self.ge_text_channels
        )
        self.flow = _TinyFlow(self.inter_channels, self.gin_channels)
        self.dec = TinyGenerator(m)
        self.ref_enc = _TinyRefEncoder(self.ref_spec_channels, self.gin_channels)
        self.sv_emb = nn.Linear(self.sv_dim, self.gin_channels)
        self.prelu = nn.PReLU(self.gin_channels)
        self.ge_to512 = nn.Linear(self.gin_channels, self.ge_text_channels)


@dataclasses.dataclass(frozen=True, slots=True)
class TinyVITSBundle:
    gpt: TinyStatefulGPT
    sovits: TinySynthesizerTrn
    gpt_config: dict[str, Any]
    sovits_config: dict[str, Any]


def _deep_copy_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cfg.items():
        if isinstance(v, Mapping):
            out[k] = _deep_copy_config(v)
        elif isinstance(v, list):
            out[k] = [list(x) if isinstance(x, list) else x for x in v]
        else:
            out[k] = v
    return out


def make_tiny_vits_checkpoints(
    seed: int,
    output_dir: Path,
    *,
    variant: str = "v2ProPlus",
) -> dict[str, Path]:
    out_dir = ensure_output_outside_git_worktree(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpt_cfg = _deep_copy_config(DEFAULT_TINY_GPT_CONFIG)
    sovits_cfg = _deep_copy_config(DEFAULT_TINY_SOVITS_CONFIG)
    sovits_cfg["model"]["version"] = variant

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        gpt = TinyStatefulGPT(gpt_cfg).eval()
        sovits = TinySynthesizerTrn(sovits_cfg).eval()

    gpt_path = out_dir / "tiny_gpt.ckpt"
    torch.save({"config": gpt_cfg, "weight": gpt.state_dict()}, gpt_path)

    sovits_path = out_dir / "tiny_sovits.pth"
    header_tag = VARIANT_TO_SOVITS_HEADER_TAG.get(variant)
    save_sovits_checkpoint(
        {"config": sovits_cfg, "weight": sovits.state_dict()},
        sovits_path,
        header_tag=header_tag,
    )
    return {"gpt": gpt_path, "sovits": sovits_path}


def load_tiny_vits_models(checkpoint_paths: Mapping[str, Path]) -> TinyVITSBundle:
    gpt_ckpt = torch.load(checkpoint_paths["gpt"], map_location="cpu", weights_only=False)
    sovits_ckpt = load_sovits_checkpoint(checkpoint_paths["sovits"])
    gpt_cfg = gpt_ckpt["config"]
    sovits_cfg = sovits_ckpt["config"]
    if not (gpt_cfg.get("synthetic") and sovits_cfg.get("synthetic")):
        raise ValueError("Checkpoints are not synthetic tiny_vits checkpoints")

    gpt = TinyStatefulGPT(gpt_cfg).eval()
    gpt.load_state_dict(gpt_ckpt["weight"])
    sovits = TinySynthesizerTrn(sovits_cfg).eval()
    sovits.load_state_dict(sovits_ckpt["weight"])
    return TinyVITSBundle(
        gpt=gpt,
        sovits=sovits,
        gpt_config=gpt_cfg,
        sovits_config=sovits_cfg,
    )
