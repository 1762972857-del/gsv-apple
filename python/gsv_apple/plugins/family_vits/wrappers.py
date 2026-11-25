from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gsv_apple.plugins.family_vits.tiny_model import ATTN_MASK_VALUE


def build_prefill_attention_bias(
    text_length: int,
    prompt_length: int,
    bucket: int,
    mask_value: float = ATTN_MASK_VALUE,
) -> np.ndarray:
    l0 = text_length + prompt_length
    if l0 > bucket:
        raise ValueError(f"L0={l0} exceeds bucket={bucket}")
    blocked = np.ones((bucket, bucket), dtype=bool)
    blocked[:text_length, :text_length] = False
    blocked[text_length:l0, :text_length] = False
    blocked[text_length:l0, text_length:l0] = np.triu(
        np.ones((prompt_length, prompt_length), dtype=bool), k=1
    )
    # Padded queries attend to themselves so softmax stays finite (no NaNs).
    for idx in range(l0, bucket):
        blocked[idx, idx] = False
    return np.where(blocked, mask_value, 0.0).astype(np.float32)[None, None]


def build_prefill_pack(
    combined_phones: np.ndarray,
    prompts: np.ndarray,
    bucket: int,
) -> dict[str, np.ndarray]:
    text_length = int(combined_phones.shape[-1])
    prompt_length = int(prompts.shape[-1])
    l0 = text_length + prompt_length
    if l0 > bucket:
        raise ValueError(f"L0={l0} exceeds prefill bucket {bucket}")

    token_ids = np.zeros((1, bucket), dtype=np.int32)
    pos_ids = np.zeros((1, bucket), dtype=np.int32)
    is_audio = np.zeros((1, bucket), dtype=np.float32)

    token_ids[0, :text_length] = combined_phones.reshape(-1)
    token_ids[0, text_length:l0] = prompts.reshape(-1)
    pos_ids[0, :text_length] = np.arange(text_length, dtype=np.int32)
    pos_ids[0, text_length:l0] = np.arange(prompt_length, dtype=np.int32)
    is_audio[0, text_length:l0] = 1.0

    return {
        "token_ids": token_ids,
        "pos_ids": pos_ids,
        "is_audio": is_audio,
        "attention_bias": build_prefill_attention_bias(text_length, prompt_length, bucket),
        "logit_pos": np.asarray([l0 - 1], dtype=np.int32),
    }


class _StatefulGPTBlock(nn.Module):
    def __init__(self, layer: nn.Module, heads: int) -> None:
        super().__init__()
        if getattr(layer, "norm_first", False):
            raise ValueError("Stateful GPT wrapper requires post-norm (norm_first=False)")
        self.attention = layer.self_attn
        self.linear1 = layer.linear1
        self.linear2 = layer.linear2
        self.norm1 = layer.norm1
        self.norm2 = layer.norm2
        self.heads = int(heads)
        self.width = int(self.attention.embed_dim)
        self.head_width = self.width // self.heads
        self.scale = 1.0 / math.sqrt(self.head_width)

    def forward_prefill(self, x: Tensor, attention_bias: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        projected = F.linear(x, self.attention.in_proj_weight, self.attention.in_proj_bias)
        query, keys, values = projected.chunk(3, dim=-1)
        query = query.reshape(1, -1, self.heads, self.head_width).transpose(1, 2)
        keys = keys.reshape(1, -1, self.heads, self.head_width).transpose(1, 2)
        values = values.reshape(1, -1, self.heads, self.head_width).transpose(1, 2)

        scores = (query @ keys.transpose(-2, -1)) * self.scale + attention_bias
        attended = (torch.softmax(scores, dim=-1) @ values).transpose(1, 2).reshape(1, -1, self.width)
        x = self.norm1(x + self.attention.out_proj(attended))
        x = self.norm2(x + self.linear2(F.relu(self.linear1(x))))
        return x, keys, values

    def forward_step(
        self,
        x: Tensor,
        k_past: Tensor,
        v_past: Tensor,
        past_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        projected = F.linear(x, self.attention.in_proj_weight, self.attention.in_proj_bias)
        query, k_new, v_new = projected.chunk(3, dim=-1)
        query = query.reshape(1, 1, self.heads, self.head_width).transpose(1, 2)
        k_new = k_new.reshape(1, 1, self.heads, self.head_width).transpose(1, 2)
        v_new = v_new.reshape(1, 1, self.heads, self.head_width).transpose(1, 2)

        # Appending the current slot at the end of past slots avoids mutating k_past per layer.
        past_scores = (query @ k_past.transpose(-2, -1)) * self.scale + past_mask
        new_score = (query @ k_new.transpose(-2, -1)) * self.scale
        probs = torch.softmax(torch.cat((past_scores, new_score), dim=-1), dim=-1)

        past_len = k_past.shape[2]
        attended = (probs[:, :, :, :past_len] @ v_past) + (probs[:, :, :, past_len:] @ v_new)
        attended = attended.transpose(1, 2).reshape(1, 1, self.width)
        x = self.norm1(x + self.attention.out_proj(attended))
        x = self.norm2(x + self.linear2(F.relu(self.linear1(x))))
        return x, k_new, v_new


class GPTPrefillWrapper(nn.Module):
    def __init__(self, decoder: nn.Module, bucket: int, kv_capacity: int) -> None:
        super().__init__()
        self.bucket = int(bucket)
        self.kv_capacity = int(kv_capacity)
        self.num_layers = int(decoder.num_layers)
        self.heads = int(decoder.num_head)
        self.width = int(decoder.model_dim)
        self.head_width = self.width // self.heads

        self.text_embedding = decoder.ar_text_embedding
        self.audio_embedding = decoder.ar_audio_embedding
        self.text_alpha = decoder.ar_text_position.alpha
        self.audio_alpha = decoder.ar_audio_position.alpha
        # Fold bert_proj(0) == bert_proj.bias directly so the zero bert input is eliminated.
        self.register_buffer(
            "bert_proj_bias", decoder.bert_proj.bias.detach().clone().to(torch.float32)
        )
        self.register_buffer(
            "text_positions",
            decoder.ar_text_position.pe[0, : self.kv_capacity].detach().clone().to(torch.float32),
        )
        self.register_buffer(
            "audio_positions",
            decoder.ar_audio_position.pe[0, : self.kv_capacity].detach().clone().to(torch.float32),
        )
        self.blocks = nn.ModuleList(
            _StatefulGPTBlock(layer, self.heads) for layer in decoder.h.layers
        )
        self.predict = decoder.ar_predict_layer

        # Named fp16 buffers lower to Core ML MLState ("k_cache", "v_cache").
        cache_shape = (self.num_layers, self.heads, self.kv_capacity, self.head_width)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=torch.float16))

    def forward(
        self,
        token_ids: Tensor,
        pos_ids: Tensor,
        is_audio: Tensor,
        attention_bias: Tensor,
        logit_pos: Tensor,
    ) -> Tensor:
        pos_long = pos_ids.long()
        tok_long = token_ids.long()
        audio_flag = is_audio.long()
        # Zero inactive stream IDs so larger audio vocab indices never index text_embedding.
        text_tok = tok_long * (1 - audio_flag)
        audio_tok = tok_long * audio_flag
        text_x = (
            self.text_embedding(text_tok)
            + self.bert_proj_bias
            + self.text_alpha * self.text_positions[pos_long]
        )
        audio_x = self.audio_embedding(audio_tok) + self.audio_alpha * self.audio_positions[pos_long]
        audio_mask = is_audio.unsqueeze(-1)
        x = text_x * (1.0 - audio_mask) + audio_x * audio_mask

        keys: list[Tensor] = []
        values: list[Tensor] = []
        for block in self.blocks:
            x, key, value = block.forward_prefill(x, attention_bias)
            keys.append(key)
            values.append(value)

        # Read anchor prevents Metal GPU from eliding write-only prefill state updates.
        state_anchor = (
            self.k_cache[0, 0, 0, 0].to(torch.float32)
            + self.v_cache[0, 0, 0, 0].to(torch.float32)
        ) * 1e-20
        self.k_cache[:, :, : self.bucket, :] = torch.cat(keys, dim=0).to(torch.float16)
        self.v_cache[:, :, : self.bucket, :] = torch.cat(values, dim=0).to(torch.float16)

        selected = torch.index_select(x, 1, logit_pos.long()).squeeze(1)
        return self.predict(selected) + state_anchor


class GPTStepWrapper(nn.Module):
    def __init__(self, decoder: nn.Module, kv_capacity: int) -> None:
        super().__init__()
        self.kv_capacity = int(kv_capacity)
        self.num_layers = int(decoder.num_layers)
        self.heads = int(decoder.num_head)
        self.width = int(decoder.model_dim)
        self.head_width = self.width // self.heads

        self.audio_embedding = decoder.ar_audio_embedding
        self.audio_alpha = decoder.ar_audio_position.alpha
        self.register_buffer(
            "audio_positions",
            decoder.ar_audio_position.pe[0, : self.kv_capacity].detach().clone().to(torch.float32),
        )
        self.register_buffer(
            "cache_indices",
            torch.arange(self.kv_capacity, dtype=torch.int32).view(1, 1, 1, self.kv_capacity),
        )
        self.blocks = nn.ModuleList(
            _StatefulGPTBlock(layer, self.heads) for layer in decoder.h.layers
        )
        self.predict = decoder.ar_predict_layer

        cache_shape = (self.num_layers, self.heads, self.kv_capacity, self.head_width)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=torch.float16))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=torch.float16))

    def forward(self, token: Tensor, audio_pos: Tensor, cache_pos: Tensor) -> Tensor:
        x = (
            self.audio_embedding(token.long())
            + self.audio_alpha * self.audio_positions[audio_pos.long()].unsqueeze(0)
        )
        k_all = self.k_cache.to(torch.float32)
        v_all = self.v_cache.to(torch.float32)
        past_mask = torch.where(
            self.cache_indices < cache_pos.view(1, 1, 1, 1), 0.0, ATTN_MASK_VALUE
        ).to(torch.float32)

        new_ks: list[Tensor] = []
        new_vs: list[Tensor] = []
        for idx, block in enumerate(self.blocks):
            x, k_new, v_new = block.forward_step(
                x, k_all[idx : idx + 1], v_all[idx : idx + 1], past_mask
            )
            new_ks.append(k_new)
            new_vs.append(v_new)

        pos_idx = cache_pos[0]
        # Single in-place slice update per buffer lowers cleanly to coreml_update_state.
        self.k_cache[:, :, pos_idx : pos_idx + 1, :] = torch.cat(new_ks, dim=0).to(torch.float16)
        self.v_cache[:, :, pos_idx : pos_idx + 1, :] = torch.cat(new_vs, dim=0).to(torch.float16)
        return self.predict(x[:, -1])


class ReferenceConditionWrapper(nn.Module):
    def __init__(self, model: nn.Module, ref_spec_channels: int | None = None) -> None:
        super().__init__()
        self.ref_enc = model.ref_enc
        self.sv_emb = model.sv_emb
        self.prelu = model.prelu
        self.ge_to512 = model.ge_to512
        self.ref_spec_channels = (
            int(ref_spec_channels)
            if ref_spec_channels is not None
            else int(getattr(model, "ref_spec_channels", 704))
        )

    def forward(self, refer: Tensor, speaker: Tensor) -> tuple[Tensor, Tensor]:
        mask = torch.ones_like(refer[:, :1, :])
        ge = self.ref_enc(refer[:, : self.ref_spec_channels, :] * mask, mask)
        ge = ge + self.sv_emb(speaker).unsqueeze(-1)
        # Elementwise PReLU avoids Core ML's rank-3 channel-slope rejection.
        pos = F.relu(ge)
        ge = pos + self.prelu.weight.view(1, -1, 1) * (ge - pos)
        ge_text = self.ge_to512(ge.transpose(2, 1)).transpose(2, 1)
        return ge, ge_text


class VITSPriorWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.quantizer = model.quantizer
        self.enc_p = model.enc_p

    def forward(
        self,
        codes: Tensor,
        phones: Tensor,
        ge_text: Tensor,
        code_lengths: Tensor,
        phone_lengths: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        quantized = self.quantizer.decode(codes.long())
        quantized = F.interpolate(quantized, scale_factor=2.0, mode="nearest")
        _, mean, log_scale, mask, _, _ = self.enc_p(
            quantized,
            code_lengths.long() * 2,
            phones.long(),
            phone_lengths.long(),
            ge_text,
            1.0,
        )
        return mean, log_scale, mask


class VITSFlowWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.flow = model.flow

    def forward(
        self,
        mean: Tensor,
        log_scale: Tensor,
        noise: Tensor,
        mask: Tensor,
        ge: Tensor,
    ) -> Tensor:
        sampled = (mean + noise * torch.exp(log_scale) * 0.5) * mask
        return self.flow(sampled, mask, g=ge, reverse=True) * mask


class MaskedVocoderWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.dec = model.dec
        self.num_kernels = int(model.dec.num_kernels)
        self.num_upsamples = int(model.dec.num_upsamples)
        self.upsample_rates = tuple(int(up.stride[0]) for up in model.dec.ups)
        self.lrelu_slope = 0.1

    def forward(self, latent: Tensor, mask: Tensor, ge: Tensor) -> Tensor:
        cur_mask = mask
        x = self.dec.conv_pre(latent * cur_mask)
        if hasattr(self.dec, "cond"):
            x = x + self.dec.cond(ge)
        x = x * cur_mask

        for stage_idx, upsample_rate in enumerate(self.upsample_rates):
            x = F.leaky_relu(x, self.lrelu_slope) * cur_mask
            # Static mask repeat keeps fixed rank-preserving ops for TorchScript and Core ML.
            cur_mask = (
                cur_mask.unsqueeze(-1)
                .expand(-1, -1, -1, upsample_rate)
                .reshape(1, 1, -1)
            )
            x = self.dec.ups[stage_idx](x) * cur_mask

            xs: Tensor | None = None
            base_idx = stage_idx * self.num_kernels
            for k_idx in range(self.num_kernels):
                block_out = self.dec.resblocks[base_idx + k_idx](x, x_mask=cur_mask)
                xs = block_out if xs is None else xs + block_out
            assert xs is not None
            x = xs / self.num_kernels

        # Upstream Generator preserves PyTorch's default 0.01 slope before conv_post.
        x = F.leaky_relu(x, 0.01) * cur_mask
        return torch.tanh(self.dec.conv_post(x)) * cur_mask


def extract_vocoder_window(
    latent: np.ndarray,
    core_start: int,
    *,
    core_frames: int,
    halo_frames: int,
    adversarial_oob_rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    total_frames = int(latent.shape[-1])
    channels = int(latent.shape[1])
    window_frames = core_frames + 2 * halo_frames
    core_end = min(core_start + core_frames, total_frames)
    valid_core_len = core_end - core_start
    if valid_core_len <= 0:
        raise ValueError(f"Empty window at core_start={core_start} for total_frames={total_frames}")

    win_start = core_start - halo_frames
    win_end = core_start + core_frames + halo_frames

    if adversarial_oob_rng is not None:
        win_latent = (
            adversarial_oob_rng.standard_normal((1, channels, window_frames)) * 10.0
        ).astype(np.float32)
    else:
        win_latent = np.zeros((1, channels, window_frames), dtype=np.float32)
    win_mask = np.zeros((1, 1, window_frames), dtype=np.float32)

    src_start = max(0, win_start)
    src_end = min(total_frames, win_end)
    dst_start = src_start - win_start
    dst_end = dst_start + (src_end - src_start)
    win_latent[:, :, dst_start:dst_end] = latent[:, :, src_start:src_end]
    win_mask[:, :, dst_start:dst_end] = 1.0
    return win_latent, win_mask, valid_core_len


WindowRunner = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def run_sliding_window_vocoder(
    window_runner: WindowRunner | nn.Module,
    latent: np.ndarray | Tensor,
    ge: np.ndarray | Tensor,
    *,
    core_frames: int,
    halo_frames: int,
    hop_samples: int,
    adversarial_oob_rng: np.random.Generator | None = None,
) -> np.ndarray:
    latent_np = (
        latent.detach().cpu().numpy().astype(np.float32, copy=False)
        if isinstance(latent, Tensor)
        else np.asarray(latent, dtype=np.float32)
    )
    ge_np = (
        ge.detach().cpu().numpy().astype(np.float32, copy=False)
        if isinstance(ge, Tensor)
        else np.asarray(ge, dtype=np.float32)
    )

    if isinstance(window_runner, nn.Module):
        mod = window_runner

        def _runner(w_lat: np.ndarray, w_mask: np.ndarray, g_in: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                out = mod(torch.from_numpy(w_lat), torch.from_numpy(w_mask), torch.from_numpy(g_in))
            return out.detach().cpu().numpy().astype(np.float32, copy=False)

        runner: WindowRunner = _runner
    else:
        runner = window_runner

    total_frames = int(latent_np.shape[-1])
    num_chunks = math.ceil(total_frames / core_frames)
    chunks: list[np.ndarray] = []
    for idx in range(num_chunks):
        win_lat, win_mask, valid_core_len = extract_vocoder_window(
            latent_np,
            idx * core_frames,
            core_frames=core_frames,
            halo_frames=halo_frames,
            adversarial_oob_rng=adversarial_oob_rng,
        )
        chunk_wav = np.asarray(runner(win_lat, win_mask, ge_np), dtype=np.float32)
        s0 = halo_frames * hop_samples
        s1 = (halo_frames + valid_core_len) * hop_samples
        chunks.append(chunk_wav[:, :, s0:s1])

    stitched = np.concatenate(chunks, axis=-1)
    expected = total_frames * hop_samples
    if int(stitched.shape[-1]) != expected:
        raise ValueError(f"Stitched sample count {stitched.shape[-1]} != expected {expected}")
    return stitched
