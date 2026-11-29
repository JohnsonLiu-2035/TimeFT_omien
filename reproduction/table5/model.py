"""Paired PatchTST models using the TimeFT repository's shared forecasting path."""

from copy import copy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from Models.FreqTokenizer import Model as ForecastBackbone
from layers.Embed import PatchEmbedding, PositionalEmbedding


class TimeFTEmbedding(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.seq_len = args.seq_len
        self.stride = args.stride
        self.patch_len = args.patch_len
        self.band_width = self.seq_len // self.stride // 2
        self.frequency_bins = self.seq_len // 2 + 1
        self.bands = (self.frequency_bins + self.band_width - 1) // self.band_width
        patch_count = (self.seq_len + self.stride - self.patch_len) // self.stride + 1
        self.projection = nn.Linear(self.bands * patch_count, args.d_model)
        self.position_embedding = PositionalEmbedding(args.d_model)
        self.dropout = nn.Dropout(args.dropout)

    def tokenize(self, x):
        return self.tokenize_spectrum(torch.fft.rfft(x, dim=-1))

    def tokenize_spectrum(self, spectrum):
        spectrum = F.pad(spectrum, (0, self.bands * self.band_width - self.frequency_bins))
        bands = spectrum.unflatten(-1, (self.bands, self.band_width))
        shifted = torch.fft.irfft(bands, n=self.seq_len, dim=-1)
        padded = torch.cat([shifted, shifted[..., -1:].expand(*shifted.shape[:-1], self.stride)], dim=-1)
        return padded.unfold(-1, self.patch_len, self.stride).permute(0, 1, 4, 2, 3)

    def raw_tokens(self, x):
        return self.tokenize(x).flatten(-2)

    def forward(self, x):
        channels = x.shape[1]
        tokens = self.raw_tokens(x).flatten(0, 1)
        embedded = self.projection(tokens)
        return self.dropout(embedded + self.position_embedding(embedded)), channels


class FullRankTimeFTEmbedding(TimeFTEmbedding):
    def __init__(self, args):
        super().__init__(args)
        # A unit sine has rFFT magnitude sqrt(N/2). Repeating its coefficient
        # across the phase tokens adds another factor sqrt(token_count).
        self.imag_scale = sqrt(2 / (self.seq_len * self.patch_len))
        original = self.projection
        # Keep the original columns, bias and downstream RNG draws identical.
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(original.in_features + (self.seq_len // 2 - 1) // self.band_width,
                                        original.out_features)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[:, :original.in_features].copy_(original.weight)
            self.projection.bias.copy_(original.bias)

    def raw_tokens(self, x):
        spectrum = torch.fft.rfft(x, dim=-1)
        original = self.tokenize_spectrum(spectrum).flatten(-2)
        imaginary = spectrum[..., self.band_width:self.seq_len // 2:self.band_width].imag * self.imag_scale
        return torch.cat((original, imaginary.unsqueeze(-2).expand(*original.shape[:-1], -1)), dim=-1)


class CompactFrequencyEmbedding(PatchEmbedding):
    def tokenize(self, x):
        spectrum = torch.fft.rfft(x, dim=-1, norm="ortho")
        # Each interior coefficient accounts for two conjugate frequencies.
        interior = torch.view_as_real(spectrum[..., 1:-1]).flatten(-2) * sqrt(2)
        coordinates = torch.cat((spectrum[..., :1].real, interior, spectrum[..., -1:].real), dim=-1)
        return coordinates.unflatten(-1, (-1, self.patch_len))


class PairedPatchTST(ForecastBackbone):
    def __init__(self, args, variant):
        backbone_args = args
        if variant in ("patch20", "freq_compact"):
            # The inherited constructor creates an unused frequency projection
            # before the encoder. Keep its original RNG draws for this control.
            backbone_args = copy(args)
            backbone_args.patch_len = backbone_args.stride = 20
        super().__init__(backbone_args)
        if variant in ("patch", "patch20", "freq_compact"):
            self.patch_len, self.stride = args.patch_len, args.stride
            padding = args.stride if variant == "patch" else 0
            embedding = CompactFrequencyEmbedding if variant == "freq_compact" else PatchEmbedding
            self.patch_embedding = embedding(
                args.d_model, args.patch_len, args.stride, padding, args.dropout
            )
            self.token_count = (args.seq_len + padding - args.patch_len) // args.stride + 1
        else:
            embedding = FullRankTimeFTEmbedding if variant == "timeft_fullrank" else TimeFTEmbedding
            self.patch_embedding = embedding(args)
            self.token_count = args.patch_len

        # The inherited forecast path expects [B, C, d_model, tokens] at the head.
        # Install its Linear before optimizer creation and checkpoint loading.
        self.head_nf = args.d_model * self.token_count
        self.head.linear = nn.Linear(self.head_nf, args.pred_len)
