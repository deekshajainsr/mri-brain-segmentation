"""PyTorch models. Both map (B, 3, H, W) to (B, 1, H, W) logits."""
import torch
from torch import nn


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Encoder-decoder with skip connections (Ronneberger et al., 2015)."""

    def __init__(self, width=16, depth=4):
        super().__init__()
        channels = [width * 2**i for i in range(depth + 1)]
        self.encoders = nn.ModuleList(
            conv_block(i, o) for i, o in zip([3] + channels[:-2], channels[:-1])
        )
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(channels[-2], channels[-1])
        up = channels[::-1]
        self.ups = nn.ModuleList(nn.ConvTranspose2d(i, o, 2, stride=2) for i, o in zip(up, up[1:]))
        self.decoders = nn.ModuleList(conv_block(2 * o, o) for o in up[1:])
        self.head = nn.Conv2d(width, 1, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return self.head(x)


class ViTSegmenter(nn.Module):
    """Vision Transformer encoder with a convolutional upsampling decoder.

    A shallow convolutional skip at full resolution restores the edges that
    8x8 patches lose.
    """

    def __init__(self, size=128, patch=8, dim=192, layers=6, heads=6):
        super().__init__()
        if size % patch or patch & (patch - 1):
            raise ValueError("patch must be a power of two that divides size")
        self.grid = size // patch
        self.embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.position = nn.Parameter(torch.zeros(1, self.grid**2, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            dim, heads, 4 * dim, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        steps, ch = [], dim
        for _ in range(patch.bit_length() - 1):
            steps += [nn.ConvTranspose2d(ch, ch // 2, 2, stride=2), conv_block(ch // 2, ch // 2)]
            ch //= 2
        self.decoder = nn.Sequential(*steps)
        self.detail = conv_block(3, 16)
        self.head = nn.Sequential(conv_block(ch + 16, 16), nn.Conv2d(16, 1, 1))

    def forward(self, x):
        tokens = self.embed(x).flatten(2).transpose(1, 2) + self.position
        tokens = self.norm(self.encoder(tokens))
        features = tokens.transpose(1, 2).reshape(len(x), -1, self.grid, self.grid)
        return self.head(torch.cat([self.decoder(features), self.detail(x)], dim=1))


def build_model(name, size=128, width=16):
    if name == "unet":
        return UNet(width=width)
    if name == "vit":
        return ViTSegmenter(size=size)
    raise ValueError(f"Unknown model: {name}")
