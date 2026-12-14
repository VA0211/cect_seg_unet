"""Models for the controlled comparison of revision 2.

Tier 1 (encoder effect): the same UNet3+ decoder on top of different ImageNet-pretrained encoders, all at the same
input size (256 x 256) and trained with the same pipeline.
Tier 2 (decoder effect): the same ResNet-50 encoder with a UNet or a UNet3+ decoder, plus a vanilla UNet trained
from scratch.
Ablation: CBAM / SE in the decoder blocks and ASPP at the bottleneck of ResNet-50 UNet3+.

build_model('unet3plus', 'resnet50', decoder_attn='cbam', aspp=True) reproduces the layout of
Resnet50_Unet3plus_attn (networks/unet3plus.py) for a 5-level encoder.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.unet3plus import ConvBlock, ASPP

# Speed options (set by train_cv.py / bench_speed.py). The bilinear upsampling backward uses atomic adds that are
# very slow in float16 on T4 GPUs; UPSAMPLE_FP32 runs the upsampling in float32 (same result up to rounding).
UPSAMPLE_FP32 = False


def up(x, size):
    if UPSAMPLE_FP32 and x.dtype != torch.float32:
        return F.interpolate(x.float(), size=size, mode='bilinear', align_corners=False).to(x.dtype)
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


def down(x, size):
    """Max pooling to `size`; identical to adaptive_max_pool2d when the sizes divide, but a faster kernel."""
    h, w = x.shape[2:]
    if h % size[0] == 0 and w % size[1] == 0:
        k = (h // size[0], w // size[1])
        return F.max_pool2d(x, k, k)
    return F.adaptive_max_pool2d(x, size)


# name -> (timm model name, extra kwargs). All encoders take a 1-channel input: timm sums the pretrained RGB
# filters of the first layer (the same as repeating the grey image three times).
TIMM_ENCODERS = {
    'resnet50': ('resnet50.tv_in1k', {}),                       # torchvision ImageNet weights, 5 levels (stride 2..32)
    'efficientnet_b3': ('efficientnet_b3.ra2_in1k', {}),        # 5 levels (stride 2..32)
    # Swin-T at 256 x 256: window 8 so that every stage (64, 32, 16, 8) is divisible by the window; timm resizes the
    # pretrained relative position bias tables (7 -> 8). 4 levels (stride 4..32).
    'swin_tiny': ('swin_tiny_patch4_window7_224.ms_in1k', {'img_size': 256, 'window_size': 8}),
    'swinv2_tiny': ('swinv2_tiny_window8_256.ms_in1k', {}),     # native 256 x 256
    'convnext_tiny': ('convnext_tiny.fb_in1k', {}),
}


class TimmEncoder(nn.Module):
    def __init__(self, name, pretrained=True, in_ch=1):
        super().__init__()
        import timm
        tname, kw = TIMM_ENCODERS[name]
        self.net = timm.create_model(tname, features_only=True, pretrained=pretrained, in_chans=in_ch, **kw)
        self.channels = list(self.net.feature_info.channels())
        self.reductions = list(self.net.feature_info.reduction())

    def forward(self, x):
        feats = self.net(x)
        # transformer encoders return NHWC feature maps
        return [f.permute(0, 3, 1, 2).contiguous() if f.shape[1] != c and f.shape[-1] == c else f
                for f, c in zip(feats, self.channels)]


class MambaVisionEncoder(nn.Module):
    """MambaVision-T (NVIDIA, Hugging Face hub). Needs mamba_ssm kernels. Fine-tuned like the other encoders
    (in revision 1, MambaUNet3plus kept this encoder frozen)."""

    def __init__(self, pretrained=True, ckpt='nvidia/MambaVision-T-1K'):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        if pretrained:
            self.net = AutoModel.from_pretrained(ckpt, trust_remote_code=True)
        else:
            self.net = AutoModel.from_config(AutoConfig.from_pretrained(ckpt, trust_remote_code=True),
                                             trust_remote_code=True)
        self.channels = [80, 160, 320, 640]
        self.reductions = [4, 8, 16, 32]

    def forward(self, x):
        _, feats = self.net(x.repeat(1, 3, 1, 1))
        return list(feats)


def build_encoder(name, pretrained=True):
    if name == 'mambavision_t':
        return MambaVisionEncoder(pretrained)
    return TimmEncoder(name, pretrained)


class UNet3PlusHead(nn.Module):
    """Full-scale skip decoder of UNet3+ for L encoder levels (L = 4 or 5).

    Decoder stage i (i = L-1 .. 1) concatenates L inputs brought to the size of level i: max-pooled shallower
    encoder features (levels < i), the encoder feature of level i, upsampled deeper decoder outputs (levels i+1 .. L-1)
    and the upsampled deepest encoder feature (level L). Every input is first reduced to f channels.
    """

    def __init__(self, enc_channels, num_classes=2, f=64, decoder_attn=None, aspp=False, attn_reduction=16):
        super().__init__()
        L = self.L = len(enc_channels)
        self.reduce = nn.ModuleList([ConvBlock(c, f) for c in enc_channels])
        self.aspp = ASPP(f, f) if aspp else nn.Identity()

        def D(cin, cout):
            return ConvBlock(cin, cout, attn=decoder_attn, reduction=attn_reduction)

        self.branch = nn.ModuleDict()
        self.fuse = nn.ModuleDict()
        for i in range(L - 1, 0, -1):            # 1-based decoder level
            for j in range(1, L + 1):
                is_dec = i < j < L               # deeper decoder output (f*L channels)
                self.branch[f'{i}_{j}'] = D(f * L if is_dec else f, f)
            self.fuse[str(i)] = D(f * L, f * L)
        self.out_conv = nn.Conv2d(f * L, num_classes, 3, padding=1)

    def forward(self, feats, out_size):
        L = self.L
        e = [None] + [r(x) for r, x in zip(self.reduce, feats)]   # 1-based
        e[L] = self.aspp(e[L])
        d = {}
        for i in range(L - 1, 0, -1):
            size = e[i].shape[2:]
            parts = []
            for j in range(1, L + 1):
                if j < i:
                    x = down(e[j], size)
                elif j == i:
                    x = e[i]
                else:
                    src = d[j] if j < L else e[L]
                    x = up(src, size)
                parts.append(self.branch[f'{i}_{j}'](x))
            d[i] = self.fuse[str(i)](torch.cat(parts, 1))
        out = self.out_conv(d[1])
        return up(out, out_size)


class UNetHead(nn.Module):
    """Classic UNet decoder: upsample, concatenate the skip feature of the same level, two 3x3 conv blocks."""

    def __init__(self, enc_channels, num_classes=2, dec_channels=(256, 128, 64, 32)):
        super().__init__()
        L = len(enc_channels)
        dec_channels = list(dec_channels)[:L - 1]
        self.blocks = nn.ModuleList()
        cin = enc_channels[-1]
        for k, cout in enumerate(dec_channels):
            skip = enc_channels[L - 2 - k]
            self.blocks.append(nn.Sequential(ConvBlock(cin + skip, cout), ConvBlock(cout, cout)))
            cin = cout
        self.out_conv = nn.Conv2d(cin, num_classes, 3, padding=1)

    def forward(self, feats, out_size):
        x = feats[-1]
        for k, blk in enumerate(self.blocks):
            skip = feats[len(feats) - 2 - k]
            x = up(x, skip.shape[2:])
            x = blk(torch.cat([x, skip], 1))
        out = self.out_conv(x)
        return up(out, out_size)


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, head):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, x):
        return self.head(self.encoder(x), x.shape[2:])


def build_model(arch, encoder='resnet50', num_classes=2, decoder_attn=None, aspp=False, pretrained=True):
    """arch: unet3plus | unet (pretrained encoder + UNet decoder) | vanilla_unet (UNet from scratch, revision 1)."""
    if decoder_attn in (None, '', 'none'):
        decoder_attn = None
    if arch == 'vanilla_unet':
        from networks.unet import UNet
        return UNet(in_chns=1, class_num=num_classes)
    enc = build_encoder(encoder, pretrained)
    if arch == 'unet3plus':
        head = UNet3PlusHead(enc.channels, num_classes, decoder_attn=decoder_attn, aspp=aspp)
    elif arch == 'unet':
        assert decoder_attn is None and not aspp, 'attention/ASPP are only implemented for the UNet3+ decoder'
        head = UNetHead(enc.channels, num_classes)
    else:
        raise ValueError(arch)
    return EncoderDecoder(enc, head)
