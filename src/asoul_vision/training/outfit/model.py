"""DINOv3 joint member/outfit classifier with a foreground-weighted patch pool."""

import torch
from torch import nn
from transformers import AutoModel

from . import GRID, SIDE


class OutfitClassifier(nn.Module):
    def __init__(self, backbone, pairs):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, local_files_only=True, attn_implementation="sdpa")
        cfg = self.encoder.config
        if (
            cfg.model_type != "dinov3_vit"
            or cfg.patch_size * GRID != SIDE
            or (cfg.hidden_size, cfg.num_hidden_layers) not in ((768, 12), (1024, 24))
        ):
            raise ValueError("Expected DINOv3 ViT-B/16 or ViT-L/16")
        self.first_patch = 1 + cfg.num_register_tokens
        width = cfg.hidden_size
        self.encoder.eval()
        cos, sin = self.encoder.rope_embeddings(torch.zeros(1, 3, SIDE, SIDE))
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None], persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None], persistent=False)
        self.foreground = nn.Linear(width, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * width),
            nn.Linear(2 * width, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(512, len(pairs)),
        )

    def encode(self, rgb):
        image = (rgb.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
        tokens = self.encoder.embeddings(image)
        position = self.cos.to(tokens.dtype), self.sin.to(tokens.dtype)
        for block in self.encoder.layer:
            tokens = block(tokens, position_embeddings=position)
        tokens = self.encoder.norm(tokens)
        return tokens[:, 0], tokens[:, self.first_patch :]

    def pool(self, cls, patches):
        foreground = self.foreground(patches).squeeze(-1)
        weights = foreground.sigmoid().unsqueeze(-1)
        pooled = (patches * weights).sum(1) / weights.sum(1).clamp_min(0.001)
        return torch.cat([cls, pooled], dim=1), foreground

    def classify(self, cls, patches):
        appearance, foreground = self.pool(cls, patches)
        return self.head(appearance), foreground

    def forward(self, rgb):
        return self.classify(*self.encode(rgb))[0]
