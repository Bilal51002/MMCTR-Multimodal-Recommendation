import torch
from torch import nn

class AttentionMultimodalAutoencoder(nn.Module):

    def __init__(self, latent_dim=128, num_heads=4):

        super().__init__()

        self.text_encoder = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim)
        )

        self.image_encoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim)
        )

        self.modality_embedding = nn.Parameter(
            torch.zeros(1, 2, latent_dim)
        )

        nn.init.normal_(
            self.modality_embedding,
            std=0.02
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True
        )

        self.norm = nn.LayerNorm(latent_dim)

        self.fusion = nn.Linear(
            latent_dim,
            latent_dim
        )

        self.text_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 768)
        )

        self.image_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1024)
        )

    def encode(self, text, image, return_attention=False):

        h_text = self.text_encoder(text)
        h_image = self.image_encoder(image)

        tokens = torch.stack(
            [h_text, h_image],
            dim=1
        )

        tokens = tokens + self.modality_embedding

        attended, weights = self.attention(
            tokens,
            tokens,
            tokens,
            need_weights=return_attention,
            average_attn_weights=False
        )

        tokens = self.norm(tokens + attended)

        z = self.fusion(
            tokens.mean(dim=1)
        )

        if return_attention:
            return z, weights

        return z

    def forward(self, text, image):

        z = self.encode(text, image)

        text_rec = self.text_decoder(z)
        image_rec = self.image_decoder(z)

        return z, text_rec, image_rec
