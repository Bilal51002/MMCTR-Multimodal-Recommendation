import torch
from torch import nn

class ContrastiveMultimodalAutoencoder(nn.Module):

    def __init__(self, latent_dim=128):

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

        self.fusion = nn.Sequential(
            nn.Linear(latent_dim * 2, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, latent_dim)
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

    def project(self, text, image):

        h_text = self.text_encoder(text)
        h_image = self.image_encoder(image)

        return h_text, h_image

    def encode(self, text, image):

        h_text, h_image = self.project(
            text, image
        )

        z = self.fusion(
            torch.cat([h_text, h_image], dim=1)
        )

        return z

    def forward(self, text, image):

        h_text, h_image = self.project(
            text, image
        )

        z = self.fusion(
            torch.cat([h_text, h_image], dim=1)
        )

        text_rec = self.text_decoder(z)
        image_rec = self.image_decoder(z)

        return (
            z,
            text_rec,
            image_rec,
            h_text,
            h_image
        )
