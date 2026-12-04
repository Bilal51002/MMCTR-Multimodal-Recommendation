import torch
from torch import nn

class MultimodalAutoencoder(nn.Module):

    def __init__(self, latent_dim=128):
        super().__init__()

        # Encodeur textuel
        self.text_encoder = nn.Sequential(
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256)
        )

        # Encodeur visuel
        self.image_encoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 256)
        )

        # Fusion multimodale
        self.fusion = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, latent_dim)
        )

        # Décodeur textuel
        self.text_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 768)
        )

        # Décodeur visuel
        self.image_decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1024)
        )

    def encode(self, text, image):

        text_features = self.text_encoder(text)
        image_features = self.image_encoder(image)

        combined = torch.cat(
            [text_features, image_features],
            dim=1
        )

        z = self.fusion(combined)

        return z

    def forward(self, text, image):

        z = self.encode(text, image)

        text_reconstructed = self.text_decoder(z)
        image_reconstructed = self.image_decoder(z)

        return z, text_reconstructed, image_reconstructed
