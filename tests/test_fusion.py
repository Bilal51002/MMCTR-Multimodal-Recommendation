import torch
import pytest

from src.models import (
    MultimodalAutoencoder,
    GatedMultimodalAutoencoder,
    AttentionMultimodalAutoencoder,
    ContrastiveMultimodalAutoencoder
)


@pytest.mark.parametrize("model_class", [
    MultimodalAutoencoder,
    GatedMultimodalAutoencoder,
    AttentionMultimodalAutoencoder,
    ContrastiveMultimodalAutoencoder
])
def test_fusion_model(model_class):

    torch.manual_seed(42)

    model = model_class()
    model.eval()

    text = torch.randn(8, 768)
    image = torch.randn(8, 1024)

    with torch.no_grad():
        z = model.encode(text, image)

    assert z.shape == (8, 128)
    assert torch.isfinite(z).all()
