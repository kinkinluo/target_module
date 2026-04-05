import torch

from src.models.fusion import MeanModalFusion, MultiModalFusion


def test_multimodal_fusion_shapes():
    fusion = MultiModalFusion(input_dim=16, num_modalities=3, hidden_dim=32, num_heads=4)
    x = torch.randn(5, 3, 16)
    output = fusion(x)
    assert output.fused.shape == (5, 32)
    assert output.modal_tokens.shape == (5, 3, 32)


def test_mean_modal_fusion_shapes():
    fusion = MeanModalFusion(input_dim=16, num_modalities=3, hidden_dim=32)
    x = torch.randn(5, 3, 16)
    output = fusion(x)
    assert output.fused.shape == (5, 32)
    assert output.modal_tokens.shape == (5, 3, 32)
