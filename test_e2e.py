import torch
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
sys.path.append(os.path.dirname(__file__))

from models.mlp import EinMLP
from models.cnn import EinCNN
from models.transformer import EinTransformer

def test_mlp():
    print("Testing EinMLP...")
    model = EinMLP(input_dim=10, hidden_dims=[64, 32], output_dim=5)
    x = torch.randn(4, 10)
    out = model(x)
    assert out.shape == (4, 5)
    print("EinMLP Test Passed!")

def test_cnn():
    print("Testing EinCNN...")
    model = EinCNN(in_channels=3, num_classes=10)
    x = torch.randn(2, 3, 28, 28)
    out = model(x)
    assert out.shape == (2, 10)
    print("EinCNN Test Passed!")

def test_transformer():
    print("Testing EinTransformer...")
    model = EinTransformer(num_layers=2, d_model=64, n_heads=4, d_ff=128, vocab_size=1000)
    idx = torch.randint(0, 1000, (2, 16))
    out = model(idx)
    assert out.shape == (2, 16, 1000)
    print("EinTransformer Test Passed!")

if __name__ == "__main__":
    test_mlp()
    test_cnn()
    test_transformer()
    print("All tests passed successfully!")
