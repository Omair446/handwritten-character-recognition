import torch

from hcr.benchmark import measure_latency
from hcr.model import CharNet, predict_proba


def test_predict_proba_rows_sum_to_one():
    model = CharNet(num_classes=47).eval()
    images = torch.randint(0, 256, (5, 28, 28), dtype=torch.uint8)
    probs = predict_proba(model, images, mean=0.17, std=0.33, batch_size=2)
    assert probs.shape == (5, 47)
    assert torch.allclose(probs.sum(dim=1), torch.ones(5))


def test_latency_report():
    report = measure_latency(CharNet(num_classes=47), torch.device("cpu"), batch_size=8)
    assert report["single_ms"] > 0 and report["batch_ms"] > 0
    assert report["images_per_second"] > 0
    assert report["batch_size"] == 8
