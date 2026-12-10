import numpy as np
import pytest
import torch
from vsr_project.dense_routers import DenseMetricRouter, WEIGHTS, encode_pairs, predict_weights


def test_dense_candidates_and_independent_parameters():
    a, b = DenseMetricRouter(), DenseMetricRouter()
    assert not {p.data_ptr() for p in a.parameters()} & {p.data_ptr() for p in b.parameters()}
    x = torch.rand(2, 18, 32, 40)
    scores = a(x)
    assert scores.shape == (2, 11, 32, 40)
    assert torch.count_nonzero(scores[:, 0]) == 0
    scores[:, 1:].sum().backward()
    assert a.net[-2].weight.grad.abs().sum() > 0
    assert b.net[-2].weight.grad is None
    with pytest.raises(ValueError):
        a(torch.rand(1, 18, 31, 40))


def test_selected_weights_follow_dense_scores_and_mean_identity():
    class FixedScores(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros(len(x), 11, *x.shape[-2:])
            out[:, 3, :, :4] = 1
            out[:, 8, :, 4:] = 1
            return out
    weights = predict_weights(FixedScores(), np.zeros((6, 18, 8, 8), np.float32), torch.device('cpu'))
    assert np.all(weights[:, :4] == WEIGHTS[3])
    assert np.all(weights[:, 4:] == WEIGHTS[8])
    s, g = np.zeros((8, 8, 3)), np.ones((8, 8, 3))
    a, b = weights[..., None], weights[::-1, ::-1, None]
    np.testing.assert_allclose(s+(a+b)/2*(g-s), ((s+a*(g-s))+(s+b*(g-s)))/2)


def test_input_temporal_order_without_ground_truth():
    up = np.broadcast_to(np.arange(7, dtype=np.float32)[:, None, None, None], (7, 8, 8, 3)).copy()
    encoded = encode_pairs(up, up+10, up+20)
    assert encoded.shape == (6, 18, 8, 8)
    np.testing.assert_array_equal(encoded[0, ::3, 0, 0], [1, 0, 11, 21, 10, 20])
