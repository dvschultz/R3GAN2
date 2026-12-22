from types import SimpleNamespace

import numpy as np
import pytest
import torch

import evaluate_run


@pytest.mark.parametrize('kernels, resolution, expected_batches', [
    (True, 1024, [[i, i + 1] for i in range(1, 17, 2)] + [[17, 17]]),
    (True, 256, [list(range(1, 17)), [17]]),
    (False, 1024, [list(range(1, 17)), [17]]),
])
def test_magnitude_microbatches(monkeypatch, kernels, resolution, expected_batches):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.img_resolution = resolution
            self.Model = torch.nn.Identity()

    batches = {'G': [], 'D': []}

    def collect(tag):
        def features(model, inputs, labels):
            values = inputs.flatten()
            assert torch.equal(values, labels.flatten())
            batches[tag].append(values.tolist())
            yield values.reshape(-1, 1, 1, 1)
        return features

    values = np.arange(1, 18, dtype=np.float32).reshape(-1, 1)
    bank = SimpleNamespace(
        details=SimpleNamespace(num_blocks=2, block_size=16, global_batch_size=17),
        real_img=values, labels=values, z=values,
        generator_seeds=[0, 1], discriminator_seeds=[2, 3],
    )
    monkeypatch.setattr(evaluate_run, '_USE_KERNELS', kernels)
    monkeypatch.setattr(evaluate_run, '_install_eval_kernels', lambda *models: None)
    monkeypatch.setattr(evaluate_run, 'CollectGeneratorFeatures', collect('G'))
    monkeypatch.setattr(evaluate_run, 'CollectDiscriminatorFeatures', collect('D'))

    results = evaluate_run._compute_magnitude(Model(), Model(), bank, rank=0, num_gpus=1, device='cpu')

    assert batches == {'G': expected_batches, 'D': expected_batches}
    assert results == {f'Magnitude{tag}/{mode}/1': 9.0 for tag in ('G', 'D') for mode in ('avg', 'max')}
