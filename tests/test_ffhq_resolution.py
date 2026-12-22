import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'R3GAN2-didactic'


@pytest.mark.parametrize('tree', [ROOT, REFERENCE], ids=['cuda', 'reference'])
@pytest.mark.parametrize('resolution, stages', [(256, 6), (1024, 8), (512, None)])
def test_ffhq_resolution(tmp_path, tree, resolution, stages):
    data = tmp_path / 'dataset'
    data.mkdir()
    Image.new('RGB', (resolution, resolution)).save(data / 'sample.png')
    run = subprocess.run(
        [sys.executable, 'train.py', '--dry-run', '--preset=FFHQ', '--gpus=8',
         '--batch=256', '--data', str(data), '--outdir', str(tmp_path / 'runs')],
        cwd=tree, capture_output=True, text=True,
    )

    if stages is None:
        assert run.returncode != 0
        assert '--preset=FFHQ supports 256x256 datasets and 1024x1024 RGB datasets.' in run.stderr
        return

    assert run.returncode == 0, run.stderr
    options, _ = json.JSONDecoder().raw_decode(run.stdout.split('Training options:', 1)[1].lstrip())
    g_widths = options['G_kwargs']['WidthPerStage']
    assert options['training_set_kwargs']['resolution'] == resolution
    assert len(g_widths) == stages
    assert options['D_kwargs']['WidthPerStage'] == g_widths[::-1]
    for key in ('G_kwargs', 'D_kwargs'):
        assert options[key]['BlocksPerStage'] == [['FFN', 'FFN']] * stages
    expected_batch = 2 if tree == ROOT and resolution == 1024 else 32
    assert options['g_batch_gpu'] == options['d_batch_gpu'] == expected_batch

    if resolution == 1024:
        run = subprocess.run(
            [sys.executable, '-c', """
import json
import sys

import torch
from dnnlib.util import construct_class_by_name

torch.set_num_threads(4)
options = json.load(sys.stdin)
common = dict(c_dim=0, img_resolution=options['training_set_kwargs']['resolution'], img_channels=3)
G = construct_class_by_name(**options['G_kwargs'], **common).eval()
D = construct_class_by_name(**options['D_kwargs'], **common).eval()
if sys.argv[1] == 'reference':
    with torch.inference_mode():
        labels = torch.zeros(1, G.c_dim)
        images = G(torch.zeros(1, G.z_dim), labels)
        assert images.shape == (1, 3, 1024, 1024), images.shape
        scores = D(images, labels)
        assert scores.shape == (1,) and torch.isfinite(scores).all(), scores
else:
    from R3GAN2.kernels.contract import ffn_capability, resample_capability, headconv_capability
    from R3GAN2.kernels.install import training_requirements

    blocks, resamplers, heads = training_requirements(G, D, options['g_batch_gpu'], options['d_batch_gpu'])
    assert max(spec.res for spec in blocks.values()) == 1024
    for spec in blocks.values():
        ffn_capability(spec)
    for spec in resamplers:
        resample_capability(spec)
    for spec in heads:
        headconv_capability(spec)
""", 'reference' if tree == REFERENCE else 'cuda'],
            input=json.dumps(options), cwd=tree, capture_output=True, text=True,
        )
        assert run.returncode == 0, run.stderr
