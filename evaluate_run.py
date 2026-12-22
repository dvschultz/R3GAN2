#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT AND LicenseRef-NVIDIA-StyleGAN3
# MIT, except the functions marked below.
#
# setup_snapshot_image_grid, save_image_grid, get_feature_detector_name, get_feature_detector (and its cache),
# FeatureStats and the file-based torch.distributed set-up in _init_distributed are adapted from NVIDIA's StyleGAN3
# and remain under its NVIDIA Source Code License (LICENSE-NVIDIA-StyleGAN3.txt): non-commercial use only. Its notice:
#
# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Evaluate a training run: FID, magnitudes and sample grids for every snapshot in its directory.

Runs beside training (or after it), resuming where it left off: each snapshot is evaluated once.

Scans run_dir/snapshots/network-snapshot-*.pkl and evaluates fid50k_full for
the requested EMA stds using exactly 50,000 generated images and the full
real dataset specified by --data. All stochastic evaluation inputs are tied
to global sample/block IDs so every checkpoint and EMA receives the same
inputs. The script also evaluates per-stage G/D magnitude statistics and
regenerates one compact TensorBoard event file from the JSONL records.

Outputs:
  fid50k_full_ema_<std>.jsonl   one file per requested EMA std
  magnitude.jsonl               one line per evaluated checkpoint
  samples/samples_ema_<std>.jsonl one file per evaluated sample EMA
  events.out.tfevents.*.evaluate_run  compact TensorBoard view
  evaluate_run_cache/             versioned reusable sample/FID/magnitude caches
"""

import argparse
import contextlib
import copy
import glob
import hashlib
import inspect
import itertools
import json
import os
import pickle
import random
import re
import shutil
import sys
import tempfile
import time
import uuid

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

import dnnlib
import legacy
from torch_utils import misc

_EVAL_PROTOCOL_VERSION = 'deterministic-global-blocks-v1'
_CACHE_VERSION = 'evaluate-run-cache-v3'
_MAGNITUDE_BLOCK_SIZE = 16
_SEED_MASK = (1 << 63) - 1
_CACHE_REQUIRED_FILES = {
    'sample_bank': ('details.json', 'z.npy', 'c.npy', 'real_images.npy', 'grid_indices.npy', 'generator_seeds.npy', 'decoder_seeds.npy'),
    'fid_bank': ('details.json', 'z.npy', 'c.npy', 'label_indices.npy', 'generator_seeds.npy', 'decoder_seeds.npy'),
    'fid_real_stats': ('details.json', 'mu.npy', 'cov.npy'),
    'magnitude_inputs': ('details.json', 'real_img.npy', 'labels.npy', 'z.npy', 'global_indices.npy', 'generator_seeds.npy', 'discriminator_seeds.npy'),
}

#----------------------------------------------------------------------------

_USE_KERNELS = False  # set per process by _use_model_code (not --reference)


def _use_model_code(kernels):
    # Load snapshots with the chosen model code: this repository's root (CUDA kernels, the default) or, with --reference,
    # R3GAN2-didactic (plain PyTorch). It must come first on the import path before any snapshot is unpickled, since
    # the snapshot's classes load from whichever R3GAN2 and training packages come first. As evaluate_checkpoint.py.
    global _USE_KERNELS
    _USE_KERNELS = bool(kernels)
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here if kernels else os.path.join(here, 'R3GAN2-didactic'))
    # MONKEY PATCHES for --reference (see the MONKEY PATCHES block in evaluate_checkpoint.py): R3GAN2-didactic/ is kept
    # exactly as its authors wrote it, so its model is adapted at run time, in this process only. Large batches are
    # sampled in chunks (FFHQ on a 24 GB GPU) and the VAE loads with this repository's training/encoders.py (pinned
    # revision). The noise stays on the GPU, as this training-time evaluator has always drawn it.
    if not kernels:
        import importlib.util
        spec = importlib.util.spec_from_file_location('evaluate_checkpoint', os.path.join(here, 'evaluate_checkpoint.py'))
        ev = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ev)
        ev.patch_reference_model(noise_on_cpu=False)
        ev.use_root_encoders()


def _install_eval_kernels(*models):
    # The public installer requires a G/D pair; evaluation also needs G alone. A no-op with --reference.
    if not _USE_KERNELS:
        return
    from R3GAN2.kernels import api, install
    try:  # preflight builds the kernels for this GPU
        blocks = {}
        specs = []
        for model in models:
            ffn, resamplers, heads = install._requirements(model, None)
            blocks.update(ffn)
            specs.extend([spec for _, spec in ffn] + resamplers + heads)
        plan = install._plan(models, blocks)
        for obj, name, value in install._precision_settings():
            setattr(obj, name, value)
        api.preflight(install._device_of([install._unwrap(model) for model in models]),
                      tuple(dict.fromkeys(specs)))
    except RuntimeError as error:  # an unsupported GPU or model, no CUTLASS or nvcc, a failed build
        raise RuntimeError(f'The CUDA kernels cannot run here ({error}). Add --reference to run the plain PyTorch '
                           'model code instead (slower).') from error
    install._commit(plan)

#----------------------------------------------------------------------------

def _stable_seed(base_seed, stream_name, index=0):
    payload = f'{_EVAL_PROTOCOL_VERSION}|{int(base_seed)}|{stream_name}|{int(index)}'.encode('utf-8')
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), 'little') & _SEED_MASK

#----------------------------------------------------------------------------

@contextlib.contextmanager
def _deterministic_rng(seed, device=None):
    """Temporarily seed Python, NumPy, CPU Torch, and one CUDA device."""
    seed = int(seed) & _SEED_MASK
    py_state = random.getstate()
    np_state = np.random.get_state()
    cuda_devices = []
    if device is not None and torch.device(device).type == 'cuda':
        device_index = torch.device(device).index
        if device_index is None:
            device_index = torch.cuda.current_device()
        cuda_devices = [int(device_index)]
    try:
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            random.seed(seed)
            np.random.seed(seed & 0xffffffff)
            torch.random.default_generator.manual_seed(seed)
            for device_index in cuda_devices:
                torch.cuda.default_generators[device_index].manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)

#----------------------------------------------------------------------------

def _cpu_randn(shape, seed, dtype=torch.float32):
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(seed) & _SEED_MASK)
    return torch.randn(shape, generator=gen, dtype=dtype)

#----------------------------------------------------------------------------

def _make_eval_set_kwargs(path):
    return dnnlib.EasyDict(
        class_name='training.dataset.ImageFolderDataset',
        path=os.path.abspath(os.path.expanduser(path)),
        use_labels=True,
        max_size=None,
        xflip=False,
    )

#----------------------------------------------------------------------------

def _encoder_kwargs_for_decode(encoder_kwargs, batch_size):
    """Override VAE decode batching only when the encoder accepts batch_size."""
    kwargs = dnnlib.EasyDict(copy.deepcopy(dict(encoder_kwargs)))
    class_name = str(kwargs.get('class_name', ''))
    accepts_batch_size = ('batch_size' in kwargs) or class_name.endswith(('StabilityVAEEncoder', 'Flux2VAEEncoder'))
    if not accepts_batch_size and class_name:
        try:
            cls = dnnlib.util.get_obj_by_name(class_name)
            signature = inspect.signature(cls.__init__)
            accepts_batch_size = 'batch_size' in signature.parameters
        except Exception:
            pass
    if accepts_batch_size:
        kwargs.batch_size = int(batch_size)
    return kwargs

#----------------------------------------------------------------------------

def _available_cpu_count():
    candidates = []
    try:
        candidates.append(len(os.sched_getaffinity(0)))
    except Exception:
        pass
    try:
        candidates.append(int(os.environ['SLURM_CPUS_PER_TASK']))
    except Exception:
        pass
    if not candidates:
        count = os.cpu_count()
        if count is not None:
            candidates.append(int(count))
    return min(candidates) if candidates else None

#----------------------------------------------------------------------------

def _resolve_worker_count(requested, num_gpus):
    requested = max(0, int(requested))
    total_cpus = _available_cpu_count()
    if total_cpus is None:
        return requested, None, None
    # Reserve one CPU for each evaluator rank. Any remaining CPUs may be workers.
    max_per_rank = max(0, (int(total_cpus) - int(num_gpus)) // int(num_gpus))
    return min(requested, max_per_rank), total_cpus, max_per_rank

#----------------------------------------------------------------------------

def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'wt') as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(os.path.dirname(path))


#----------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in sorted(obj.items(), key=lambda item: str(item[0]))}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)

#----------------------------------------------------------------------------

def _canonical_json(obj):
    return json.dumps(_jsonable(obj), sort_keys=True, separators=(',', ':'), ensure_ascii=True)

#----------------------------------------------------------------------------

def _cache_key(metadata):
    return hashlib.blake2b(_canonical_json(metadata).encode('utf-8'), digest_size=12).hexdigest()

#----------------------------------------------------------------------------

def _path_identity(path):
    path = os.path.abspath(os.path.expanduser(path))
    identity = dict(path=path)
    try:
        st = os.stat(path)
        identity.update(
            exists=True,
            is_dir=os.path.isdir(path),
            size=int(st.st_size),
            mtime_ns=int(st.st_mtime_ns),
        )
    except OSError:
        identity.update(exists=False)
    return identity

#----------------------------------------------------------------------------

def _cache_root(run_dir):
    return os.path.join(run_dir, 'evaluate_run_cache')

#----------------------------------------------------------------------------

def _cache_component_path(run_dir, component_name, metadata):
    return os.path.join(_cache_root(run_dir), f'{component_name}-{_cache_key(metadata)}')

#----------------------------------------------------------------------------

def _read_json(path):
    with open(path, 'rt') as f:
        return json.load(f)

#----------------------------------------------------------------------------

def _cache_component_valid(path, metadata):
    try:
        if metadata is None or not os.path.isdir(path):
            return False
        if not os.path.isfile(os.path.join(path, 'COMPLETE')):
            return False
        if _read_json(os.path.join(path, 'metadata.json')) != _jsonable(metadata):
            return False
        component = str(metadata.get('component', ''))
        required = _CACHE_REQUIRED_FILES.get(component)
        if required is None:
            return False
        for name in required:
            file_path = os.path.join(path, name)
            if not os.path.isfile(file_path) or os.path.getsize(file_path) <= 0:
                return False
        _validate_cache_component_contents(path, metadata)
        return True
    except Exception:
        return False

#----------------------------------------------------------------------------

def _atomic_save_npy(path, array):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp.{os.getpid()}'
    with open(tmp, 'wb') as f:
        np.save(f, np.asarray(array), allow_pickle=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

#----------------------------------------------------------------------------

def _fsync_file(path):
    with open(path, 'rb') as f:
        os.fsync(f.fileno())

#----------------------------------------------------------------------------

def _finalize_cache_dir(tmp_dir, final_dir, metadata, details=None):
    _atomic_write_json(os.path.join(tmp_dir, 'metadata.json'), _jsonable(metadata))
    if details is not None:
        _atomic_write_json(os.path.join(tmp_dir, 'details.json'), _jsonable(details))
    complete_path = os.path.join(tmp_dir, 'COMPLETE')
    with open(complete_path, 'wt') as f:
        f.write('ok\n')
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(tmp_dir)
    os.makedirs(os.path.dirname(final_dir), exist_ok=True)
    if os.path.isdir(final_dir):
        shutil.rmtree(final_dir)
    elif os.path.exists(final_dir):
        os.remove(final_dir)
    os.replace(tmp_dir, final_dir)
    _fsync_dir(os.path.dirname(final_dir))

#----------------------------------------------------------------------------

def _build_cache_component(final_dir, metadata, builder):
    if _cache_component_valid(final_dir, metadata):
        return False
    os.makedirs(os.path.dirname(final_dir), exist_ok=True)
    tmp_dir = f'{final_dir}.tmp.{os.getpid()}'
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    try:
        details = builder(tmp_dir)
        _finalize_cache_dir(tmp_dir, final_dir, metadata, details=details)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return True

#----------------------------------------------------------------------------

def _load_npy(path, mmap=True):
    return np.load(path, mmap_mode='r' if mmap else None, allow_pickle=False)

#----------------------------------------------------------------------------

def _numpy_slice(array, start=None, end=None):
    value = array if start is None else array[start:end]
    return np.array(value, copy=True)

#----------------------------------------------------------------------------

def _require_shape(name, array, expected):
    actual = tuple(int(x) for x in array.shape)
    expected = tuple(int(x) for x in expected)
    if actual != expected:
        raise RuntimeError(f'Invalid cached {name} shape: expected {expected}, got {actual}')

#----------------------------------------------------------------------------

def _require_dtype(name, array, expected):
    actual = np.dtype(array.dtype)
    expected = np.dtype(expected)
    if actual != expected:
        raise RuntimeError(f'Invalid cached {name} dtype: expected {expected}, got {actual}')

#----------------------------------------------------------------------------

def _load_real_stats_bank(path):
    details = dnnlib.EasyDict(_read_json(os.path.join(path, 'details.json')))
    mu = _load_npy(os.path.join(path, 'mu.npy'))
    cov = _load_npy(os.path.join(path, 'cov.npy'))
    _require_shape('real-stat mean', mu, details.mu_shape)
    _require_shape('real-stat covariance', cov, details.cov_shape)
    _require_dtype('real-stat mean', mu, np.float64)
    _require_dtype('real-stat covariance', cov, np.float64)
    if mu.ndim != 1 or cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] != mu.shape[0]:
        raise RuntimeError(f'Invalid cached real-stat dimensions: mu={mu.shape}, cov={cov.shape}')
    return mu, cov

#----------------------------------------------------------------------------

def _dataset_identity(eval_set_kwargs):
    return dict(
        class_name=str(eval_set_kwargs.class_name),
        path=_path_identity(eval_set_kwargs.path),
        use_labels=bool(eval_set_kwargs.use_labels),
        max_size=eval_set_kwargs.max_size,
        xflip=bool(eval_set_kwargs.xflip),
    )

#----------------------------------------------------------------------------

def _sample_cache_metadata(eval_set_kwargs, G, batch_gen, seed):
    return dict(
        cache_version=_CACHE_VERSION,
        protocol_version=_EVAL_PROTOCOL_VERSION,
        component='sample_bank',
        dataset=_dataset_identity(eval_set_kwargs),
        base_seed=int(seed),
        batch_gen=int(batch_gen),
        z_dim=int(G.z_dim),
        c_dim=int(G.c_dim),
    )

#----------------------------------------------------------------------------

def _fid_bank_cache_metadata(eval_set_kwargs, G, batch_gen, max_items, seed):
    return dict(
        cache_version=_CACHE_VERSION,
        protocol_version=_EVAL_PROTOCOL_VERSION,
        component='fid_bank',
        dataset=_dataset_identity(eval_set_kwargs),
        base_seed=int(seed),
        batch_gen=int(batch_gen),
        max_items=int(max_items),
        z_dim=int(G.z_dim),
        c_dim=int(G.c_dim),
    )

#----------------------------------------------------------------------------

def _real_stats_cache_metadata(eval_set_kwargs):
    return dict(
        cache_version=_CACHE_VERSION,
        component='fid_real_stats',
        dataset=_dataset_identity(eval_set_kwargs),
        detector_url=_DETECTOR_URL,
        detector_kwargs=_DETECTOR_KWARGS,
        capture_mean_cov=True,
        max_items=None,
    )

#----------------------------------------------------------------------------

def _encoder_cache_identity(encoder_kwargs):
    identity = copy.deepcopy(dict(encoder_kwargs))
    identity.pop('batch_size', None)  # Decode batching is an evaluator runtime option.
    for key, value in list(identity.items()):
        if isinstance(value, (str, os.PathLike)) and str(key).lower().endswith('_path'):
            identity[key] = _path_identity(value)
    return _jsonable(identity)

#----------------------------------------------------------------------------

def _training_cache_identity(training_set_kwargs):
    # The training path can be a node-local /dev/shm copy. Exclude only the path;
    # every other dataset option must stay identical across checkpoints.
    identity = _jsonable(dict(training_set_kwargs))
    if isinstance(identity, dict):
        identity.pop('path', None)
    return identity

#----------------------------------------------------------------------------

def _magnitude_cache_metadata(training_set_kwargs, encoder_kwargs, G, global_batch_size, seed):
    # The cached tensors become the source of truth after the first successful
    # construction, so a later job does not need the original node-local path.
    training_identity = _training_cache_identity(training_set_kwargs)
    return dict(
        cache_version=_CACHE_VERSION,
        protocol_version=_EVAL_PROTOCOL_VERSION,
        component='magnitude_inputs',
        training_set_kwargs=training_identity,
        encoder_kwargs=_encoder_cache_identity(encoder_kwargs),
        base_seed=int(seed),
        global_batch_size=int(global_batch_size),
        block_size=int(_MAGNITUDE_BLOCK_SIZE),
        z_dim=int(G.z_dim),
        c_dim=int(G.c_dim),
    )

#----------------------------------------------------------------------------

def _load_sample_bank(path):
    details = dnnlib.EasyDict(_read_json(os.path.join(path, 'details.json')))
    bank = dnnlib.EasyDict(
        path=path,
        details=details,
        z=_load_npy(os.path.join(path, 'z.npy')),
        c=_load_npy(os.path.join(path, 'c.npy')),
        real_images=_load_npy(os.path.join(path, 'real_images.npy')),
        grid_indices=_load_npy(os.path.join(path, 'grid_indices.npy')),
        generator_seeds=_load_npy(os.path.join(path, 'generator_seeds.npy')),
        decoder_seeds=_load_npy(os.path.join(path, 'decoder_seeds.npy')),
    )
    _require_shape('sample z', bank.z, (details.num_samples, details.z_dim))
    _require_shape('sample labels', bank.c, (details.num_samples, details.c_dim))
    _require_shape('sample real images', bank.real_images, details.real_shape)
    _require_shape('sample grid indices', bank.grid_indices, (details.num_samples,))
    _require_shape('sample generator seeds', bank.generator_seeds, (details.num_blocks,))
    _require_shape('sample decoder seeds', bank.decoder_seeds, (details.num_blocks,))
    _require_dtype('sample z', bank.z, np.float32)
    _require_dtype('sample labels', bank.c, np.float32)
    _require_dtype('sample real images', bank.real_images, np.uint8)
    _require_dtype('sample grid indices', bank.grid_indices, np.int64)
    _require_dtype('sample generator seeds', bank.generator_seeds, np.int64)
    _require_dtype('sample decoder seeds', bank.decoder_seeds, np.int64)
    return bank

#----------------------------------------------------------------------------

def _load_fid_bank(path):
    details = dnnlib.EasyDict(_read_json(os.path.join(path, 'details.json')))
    bank = dnnlib.EasyDict(
        path=path,
        details=details,
        z=_load_npy(os.path.join(path, 'z.npy')),
        c=_load_npy(os.path.join(path, 'c.npy')),
        label_indices=_load_npy(os.path.join(path, 'label_indices.npy')),
        generator_seeds=_load_npy(os.path.join(path, 'generator_seeds.npy')),
        decoder_seeds=_load_npy(os.path.join(path, 'decoder_seeds.npy')),
    )
    _require_shape('FID z', bank.z, (details.max_items, details.z_dim))
    _require_shape('FID labels', bank.c, (details.max_items, details.c_dim))
    _require_shape('FID label indices', bank.label_indices, (details.max_items,))
    _require_shape('FID generator seeds', bank.generator_seeds, (details.num_blocks,))
    _require_shape('FID decoder seeds', bank.decoder_seeds, (details.num_blocks,))
    _require_dtype('FID z', bank.z, np.float32)
    _require_dtype('FID labels', bank.c, np.float32)
    _require_dtype('FID label indices', bank.label_indices, np.int64)
    _require_dtype('FID generator seeds', bank.generator_seeds, np.int64)
    _require_dtype('FID decoder seeds', bank.decoder_seeds, np.int64)
    return bank

#----------------------------------------------------------------------------

def _load_magnitude_bank(path):
    details = dnnlib.EasyDict(_read_json(os.path.join(path, 'details.json')))
    bank = dnnlib.EasyDict(
        path=path,
        details=details,
        real_img=_load_npy(os.path.join(path, 'real_img.npy')),
        labels=_load_npy(os.path.join(path, 'labels.npy')),
        z=_load_npy(os.path.join(path, 'z.npy')),
        global_indices=_load_npy(os.path.join(path, 'global_indices.npy')),
        generator_seeds=_load_npy(os.path.join(path, 'generator_seeds.npy')),
        discriminator_seeds=_load_npy(os.path.join(path, 'discriminator_seeds.npy')),
    )
    _require_shape('magnitude real inputs', bank.real_img, details.real_shape)
    _require_shape('magnitude labels', bank.labels, details.labels_shape)
    _require_shape('magnitude z', bank.z, details.z_shape)
    _require_shape('magnitude indices', bank.global_indices, (details.global_batch_size,))
    _require_shape('magnitude generator seeds', bank.generator_seeds, (details.num_blocks,))
    _require_shape('magnitude discriminator seeds', bank.discriminator_seeds, (details.num_blocks,))
    _require_dtype('magnitude real inputs', bank.real_img, np.float32)
    _require_dtype('magnitude labels', bank.labels, np.float32)
    _require_dtype('magnitude z', bank.z, np.float32)
    _require_dtype('magnitude indices', bank.global_indices, np.int64)
    _require_dtype('magnitude generator seeds', bank.generator_seeds, np.int64)
    _require_dtype('magnitude discriminator seeds', bank.discriminator_seeds, np.int64)
    return bank

#----------------------------------------------------------------------------

def _validate_cache_component_contents(path, metadata):
    component = str(metadata['component'])
    details = dnnlib.EasyDict(_read_json(os.path.join(path, 'details.json')))
    if component == 'sample_bank':
        expected = dict(z_dim=int(metadata['z_dim']), c_dim=int(metadata['c_dim']), batch_gen=int(metadata['batch_gen']))
        if any(int(details[key]) != value for key, value in expected.items()):
            raise RuntimeError('Cached sample-bank metadata/details mismatch')
        expected_blocks = (int(details.num_samples) + int(details.batch_gen) - 1) // int(details.batch_gen)
        if int(details.num_blocks) != expected_blocks:
            raise RuntimeError('Cached sample-bank block count is inconsistent')
        _load_sample_bank(path)
        return
    if component == 'fid_bank':
        expected = dict(
            z_dim=int(metadata['z_dim']), c_dim=int(metadata['c_dim']), batch_gen=int(metadata['batch_gen']),
            max_items=int(metadata['max_items']))
        if any(int(details[key]) != value for key, value in expected.items()):
            raise RuntimeError('Cached FID-bank metadata/details mismatch')
        expected_blocks = (int(details.max_items) + int(details.batch_gen) - 1) // int(details.batch_gen)
        if int(details.num_blocks) != expected_blocks:
            raise RuntimeError('Cached FID-bank block count is inconsistent')
        _load_fid_bank(path)
        return
    if component == 'fid_real_stats':
        _load_real_stats_bank(path)
        return
    if component == 'magnitude_inputs':
        expected = dict(
            z_dim=int(metadata['z_dim']), c_dim=int(metadata['c_dim']),
            global_batch_size=int(metadata['global_batch_size']), block_size=int(metadata['block_size']))
        if any(int(details[key]) != value for key, value in expected.items()):
            raise RuntimeError('Cached magnitude-bank metadata/details mismatch')
        expected_blocks = (int(details.global_batch_size) + int(details.block_size) - 1) // int(details.block_size)
        if int(details.num_blocks) != expected_blocks:
            raise RuntimeError('Cached magnitude-bank block count is inconsistent')
        _load_magnitude_bank(path)
        return
    raise RuntimeError(f'Unknown cache component: {component}')

#----------------------------------------------------------------------------

def CollectGeneratorFeatures(Generator, x, y):
    x = torch.cat([x, Generator.EmbeddingLayer(y)], dim=1) if hasattr(Generator, 'EmbeddingLayer') else x
    x = Generator.Head(x)
    f = []

    for Layer, Transition in zip(Generator.MainLayers[:-1], Generator.TransitionLayers):
        x, AccumulatedVariance = Layer(x)
        f += [x * torch.rsqrt(AccumulatedVariance).view(1, -1, 1, 1)]
        x = Transition(x, Gain=torch.rsqrt(AccumulatedVariance))
    x, AccumulatedVariance = Generator.MainLayers[-1](x)
    f += [x * torch.rsqrt(AccumulatedVariance).view(1, -1, 1, 1)]

    return f


def CollectDiscriminatorFeatures(Discriminator, x, y):
    x = Discriminator.ExtractionLayer(x)
    f = []

    for Layer, Transition in zip(Discriminator.MainLayers[:-1], Discriminator.TransitionLayers):
        x, AccumulatedVariance = Layer(x)
        f += [x * torch.rsqrt(AccumulatedVariance).view(1, -1, 1, 1)]
        x = Transition(x, Gain=torch.rsqrt(AccumulatedVariance))
    x, AccumulatedVariance = Discriminator.MainLayers[-1](x)
    f += [x * torch.rsqrt(AccumulatedVariance).view(1, -1, 1, 1)]

    return f


def CollectMagnitude(x, mode='avg'):
    x = x.reshape(x.shape[0], x.shape[1], -1)
    M = x.shape[2]
    x = torch.sqrt(x.square().sum(dim=2) / M)
    if mode == 'avg':
        x = x.mean(dim=1)
    else:
        x = x.max(dim=1)[0]
    return float(x.mean(dim=0))

#----------------------------------------------------------------------------

def _snapshot_kimg(path):
    match = re.search(r'network-snapshot-(\d+)\.pkl$', os.path.basename(str(path)))
    if match is not None:
        return int(match.group(1))
    match = re.fullmatch(r'(\d+)', os.path.basename(str(path)))
    if match is not None:
        return int(match.group(1))
    return None

#----------------------------------------------------------------------------

def _snapshot_relpath(run_dir, snapshot_path):
    return os.path.relpath(snapshot_path, run_dir).replace(os.sep, '/')

#----------------------------------------------------------------------------
def _fsync_dir(path):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

#----------------------------------------------------------------------------

def _append_jsonl_record(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'at') as f:
        f.write(json.dumps(record) + '\n')
        f.flush()
        os.fsync(f.fileno())
    _fsync_dir(os.path.dirname(path))

#----------------------------------------------------------------------------

def _list_snapshots(run_dir):
    snapshot_dir = os.path.join(run_dir, 'snapshots')
    paths = []
    for path in sorted(glob.glob(os.path.join(snapshot_dir, 'network-snapshot-*.pkl'))):
        kimg = _snapshot_kimg(path)
        if kimg is not None:
            paths.append((kimg, path))
    paths.sort(key=lambda item: item[0])
    return paths

#----------------------------------------------------------------------------

def _resolve_start_kimg(checkpoint):
    if checkpoint is None or str(checkpoint).lower() in ['none', '']:
        return None
    kimg = _snapshot_kimg(checkpoint)
    if kimg is None:
        raise RuntimeError(f'Could not parse checkpoint kimg from: {checkpoint}')
    return kimg

#----------------------------------------------------------------------------

def _format_ema_std(ema_std):
    return f'{float(ema_std):.5f}'

#----------------------------------------------------------------------------

def _fid_jsonl_path(run_dir, ema_std):
    return os.path.join(run_dir, f'fid50k_full_ema_{_format_ema_std(ema_std)}.jsonl')

#----------------------------------------------------------------------------

def _magnitude_jsonl_path(run_dir):
    return os.path.join(run_dir, 'magnitude.jsonl')

#----------------------------------------------------------------------------

def _samples_dir(run_dir):
    return os.path.join(run_dir, 'samples')

#----------------------------------------------------------------------------

def _samples_jsonl_path(run_dir, ema_std):
    return os.path.join(_samples_dir(run_dir), f'samples_ema_{_format_ema_std(ema_std)}.jsonl')

#----------------------------------------------------------------------------

def _sample_png_path(run_dir, kimg, ema_std):
    return os.path.join(_samples_dir(run_dir), f'fakes{kimg:09d}_ema_{_format_ema_std(ema_std)}.png')

#----------------------------------------------------------------------------

def _reals_png_path(run_dir):
    return os.path.join(_samples_dir(run_dir), 'reals.png')

#----------------------------------------------------------------------------

def _reals_metadata_path(run_dir):
    return os.path.join(_samples_dir(run_dir), 'reals.json')

#----------------------------------------------------------------------------

def _sample_metric_name(ema_std):
    return f'samples_ema_{_format_ema_std(ema_std)}'

#----------------------------------------------------------------------------

def _fid_metric_name(ema_std):
    return f'fid50k_full_ema_{_format_ema_std(ema_std)}'

#----------------------------------------------------------------------------

def _fid_metric_tag(ema_std):
    return f'Metrics/fid50k_full_ema_{_format_ema_std(ema_std)}'

#----------------------------------------------------------------------------

def _event_globs(run_dir):
    return [os.path.join(run_dir, 'events.out.tfevents.*.evaluate_run')]

#----------------------------------------------------------------------------

def _record_kimg(obj):
    kimg = _snapshot_kimg(obj.get('snapshot_pkl', ''))
    if kimg is not None:
        return kimg
    try:
        return int(obj['cur_nimg']) // 1000
    except Exception:
        pass
    try:
        return int(obj['kimg'])
    except Exception:
        return None

#----------------------------------------------------------------------------

def _metric_record_matches(obj, metric_name):
    return metric_name is None or obj.get('metric') == metric_name

#----------------------------------------------------------------------------

def _evaluated_kimgs(jsonl_path, metric_name=None):
    done = set()
    if not os.path.isfile(jsonl_path):
        return done
    with open(jsonl_path, 'rt') as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not _metric_record_matches(obj, metric_name):
                continue
            kimg = _record_kimg(obj)
            if kimg is not None:
                done.add(int(kimg))
    return done

#----------------------------------------------------------------------------

def _read_fid_points_from_jsonl(run_dir, ema_std):
    metric_name = _fid_metric_name(ema_std)
    path = _fid_jsonl_path(run_dir, ema_std)
    points = {}
    if not os.path.isfile(path):
        return []
    with open(path, 'rt') as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not _metric_record_matches(obj, metric_name):
                continue
            kimg = _record_kimg(obj)
            if kimg is None:
                continue
            try:
                fid = float(obj['results']['fid50k_full'])
            except Exception:
                continue
            points[kimg] = fid # Last valid duplicate wins.
    return sorted(points.items())

#----------------------------------------------------------------------------

def _read_magnitude_points_from_jsonl(run_dir):
    path = _magnitude_jsonl_path(run_dir)
    points = {}
    if not os.path.isfile(path):
        return []
    with open(path, 'rt') as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            kimg = _record_kimg(obj)
            results = obj.get('results', None)
            if kimg is None or not isinstance(results, dict):
                continue
            clean = {}
            for key, value in results.items():
                try:
                    clean[str(key)] = float(value)
                except Exception:
                    pass
            if clean:
                points[kimg] = clean # Last valid duplicate wins.
    return sorted(points.items())

#----------------------------------------------------------------------------

def _rewrite_tensorboard(run_dir, ema_stds):
    # TensorBoard event files are append-only and SummaryWriter creates a new
    # file every process. Keep JSONLs as the source of truth, and regenerate a
    # single event file from all JSONLs each time new data arrives.
    for pattern in _event_globs(run_dir):
        for path in glob.glob(pattern):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    writer = SummaryWriter(run_dir, filename_suffix='.evaluate_run')
    try:
        for ema_std in ema_stds:
            tag = _fid_metric_tag(ema_std)
            for kimg, fid in _read_fid_points_from_jsonl(run_dir, ema_std):
                writer.add_scalar(tag, fid, global_step=kimg)
        for kimg, results in _read_magnitude_points_from_jsonl(run_dir):
            for tag, value in sorted(results.items()):
                writer.add_scalar(tag, value, global_step=kimg)
        writer.flush()
    finally:
        writer.close()

#----------------------------------------------------------------------------


def _append_fid_result(run_dir, ema_std, result_dict, snapshot_pkl, protocol):
    rel_snapshot_pkl = _snapshot_relpath(run_dir, snapshot_pkl)
    path = _fid_jsonl_path(run_dir, ema_std)
    record = dict(result_dict, snapshot_pkl=rel_snapshot_pkl, timestamp=time.time(), protocol=protocol)
    _append_jsonl_record(path, record)

#----------------------------------------------------------------------------


def _append_magnitude_result(run_dir, results, snapshot_pkl, cur_nimg, protocol):
    rel_snapshot_pkl = _snapshot_relpath(run_dir, snapshot_pkl)
    record = dict(
        results=results,
        metric='magnitude',
        num_gpus=None,
        snapshot_pkl=rel_snapshot_pkl,
        cur_nimg=int(cur_nimg),
        timestamp=time.time(),
        protocol=protocol,
    )
    _append_jsonl_record(_magnitude_jsonl_path(run_dir), record)

#----------------------------------------------------------------------------


def _append_sample_result(run_dir, ema_std, snapshot_pkl, cur_nimg, protocol):
    rel_snapshot_pkl = _snapshot_relpath(run_dir, snapshot_pkl)
    rel_sample_png = os.path.relpath(_sample_png_path(run_dir, cur_nimg // 1000, ema_std), run_dir).replace(os.sep, '/')
    record = dict(
        results=dict(sample_png=rel_sample_png),
        metric=_sample_metric_name(ema_std),
        num_gpus=None,
        snapshot_pkl=rel_snapshot_pkl,
        cur_nimg=int(cur_nimg),
        timestamp=time.time(),
        protocol=protocol,
    )
    _append_jsonl_record(_samples_jsonl_path(run_dir, ema_std), record)

#----------------------------------------------------------------------------

def _load_snapshot_payload(snapshot_pkl):
    with dnnlib.util.open_url(snapshot_pkl) as f:
        data = legacy.load_network_pkl(f)
    stds = [float(x) for x in data['stds']]
    if len(stds) != len(data['emas']):
        raise RuntimeError(f'{snapshot_pkl} has mismatched stds ({len(stds)}) and emas ({len(data["emas"])}).')
    base_G = copy.deepcopy(data['G']).eval().requires_grad_(False)
    D = copy.deepcopy(data['D']).eval().requires_grad_(False)
    training_set_kwargs = dnnlib.EasyDict(data['training_set_kwargs'])
    encoder_kwargs = dnnlib.EasyDict(data['encoder_kwargs'])
    cur_nimg = int(data['cur_nimg'])
    ema_state_by_std = {_format_ema_std(std): state for std, state in zip(stds, data['emas'])}
    return base_G, D, ema_state_by_std, stds, training_set_kwargs, encoder_kwargs, cur_nimg

#----------------------------------------------------------------------------


def setup_snapshot_image_grid(training_set, random_seed=0):
    rnd = np.random.RandomState(random_seed)
    gw = np.clip(7680 // training_set.image_shape[2], 7, 32)
    gh = np.clip(4320 // training_set.image_shape[1], 4, 32)

    if not training_set.has_labels:
        all_indices = list(range(len(training_set)))
        rnd.shuffle(all_indices)
        grid_indices = [all_indices[i % len(all_indices)] for i in range(gw * gh)]
    else:
        label_groups = dict()
        for idx in range(len(training_set)):
            label = tuple(training_set.get_details(idx).raw_label.flat[::-1])
            if label not in label_groups:
                label_groups[label] = []
            label_groups[label].append(idx)
        label_order = sorted(label_groups.keys())
        for label in label_order:
            rnd.shuffle(label_groups[label])
        grid_indices = []
        for y in range(gh):
            label = label_order[y % len(label_order)]
            indices = label_groups[label]
            grid_indices += [indices[x % len(indices)] for x in range(gw)]
            label_groups[label] = [indices[(i + gw) % len(indices)] for i in range(len(indices))]

    images, labels = zip(*[training_set[i] for i in grid_indices])
    return (gw, gh), np.stack(images), np.stack(labels), np.asarray(grid_indices, dtype=np.int64)

#----------------------------------------------------------------------------

def save_image_grid(img, fname, grid_size):
    lo, hi = [0, 255]
    img = np.asarray(img, dtype=np.float32)
    img = (img - lo) * (255 / (hi - lo))
    img = np.rint(img).clip(0, 255).astype(np.uint8)

    gw, gh = grid_size
    _N, C, H, W = img.shape
    img = img.reshape([gh, gw, C, H, W])
    img = img.transpose(0, 3, 1, 4, 2)
    img = img.reshape([gh * H, gw * W, C])

    assert C in [1, 3]
    import PIL.Image
    os.makedirs(os.path.dirname(fname), exist_ok=True)
    tmp = f'{fname}.tmp.{os.getpid()}'
    if C == 1:
        PIL.Image.fromarray(img[:, :, 0], 'L').save(tmp, format='PNG')
    if C == 3:
        PIL.Image.fromarray(img, 'RGB').save(tmp, format='PNG')
    with open(tmp, 'rb') as f:
        os.fsync(f.fileno())
    os.replace(tmp, fname)
    _fsync_dir(os.path.dirname(fname))

#----------------------------------------------------------------------------

def _build_sample_cache(cache_dir, eval_set, G, batch_gen, seed):
    grid_seed = int(_stable_seed(seed, 'sample-grid') & 0xffffffff)
    grid_size, real_images, labels, grid_indices = setup_snapshot_image_grid(eval_set, random_seed=grid_seed)
    dataset_labels = np.asarray(labels, dtype=np.float32)
    real_images = np.asarray(real_images, dtype=np.uint8)
    num_samples = int(dataset_labels.shape[0])
    if int(G.c_dim) == 0:
        labels = np.zeros([num_samples, 0], dtype=np.float32)
    else:
        labels = dataset_labels
        if labels.ndim != 2 or int(labels.shape[1]) != int(G.c_dim):
            raise RuntimeError(f'Sample-grid label shape {labels.shape} does not match G.c_dim={G.c_dim}')

    z = np.empty([num_samples, int(G.z_dim)], dtype=np.float32)
    num_blocks = (num_samples + int(batch_gen) - 1) // int(batch_gen)
    generator_seeds = np.empty([num_blocks], dtype=np.int64)
    decoder_seeds = np.empty([num_blocks], dtype=np.int64)
    for block_id, start in enumerate(range(0, num_samples, int(batch_gen))):
        end = min(start + int(batch_gen), num_samples)
        z[start:end] = _cpu_randn([end - start, int(G.z_dim)], _stable_seed(seed, 'sample-z', block_id)).numpy()
        generator_seeds[block_id] = _stable_seed(seed, 'sample-generator-noise', block_id)
        decoder_seeds[block_id] = _stable_seed(seed, 'sample-decoder-noise', block_id)

    _atomic_save_npy(os.path.join(cache_dir, 'z.npy'), z)
    _atomic_save_npy(os.path.join(cache_dir, 'c.npy'), labels)
    _atomic_save_npy(os.path.join(cache_dir, 'real_images.npy'), real_images)
    _atomic_save_npy(os.path.join(cache_dir, 'grid_indices.npy'), grid_indices)
    _atomic_save_npy(os.path.join(cache_dir, 'generator_seeds.npy'), generator_seeds)
    _atomic_save_npy(os.path.join(cache_dir, 'decoder_seeds.npy'), decoder_seeds)
    return dict(
        grid_size=[int(grid_size[0]), int(grid_size[1])],
        grid_seed=grid_seed,
        num_samples=num_samples,
        num_blocks=num_blocks,
        batch_gen=int(batch_gen),
        z_dim=int(G.z_dim),
        c_dim=int(G.c_dim),
        real_shape=list(real_images.shape),
    )

#----------------------------------------------------------------------------

def _build_fid_bank_cache(cache_dir, dataset, G, batch_gen, max_items, seed):
    max_items = int(max_items)
    batch_gen = int(batch_gen)
    z_dim = int(G.z_dim)
    c_dim = int(G.c_dim)
    num_blocks = (max_items + batch_gen - 1) // batch_gen

    z = np.lib.format.open_memmap(os.path.join(cache_dir, 'z.npy'), mode='w+', dtype=np.float32, shape=(max_items, z_dim))
    c = np.lib.format.open_memmap(os.path.join(cache_dir, 'c.npy'), mode='w+', dtype=np.float32, shape=(max_items, c_dim))
    label_indices = np.lib.format.open_memmap(os.path.join(cache_dir, 'label_indices.npy'), mode='w+', dtype=np.int64, shape=(max_items,))
    generator_seeds = np.lib.format.open_memmap(os.path.join(cache_dir, 'generator_seeds.npy'), mode='w+', dtype=np.int64, shape=(num_blocks,))
    decoder_seeds = np.lib.format.open_memmap(os.path.join(cache_dir, 'decoder_seeds.npy'), mode='w+', dtype=np.int64, shape=(num_blocks,))

    for block_id in range(num_blocks):
        start = block_id * batch_gen
        end = min(start + batch_gen, max_items)
        count = end - start
        z[start:end] = _cpu_randn([count, z_dim], _stable_seed(seed, 'fid-z', block_id)).numpy()
        generator_seeds[block_id] = _stable_seed(seed, 'fid-generator-noise', block_id)
        decoder_seeds[block_id] = _stable_seed(seed, 'fid-decoder-noise', block_id)
        if c_dim == 0:
            label_indices[start:end] = -1
        else:
            rng = np.random.RandomState(int(_stable_seed(seed, 'fid-label', block_id)) & 0xffffffff)
            indices = rng.randint(len(dataset), size=count).astype(np.int64)
            labels = np.stack([dataset.get_label(int(index)) for index in indices]).astype(np.float32, copy=False)
            if labels.ndim != 2 or int(labels.shape[1]) != c_dim:
                raise RuntimeError(f'FID label shape {labels.shape} does not match G.c_dim={c_dim}')
            label_indices[start:end] = indices
            c[start:end] = labels

    for array in [z, c, label_indices, generator_seeds, decoder_seeds]:
        array.flush()
    for name in ['z.npy', 'c.npy', 'label_indices.npy', 'generator_seeds.npy', 'decoder_seeds.npy']:
        _fsync_file(os.path.join(cache_dir, name))
    del z, c, label_indices, generator_seeds, decoder_seeds
    return dict(max_items=max_items, batch_gen=batch_gen, num_blocks=num_blocks, z_dim=z_dim, c_dim=c_dim)

#----------------------------------------------------------------------------

def _locate_training_set(training_set_kwargs, train_data):
    # The checkpoint records which dataset it was trained on; where that dataset lives is the user's (--train-data,
    # defaulting to the path recorded at training time). The other kwargs (resolution, labels, ...) still apply.
    kwargs = dnnlib.EasyDict(training_set_kwargs)
    if train_data is not None:
        kwargs.path = train_data
    if not os.path.exists(kwargs.path):
        raise RuntimeError(f'Training dataset not found at {kwargs.path!r} (needed for magnitudes). '
                           f'Pass --train-data PATH, or --no-magnitude to skip magnitudes.')
    return kwargs

#----------------------------------------------------------------------------

def _build_magnitude_cache(cache_dir, training_set_kwargs, encoder_kwargs, G, global_batch_size, seed, device):
    global_batch_size = int(global_batch_size)
    z_dim = int(G.z_dim)
    training_set = dnnlib.util.construct_class_by_name(**training_set_kwargs)
    encoder = dnnlib.util.construct_class_by_name(**encoder_kwargs)  # encode_latents only; the VAE is not initialized.
    sampler_seed = int(_stable_seed(seed, 'magnitude-data') & 0xffffffff)
    sampler = misc.InfiniteSampler(dataset=training_set, rank=0, num_replicas=1, seed=sampler_seed)
    global_indices = np.asarray(list(itertools.islice(iter(sampler), global_batch_size)), dtype=np.int64)
    num_blocks = (global_batch_size + _MAGNITUDE_BLOCK_SIZE - 1) // _MAGNITUDE_BLOCK_SIZE

    real_memmap = None
    labels_memmap = None
    z_memmap = np.lib.format.open_memmap(os.path.join(cache_dir, 'z.npy'), mode='w+', dtype=np.float32, shape=(global_batch_size, z_dim))
    generator_seeds = np.lib.format.open_memmap(os.path.join(cache_dir, 'generator_seeds.npy'), mode='w+', dtype=np.int64, shape=(num_blocks,))
    discriminator_seeds = np.lib.format.open_memmap(os.path.join(cache_dir, 'discriminator_seeds.npy'), mode='w+', dtype=np.int64, shape=(num_blocks,))

    with torch.no_grad():
        for block_id in range(num_blocks):
            start = block_id * _MAGNITUDE_BLOCK_SIZE
            end = min(start + _MAGNITUDE_BLOCK_SIZE, global_batch_size)
            indices = global_indices[start:end]
            images, labels = torch.utils.data.default_collate([training_set[int(index)] for index in indices])
            z_block = _cpu_randn([end - start, z_dim], _stable_seed(seed, 'magnitude-z', block_id))
            with _deterministic_rng(_stable_seed(seed, 'magnitude-encoder-noise', block_id), device):
                real_img = encoder.encode_latents(images.to(device)).detach().cpu()

            real_np = real_img.to(torch.float32).numpy()
            if int(G.c_dim) == 0:
                labels_np = np.zeros([end - start, 0], dtype=np.float32)
            else:
                labels_np = labels.to(torch.float32).numpy()
                if labels_np.ndim != 2 or int(labels_np.shape[1]) != int(G.c_dim):
                    raise RuntimeError(f'Magnitude label shape {labels_np.shape} does not match G.c_dim={G.c_dim}')
            if real_memmap is None:
                real_memmap = np.lib.format.open_memmap(
                    os.path.join(cache_dir, 'real_img.npy'), mode='w+', dtype=real_np.dtype,
                    shape=(global_batch_size, *real_np.shape[1:]))
                labels_memmap = np.lib.format.open_memmap(
                    os.path.join(cache_dir, 'labels.npy'), mode='w+', dtype=labels_np.dtype,
                    shape=(global_batch_size, *labels_np.shape[1:]))
            real_memmap[start:end] = real_np
            labels_memmap[start:end] = labels_np
            z_memmap[start:end] = z_block.numpy()
            generator_seeds[block_id] = _stable_seed(seed, 'magnitude-generator-noise', block_id)
            discriminator_seeds[block_id] = _stable_seed(seed, 'magnitude-discriminator-noise', block_id)

    if real_memmap is None or labels_memmap is None:
        raise RuntimeError('Magnitude cache received no samples')
    for array in [real_memmap, labels_memmap, z_memmap, generator_seeds, discriminator_seeds]:
        array.flush()
    for name in ['real_img.npy', 'labels.npy', 'z.npy', 'generator_seeds.npy', 'discriminator_seeds.npy']:
        _fsync_file(os.path.join(cache_dir, name))
    _atomic_save_npy(os.path.join(cache_dir, 'global_indices.npy'), global_indices)
    details = dict(
        global_batch_size=global_batch_size,
        block_size=int(_MAGNITUDE_BLOCK_SIZE),
        num_blocks=num_blocks,
        real_shape=list(real_memmap.shape),
        labels_shape=list(labels_memmap.shape),
        z_shape=list(z_memmap.shape),
        z_dim=int(G.z_dim),
        c_dim=int(G.c_dim),
    )
    del real_memmap, labels_memmap, z_memmap, generator_seeds, discriminator_seeds
    del training_set, encoder
    return details

#----------------------------------------------------------------------------

def _ensure_reals_png_from_cache(run_dir, sample_bank):
    os.makedirs(_samples_dir(run_dir), exist_ok=True)
    reals_path = _reals_png_path(run_dir)
    metadata_path = _reals_metadata_path(run_dir)
    metadata = dict(
        cache_version=_CACHE_VERSION,
        sample_cache_path=os.path.relpath(sample_bank.path, run_dir).replace(os.sep, '/'),
        grid_size=list(sample_bank.details.grid_size),
        num_samples=int(sample_bank.details.num_samples),
    )
    old_metadata = None
    if os.path.isfile(metadata_path):
        try:
            old_metadata = _read_json(metadata_path)
        except Exception:
            pass
    if os.path.isfile(reals_path) and old_metadata == metadata:
        return
    save_image_grid(
        _numpy_slice(sample_bank.real_images),
        reals_path,
        grid_size=tuple(int(x) for x in sample_bank.details.grid_size),
    )
    _atomic_write_json(metadata_path, metadata)

#----------------------------------------------------------------------------

def _generate_sample_png(base_G, ema_state_by_std, ema_std, sample_bank, encoder, run_dir, cur_nimg, device, batch_gen):
    sample_std_key = _format_ema_std(ema_std)
    G = copy.deepcopy(base_G).eval().requires_grad_(False).to(device)
    G.load_state_dict(ema_state_by_std[sample_std_key], strict=True)
    _install_eval_kernels(G)
    num_samples = int(sample_bank.details.num_samples)
    images = []
    with torch.no_grad():
        for block_id, start in enumerate(range(0, num_samples, int(batch_gen))):
            end = min(start + int(batch_gen), num_samples)
            z = torch.from_numpy(_numpy_slice(sample_bank.z, start, end)).to(device)
            c = torch.from_numpy(_numpy_slice(sample_bank.c, start, end)).to(device)
            with _deterministic_rng(int(sample_bank.generator_seeds[block_id]), device):
                latent = G(z, c)
            with _deterministic_rng(int(sample_bank.decoder_seeds[block_id]), device):
                img = encoder.decode(latent)
            images.append(img.cpu())
    images = torch.cat(images).to(torch.float32).numpy()
    os.makedirs(_samples_dir(run_dir), exist_ok=True)
    save_image_grid(
        images,
        _sample_png_path(run_dir, cur_nimg // 1000, ema_std),
        grid_size=tuple(int(x) for x in sample_bank.details.grid_size),
    )
    del G

#----------------------------------------------------------------------------

def _load_training_options(run_dir):
    path = os.path.join(run_dir, 'training_options.json')
    if not os.path.isfile(path):
        return dnnlib.EasyDict()
    with open(path, 'rt') as f:
        return dnnlib.EasyDict(json.load(f))

#----------------------------------------------------------------------------
def _derive_eval_runtime_options(run_dir):
    opts = _load_training_options(run_dir)
    if 'batch_size' not in opts:
        raise RuntimeError(f'Could not find batch_size in {os.path.join(run_dir, "training_options.json")}')
    batch_size = int(opts.batch_size)
    if batch_size < 1:
        raise RuntimeError(f'Invalid batch_size in training_options.json: {batch_size}')
    return dnnlib.EasyDict(batch_size=batch_size)

#----------------------------------------------------------------------------
# Fast FID: GPU covariance accumulation + torch.linalg.eigh.
# This is the same path validated against the reference CPU-cov/SciPy FID.

_DETECTOR_URL = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl'
_DETECTOR_KWARGS = dict(return_features=True)

def _format_time(seconds):
    return dnnlib.util.format_time(float(seconds))

#----------------------------------------------------------------------------

def _fid_data_loader_kwargs(num_workers):
    kwargs = dict(pin_memory=True, num_workers=int(num_workers))
    if int(num_workers) > 0:
        kwargs.update(prefetch_factor=2)
    return kwargs

#----------------------------------------------------------------------------

def _fid_barrier(fid_opts):
    if fid_opts.num_gpus > 1:
        torch.distributed.barrier()

#----------------------------------------------------------------------------

def _sync_cuda(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

#----------------------------------------------------------------------------

# Inception loading and real-dataset statistics for fid50k_full.
_feature_detector_cache = dict()

def get_feature_detector_name(url):
    return os.path.splitext(url.split('/')[-1])[0]

def get_feature_detector(url, device=torch.device('cpu'), num_gpus=1, rank=0, verbose=False):
    assert 0 <= rank < num_gpus
    key = (url, device)
    if key not in _feature_detector_cache:
        is_leader = (rank == 0)
        if not is_leader and num_gpus > 1:
            torch.distributed.barrier() # leader goes first
        with dnnlib.util.open_url(url, verbose=(verbose and is_leader)) as f:
            _feature_detector_cache[key] = pickle.load(f).eval().requires_grad_(False).to(device)
        if is_leader and num_gpus > 1:
            torch.distributed.barrier() # others follow
    return _feature_detector_cache[key]

#----------------------------------------------------------------------------

class FeatureStats:
    """Accumulate real Inception feature means and covariances in FP64."""
    def __init__(self, max_items=None):
        self.max_items = max_items
        self.num_items = 0
        self.num_features = None
        self.raw_mean = None
        self.raw_cov = None

    def append(self, x):
        x = np.asarray(x, dtype=np.float32)
        assert x.ndim == 2
        if self.max_items is not None:
            if self.num_items >= self.max_items:
                return
            x = x[:self.max_items - self.num_items]

        if self.num_features is None:
            self.num_features = x.shape[1]
            self.raw_mean = np.zeros([self.num_features], dtype=np.float64)
            self.raw_cov = np.zeros([self.num_features, self.num_features], dtype=np.float64)
        else:
            assert x.shape[1] == self.num_features
        self.num_items += x.shape[0]
        x64 = x.astype(np.float64)
        self.raw_mean += x64.sum(axis=0)
        self.raw_cov += x64.T @ x64

    def append_torch(self, x, num_gpus=1, rank=0):
        assert isinstance(x, torch.Tensor) and x.ndim == 2
        assert 0 <= rank < num_gpus
        if num_gpus > 1:
            ys = []
            for src in range(num_gpus):
                y = x.clone()
                torch.distributed.broadcast(y, src=src)
                ys.append(y)
            x = torch.stack(ys, dim=1).flatten(0, 1) # interleave samples
        self.append(x.cpu().numpy())

    def get_mean_cov(self):
        mean = self.raw_mean / self.num_items
        cov = self.raw_cov / self.num_items - np.outer(mean, mean)
        return mean, cov

    def save(self, pkl_file):
        # Preserve the shared gan-metrics cache format.
        with open(pkl_file, 'wb') as f:
            pickle.dump(dict(capture_all=False, capture_mean_cov=True, **self.__dict__), f)

    @staticmethod
    def load(pkl_file):
        with open(pkl_file, 'rb') as f:
            state = pickle.load(f)
        obj = FeatureStats()
        for key in vars(obj):
            setattr(obj, key, state[key])
        return obj

#----------------------------------------------------------------------------

class GpuCovStats:
    def __init__(self, dtype, device):
        self.dtype = dtype
        self.device = device
        self.num_items = 0
        self.raw_sum = None
        self.raw_cov = None

    def _init(self, num_features):
        self.raw_sum = torch.zeros([num_features], dtype=self.dtype, device=self.device)
        self.raw_cov = torch.zeros([num_features, num_features], dtype=self.dtype, device=self.device)

    def append_local(self, features, take):
        if take <= 0:
            return
        x = features[:take]
        if self.raw_sum is None:
            self._init(x.shape[1])
        x = x.to(self.dtype)
        self.num_items += int(x.shape[0])
        self.raw_sum.add_(x.sum(dim=0))
        self.raw_cov.add_(x.t().matmul(x))

    def finalize(self, fid_opts, device):
        # A rank can legitimately receive no blocks when an unusually large
        # canonical generator batch is used. Initialize zero accumulators on
        # such ranks before the distributed reductions.
        local_dim = 0 if self.raw_sum is None else int(self.raw_sum.numel())
        feature_dim = torch.tensor([local_dim], dtype=torch.int64, device=device)
        if fid_opts.num_gpus > 1:
            torch.distributed.all_reduce(feature_dim, op=torch.distributed.ReduceOp.MAX)
        feature_dim = int(feature_dim.item())
        if feature_dim <= 0:
            raise RuntimeError('No generated FID features were collected on any rank')
        if self.raw_sum is None:
            self._init(feature_dim)
        elif int(self.raw_sum.numel()) != feature_dim:
            raise RuntimeError(
                f'Inconsistent generated FID feature dimensions: local={self.raw_sum.numel()}, global={feature_dim}')

        n = torch.tensor([self.num_items], dtype=torch.float64, device=device)
        if fid_opts.num_gpus > 1:
            torch.distributed.all_reduce(n, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(self.raw_sum, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(self.raw_cov, op=torch.distributed.ReduceOp.SUM)
        if float(n.item()) <= 0:
            raise RuntimeError('No generated FID samples were collected')
        mean = self.raw_sum / n
        cov = self.raw_cov / n - torch.outer(mean, mean)
        cov = (cov + cov.t()) * 0.5
        return mean, cov, int(round(float(n.cpu()[0])))

#----------------------------------------------------------------------------

def _get_real_stats_reference_cache(dataset_kwargs, fid_opts, rank, device):
    dataset_kwargs = dnnlib.EasyDict(copy.deepcopy(dict(dataset_kwargs)))
    dataset_kwargs.update(max_size=None, xflip=False)
    dataset = dnnlib.util.construct_class_by_name(**dataset_kwargs)

    # Reuse the external real-stat cache before building the run-local cache.
    cache_file = None
    stats = None
    if not fid_opts.no_cache:
        args = dict(dataset_kwargs=dataset_kwargs, detector_url=_DETECTOR_URL,
                    detector_kwargs=_DETECTOR_KWARGS, stats_kwargs=dict(capture_mean_cov=True))
        md5 = hashlib.md5(repr(sorted(args.items())).encode('utf-8'))
        cache_tag = f'{dataset.name}-{get_feature_detector_name(_DETECTOR_URL)}-{md5.hexdigest()}'
        cache_file = dnnlib.make_cache_dir_path('gan-metrics', cache_tag + '.pkl')
        cache_hit = os.path.isfile(cache_file) if rank == 0 else False
        if fid_opts.num_gpus > 1:
            flag = torch.as_tensor(cache_hit, dtype=torch.float32, device=device)
            torch.distributed.broadcast(flag, src=0)
            cache_hit = (float(flag.cpu()) != 0)
        if cache_hit:
            stats = FeatureStats.load(cache_file)

    if stats is None:
        num_items = len(dataset)
        stats = FeatureStats(max_items=num_items)
        detector = get_feature_detector(
            url=_DETECTOR_URL, device=device, num_gpus=fid_opts.num_gpus, rank=rank)
        # Pad each rank to the same length, then discard padding after interleaving.
        item_subset = [(i * fid_opts.num_gpus + rank) % num_items
                       for i in range((num_items - 1) // fid_opts.num_gpus + 1)]
        with torch.no_grad():
            for images, _labels in torch.utils.data.DataLoader(
                dataset=dataset, sampler=item_subset, batch_size=fid_opts.batch_gpu,
                **_fid_data_loader_kwargs(fid_opts.data_workers),
            ):
                if images.shape[1] == 1:
                    images = images.repeat([1, 3, 1, 1])
                features = detector(images.to(device), **_DETECTOR_KWARGS)
                stats.append_torch(features, num_gpus=fid_opts.num_gpus, rank=rank)

        if cache_file is not None and rank == 0:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            temp_file = cache_file + '.' + uuid.uuid4().hex
            stats.save(temp_file)
            os.replace(temp_file, cache_file)

    mu, cov = stats.get_mean_cov()
    return (
        torch.from_numpy(mu).to(device=device, dtype=torch.float64),
        torch.from_numpy(cov).to(device=device, dtype=torch.float64),
    )

#----------------------------------------------------------------------------

def _flush_detector_images(images, detector, stats):
    if not images:
        return
    batch = torch.cat(images)
    if batch.shape[1] == 1:
        batch = batch.repeat([1, 3, 1, 1])
    features = detector(batch, **_DETECTOR_KWARGS)
    stats.append_local(features, int(features.shape[0]))

#----------------------------------------------------------------------------

def _compute_gen_stats_gpu_cov(G, fid_bank, encoder, detector, fid_opts, rank, device):
    G = G.eval().requires_grad_(False).to(device)
    _install_eval_kernels(G)
    dtype = torch.float64 if fid_opts.gpu_accum_dtype == 'float64' else torch.float32
    stats = GpuCovStats(dtype=dtype, device=device)
    num_blocks = int(fid_bank.details.num_blocks)
    pending_images = []
    pending_count = 0

    with torch.no_grad():
        for block_id in range(int(rank), num_blocks, int(fid_opts.num_gpus)):
            start = block_id * int(fid_opts.batch_gen)
            end = min(start + int(fid_opts.batch_gen), int(fid_opts.max_items))
            z = torch.from_numpy(_numpy_slice(fid_bank.z, start, end)).to(device)
            c = torch.from_numpy(_numpy_slice(fid_bank.c, start, end)).to(device)
            with _deterministic_rng(int(fid_bank.generator_seeds[block_id]), device):
                latent = G(z, c)
            with _deterministic_rng(int(fid_bank.decoder_seeds[block_id]), device):
                img = encoder.decode(latent)
            pending_images.append(img)
            pending_count += end - start
            if pending_count >= int(fid_opts.batch_gpu):
                _flush_detector_images(pending_images, detector, stats)
                pending_images = []
                pending_count = 0
        _flush_detector_images(pending_images, detector, stats)

    mean, cov, n = stats.finalize(fid_opts=fid_opts, device=device)
    if rank == 0:
        print(f'    generated stats items={n}', flush=True)
    if n != int(fid_opts.max_items):
        raise RuntimeError(f'Expected {fid_opts.max_items} generated FID samples, got {n}')
    return mean.to(torch.float64), cov.to(torch.float64)

#----------------------------------------------------------------------------

def _fid_torch_eigh(mu_gen, cov_gen, mu_real, cov_real, eps=0.0):
    mu_gen = mu_gen.to(torch.float64)
    mu_real = mu_real.to(torch.float64)
    cov_gen = ((cov_gen + cov_gen.t()) * 0.5).to(torch.float64)
    cov_real = ((cov_real + cov_real.t()) * 0.5).to(torch.float64)
    eig_r, vec_r = torch.linalg.eigh(cov_real)
    eig_r = eig_r.clamp_min(float(eps))
    sqrt_r = (vec_r * eig_r.sqrt().unsqueeze(0)) @ vec_r.t()
    middle = sqrt_r @ cov_gen @ sqrt_r
    middle = (middle + middle.t()) * 0.5
    eig_m = torch.linalg.eigvalsh(middle).clamp_min(0)
    trace_sqrt = eig_m.sqrt().sum()
    fid = (
        (mu_gen - mu_real).square().sum()
        + torch.trace(cov_gen)
        + torch.trace(cov_real)
        - 2 * trace_sqrt
    )
    return float(fid.detach().cpu())

#----------------------------------------------------------------------------

def _time_fid_phase(label, fn, fid_opts, rank, device):
    _fid_barrier(fid_opts)
    _sync_cuda(device)
    t0 = time.time()
    out = fn()
    _sync_cuda(device)
    elapsed = time.time() - t0
    if fid_opts.num_gpus > 1:
        t = torch.tensor([elapsed], dtype=torch.float64, device=device)
        gathered = [torch.zeros_like(t) for _ in range(fid_opts.num_gpus)]
        torch.distributed.all_gather(gathered, t)
        elapsed_all = [float(x.cpu()[0]) for x in gathered]
    else:
        elapsed_all = [elapsed]
    if rank == 0:
        print(
            f'    {label}: min={_format_time(min(elapsed_all))} '
            f'mean={_format_time(sum(elapsed_all) / len(elapsed_all))} '
            f'max={_format_time(max(elapsed_all))}',
            flush=True,
        )
    return out

#----------------------------------------------------------------------------

def _compute_fast_fid(G, fid_bank, encoder, detector, mu_real, cov_real, fid_opts, rank, device):
    mu_gen, cov_gen = _time_fid_phase(
        f'generated stats GPU-cov ({fid_opts.gpu_accum_dtype})',
        lambda: _compute_gen_stats_gpu_cov(G, fid_bank, encoder, detector, fid_opts, rank, device),
        fid_opts,
        rank,
        device,
    )

    def eig_fn():
        if rank == 0:
            return _fid_torch_eigh(mu_gen, cov_gen, mu_real, cov_real, eps=fid_opts.eigh_eps)
        return float('nan')

    fid = _time_fid_phase('torch.linalg.eigh FID', eig_fn, fid_opts, rank, device)
    if fid_opts.num_gpus > 1:
        t = torch.tensor([fid], dtype=torch.float64, device=device)
        torch.distributed.broadcast(tensor=t, src=0)
        fid = float(t.cpu()[0])
    return float(fid)

#----------------------------------------------------------------------------

def _build_eval_plan(run_dir, checkpoint, ema_stds, eval_magnitude, eval_samples):
    snapshots = _list_snapshots(run_dir)
    if len(snapshots) == 0:
        raise RuntimeError(f'No network snapshots found in {os.path.join(run_dir, "snapshots")}')

    requested_start = _resolve_start_kimg(checkpoint)
    fid_done = {}
    for ema_std in ema_stds:
        fid_done[_format_ema_std(ema_std)] = _evaluated_kimgs(
            _fid_jsonl_path(run_dir, ema_std), metric_name=_fid_metric_name(ema_std))
    magnitude_done = _evaluated_kimgs(_magnitude_jsonl_path(run_dir), metric_name='magnitude') if eval_magnitude else set()
    sample_done = {}
    if eval_samples:
        for ema_std in ema_stds:
            sample_done[_format_ema_std(ema_std)] = _evaluated_kimgs(
                _samples_jsonl_path(run_dir, ema_std), metric_name=_sample_metric_name(ema_std))

    plan = []
    for kimg, path in snapshots:
        if requested_start is not None and kimg < requested_start:
            continue
        pending_ema_stds = [
            float(ema_std) for ema_std in ema_stds
            if kimg not in fid_done[_format_ema_std(ema_std)]
        ]
        pending_magnitude = bool(eval_magnitude and kimg not in magnitude_done)
        pending_sample_stds = []
        if eval_samples:
            pending_sample_stds = [
                float(ema_std) for ema_std in ema_stds
                if kimg not in sample_done[_format_ema_std(ema_std)]
            ]
        if pending_ema_stds or pending_magnitude or pending_sample_stds:
            plan.append((path, pending_ema_stds, pending_magnitude, pending_sample_stds))

    latest_fid_done = {key: (max(value) if value else None) for key, value in fid_done.items()}
    latest_magnitude_done = max(magnitude_done) if magnitude_done else None
    latest_sample_done = {key: (max(value) if value else None) for key, value in sample_done.items()}
    return plan, requested_start, latest_fid_done, latest_magnitude_done, latest_sample_done

#----------------------------------------------------------------------------

def _init_distributed(rank, num_gpus, temp_dir):
    if num_gpus <= 1:
        return
    init_file = os.path.abspath(os.path.join(temp_dir, '.torch_distributed_init'))
    if os.name == 'nt':
        init_method = 'file:///' + init_file.replace('\\', '/')
        backend = 'gloo'
    else:
        init_method = f'file://{init_file}'
        backend = 'nccl'
    kwargs = dict(backend=backend, init_method=init_method, rank=rank, world_size=num_gpus)
    if backend == 'nccl':
        try:
            torch.distributed.init_process_group(**kwargs, device_id=torch.device('cuda', rank))
            return
        except TypeError:
            pass
    torch.distributed.init_process_group(**kwargs)

#----------------------------------------------------------------------------

def _compute_magnitude(base_G, D, magnitude_bank, rank, num_gpus, device):
    G = copy.deepcopy(base_G).eval().requires_grad_(False).to(device)
    D = copy.deepcopy(D).eval().requires_grad_(False).to(device)
    _install_eval_kernels(G, D)
    G_model = G.Model
    D_model = D.Model
    num_blocks = int(magnitude_bank.details.num_blocks)
    block_size = int(magnitude_bank.details.block_size)
    global_batch_size = int(magnitude_bank.details.global_batch_size)
    split_batches = _USE_KERNELS and getattr(G, 'img_resolution', None) == 1024
    microbatch_size = 2 if split_batches else block_size

    local_sums = {}
    local_counts = {}

    def collect(collector, model, inputs, labels, tag, seed):
        with _deterministic_rng(int(seed), device):
            for start in range(0, len(inputs), microbatch_size):
                batch = inputs[start:start + microbatch_size]
                conditions = labels[start:start + microbatch_size]
                chunk_n = len(batch)
                if split_batches and chunk_n == 1:
                    batch = torch.cat([batch, batch])
                    conditions = torch.cat([conditions, conditions])
                for x in collector(model, batch, conditions):
                    for mode in ['avg', 'max']:
                        key = f'Magnitude{tag}/{mode}/{x.shape[2]}'
                        local_sums[key] = local_sums.get(key, 0.0) + float(CollectMagnitude(x[:chunk_n], mode)) * chunk_n
                        local_counts[key] = local_counts.get(key, 0) + chunk_n

    with torch.no_grad():
        for block_id in range(int(rank), num_blocks, int(num_gpus)):
            start = block_id * block_size
            end = min(start + block_size, global_batch_size)
            real_img = torch.from_numpy(_numpy_slice(magnitude_bank.real_img, start, end)).to(device)
            labels = torch.from_numpy(_numpy_slice(magnitude_bank.labels, start, end)).to(device)
            z = torch.from_numpy(_numpy_slice(magnitude_bank.z, start, end)).to(device)

            collect(CollectGeneratorFeatures, G_model, z, labels, 'G', magnitude_bank.generator_seeds[block_id])
            collect(CollectDiscriminatorFeatures, D_model, real_img, labels, 'D', magnitude_bank.discriminator_seeds[block_id])

    local_keys = sorted(local_sums)
    if num_gpus > 1:
        gathered_keys = [None for _ in range(num_gpus)]
        torch.distributed.all_gather_object(gathered_keys, local_keys)
        keys = sorted(set().union(*[set(x or []) for x in gathered_keys]))
    else:
        keys = local_keys

    results = {}
    for key in keys:
        pair = torch.tensor(
            [float(local_sums.get(key, 0.0)), float(local_counts.get(key, 0))],
            dtype=torch.float64,
            device=device,
        )
        if num_gpus > 1:
            torch.distributed.all_reduce(pair, op=torch.distributed.ReduceOp.SUM)
        if float(pair[1].item()) <= 0:
            raise RuntimeError(f'No magnitude observations for {key}')
        results[key] = float((pair[0] / pair[1]).cpu())

    del G, D
    return results

#----------------------------------------------------------------------------

def _distributed_max_elapsed(start_time, device, num_gpus):
    _sync_cuda(device)
    elapsed = torch.tensor([time.time() - float(start_time)], dtype=torch.float64, device=device)
    if int(num_gpus) > 1:
        torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
    return float(elapsed.cpu()[0])

#----------------------------------------------------------------------------

def _save_real_stats_cache(cache_dir, mu_real, cov_real):
    _atomic_save_npy(os.path.join(cache_dir, 'mu.npy'), mu_real.detach().cpu().numpy())
    _atomic_save_npy(os.path.join(cache_dir, 'cov.npy'), cov_real.detach().cpu().numpy())
    return dict(mu_shape=list(mu_real.shape), cov_shape=list(cov_real.shape), dtype='float64')

#----------------------------------------------------------------------------

def _prepare_static_caches(rank, args, device, base_G, training_set_kwargs, encoder_kwargs, runtime_opts, fid_opts, need_fid, need_samples, need_magnitude):
    eval_set_kwargs = _make_eval_set_kwargs(args.data)
    sample_metadata = _sample_cache_metadata(eval_set_kwargs, base_G, args.fid_batch_gen, args.seed) if need_samples else None
    fid_bank_metadata = _fid_bank_cache_metadata(eval_set_kwargs, base_G, args.fid_batch_gen, fid_opts.max_items, args.seed) if need_fid else None
    real_metadata = _real_stats_cache_metadata(eval_set_kwargs) if need_fid else None
    magnitude_metadata = _magnitude_cache_metadata(
        training_set_kwargs, encoder_kwargs, base_G, runtime_opts.batch_size, args.seed) if need_magnitude else None

    sample_path = _cache_component_path(args.run_dir, 'sample-bank', sample_metadata) if sample_metadata is not None else None
    fid_bank_path = _cache_component_path(args.run_dir, 'fid-bank', fid_bank_metadata) if fid_bank_metadata is not None else None
    real_path = _cache_component_path(args.run_dir, 'fid-real-stats', real_metadata) if real_metadata is not None else None
    magnitude_path = _cache_component_path(args.run_dir, 'magnitude-inputs', magnitude_metadata) if magnitude_metadata is not None else None

    status = {}
    setup_start = time.time()
    if rank == 0:
        eval_set = None
        try:
            sample_hit = sample_path is None or _cache_component_valid(sample_path, sample_metadata)
            fid_bank_hit = fid_bank_path is None or _cache_component_valid(fid_bank_path, fid_bank_metadata)
            if (not sample_hit) or (not fid_bank_hit):
                eval_set = dnnlib.util.construct_class_by_name(**eval_set_kwargs)

            if sample_path is not None:
                if not _cache_component_valid(sample_path, sample_metadata):
                    print('Building one-time sample-grid/input cache...', flush=True)
                built = _build_cache_component(
                    sample_path,
                    sample_metadata,
                    lambda cache_dir: _build_sample_cache(cache_dir, eval_set, base_G, args.fid_batch_gen, args.seed),
                )
                status['sample_bank'] = 'BUILT' if built else 'HIT'

            if fid_bank_path is not None:
                if not _cache_component_valid(fid_bank_path, fid_bank_metadata):
                    print('Building one-time deterministic FID50k input bank...', flush=True)
                built = _build_cache_component(
                    fid_bank_path,
                    fid_bank_metadata,
                    lambda cache_dir: _build_fid_bank_cache(
                        cache_dir, eval_set, base_G, args.fid_batch_gen, fid_opts.max_items, args.seed),
                )
                status['fid_bank'] = 'BUILT' if built else 'HIT'

            if magnitude_path is not None:
                if not _cache_component_valid(magnitude_path, magnitude_metadata):
                    print('Building one-time magnitude input cache...', flush=True)
                built = _build_cache_component(
                    magnitude_path,
                    magnitude_metadata,
                    lambda cache_dir: _build_magnitude_cache(
                        cache_dir, _locate_training_set(training_set_kwargs, args.train_data), encoder_kwargs, base_G,
                        runtime_opts.batch_size, args.seed, device),
                )
                status['magnitude_inputs'] = 'BUILT' if built else 'HIT'
        finally:
            if eval_set is not None:
                del eval_set
    if args.num_gpus > 1:
        torch.distributed.barrier()

    sample_bank = _load_sample_bank(sample_path) if sample_path is not None else None
    fid_bank = _load_fid_bank(fid_bank_path) if fid_bank_path is not None else None
    magnitude_bank = _load_magnitude_bank(magnitude_path) if magnitude_path is not None else None

    mu_real = cov_real = None
    if real_path is not None:
        real_hit = _cache_component_valid(real_path, real_metadata)
        if real_hit:
            mu_cached, cov_cached = _load_real_stats_bank(real_path)
            mu_real = torch.from_numpy(_numpy_slice(mu_cached)).to(device=device, dtype=torch.float64)
            cov_real = torch.from_numpy(_numpy_slice(cov_cached)).to(device=device, dtype=torch.float64)
            if rank == 0:
                status['fid_real_stats'] = 'HIT'
        else:
            if rank == 0:
                print('Building one-time run-local real FID statistics cache...', flush=True)
            mu_real, cov_real = _get_real_stats_reference_cache(eval_set_kwargs, fid_opts, rank, device)
            if rank == 0:
                built = _build_cache_component(
                    real_path,
                    real_metadata,
                    lambda cache_dir: _save_real_stats_cache(cache_dir, mu_real, cov_real),
                )
                status['fid_real_stats'] = 'BUILT' if built else 'HIT'
            if args.num_gpus > 1:
                torch.distributed.barrier()

    if rank == 0:
        active_manifest = dict(
            cache_version=_CACHE_VERSION,
            protocol_version=_EVAL_PROTOCOL_VERSION,
            base_seed=int(args.seed),
            fid_batch_gen=int(args.fid_batch_gen),
            eval_dataset_path=os.path.abspath(args.data),
            components=dict(
                sample_bank=os.path.basename(sample_path) if sample_path is not None else None,
                fid_bank=os.path.basename(fid_bank_path) if fid_bank_path is not None else None,
                fid_real_stats=os.path.basename(real_path) if real_path is not None else None,
                magnitude_inputs=os.path.basename(magnitude_path) if magnitude_path is not None else None,
            ),
        )
        _atomic_write_json(os.path.join(_cache_root(args.run_dir), 'manifest.json'), active_manifest)

    if rank == 0 and sample_bank is not None:
        _ensure_reals_png_from_cache(args.run_dir, sample_bank)
    if args.num_gpus > 1:
        torch.distributed.barrier()

    setup_elapsed = _distributed_max_elapsed(setup_start, device, args.num_gpus)
    if rank == 0:
        print(f'Static cache directory: {os.path.relpath(_cache_root(args.run_dir), args.run_dir)}', flush=True)
        for key in ['sample_bank', 'fid_bank', 'fid_real_stats', 'magnitude_inputs']:
            if key in status:
                print(f'  {key}: {status[key]}', flush=True)
        print(f'  static cache setup: {_format_time(setup_elapsed)}', flush=True)

    return dnnlib.EasyDict(
        eval_set_kwargs=eval_set_kwargs,
        sample_bank=sample_bank,
        fid_bank=fid_bank,
        magnitude_bank=magnitude_bank,
        sample_cache_path=sample_path,
        fid_bank_cache_path=fid_bank_path,
        real_stats_cache_path=real_path,
        magnitude_cache_path=magnitude_path,
        mu_real=mu_real,
        cov_real=cov_real,
        expected_z_dim=int(base_G.z_dim),
        expected_c_dim=int(base_G.c_dim),
        expected_encoder_kwargs=_encoder_cache_identity(encoder_kwargs),
        expected_training_set_kwargs=_training_cache_identity(training_set_kwargs) if need_magnitude else None,
    )

#----------------------------------------------------------------------------

def _create_runtime_context(rank, args, device, encoder_kwargs, fid_opts, need_fid, need_samples):
    setup_start = time.time()
    encoder = None
    detector = None
    need_encoder_here = bool(need_fid or (need_samples and rank == 0))
    if need_encoder_here:
        decode_encoder_kwargs = _encoder_kwargs_for_decode(encoder_kwargs, args.fid_batch_gen)
        encoder = dnnlib.util.construct_class_by_name(**decode_encoder_kwargs)
        init_fn = getattr(encoder, 'init', None)
        if callable(init_fn):
            init_fn(device)
    if need_fid:
        detector = get_feature_detector(
            url=_DETECTOR_URL,
            device=device,
            num_gpus=fid_opts.num_gpus,
            rank=rank,
            verbose=(rank == 0),
        )
    if args.num_gpus > 1:
        torch.distributed.barrier()
    elapsed = _distributed_max_elapsed(setup_start, device, args.num_gpus)
    if rank == 0:
        if encoder is not None:
            decode_encoder_kwargs = _encoder_kwargs_for_decode(encoder_kwargs, args.fid_batch_gen)
            encoder_msg = str(decode_encoder_kwargs.get('class_name', 'unknown'))
            if 'batch_size' in decode_encoder_kwargs:
                encoder_msg += f' batch_size={decode_encoder_kwargs.batch_size}'
            print(f'Persistent decode encoder: {encoder_msg}', flush=True)
        if detector is not None:
            print('Persistent Inception detector: ready', flush=True)
        print(f'One-time runtime object setup: {_format_time(elapsed)}', flush=True)
    return dnnlib.EasyDict(encoder=encoder, detector=detector)

#----------------------------------------------------------------------------

def _warmup_fid_runtime(base_G, ema_state_by_std, preferred_ema_stds, fid_bank, encoder, detector, fid_opts, rank, device):
    if fid_bank is None or encoder is None or detector is None:
        return 0.0
    start_time = time.time()
    G = copy.deepcopy(base_G).eval().requires_grad_(False).to(device)
    for ema_std in preferred_ema_stds:
        std_key = _format_ema_std(ema_std)
        if std_key in ema_state_by_std:
            G.load_state_dict(ema_state_by_std[std_key], strict=True)
            break
    _install_eval_kernels(G)

    images = []
    blocks_needed = int(fid_opts.batch_gpu) // int(fid_opts.batch_gen)
    num_blocks = int(fid_bank.details.num_blocks)
    with torch.no_grad():
        for i in range(blocks_needed):
            block_id = (int(rank) + i * int(fid_opts.num_gpus)) % num_blocks
            start = block_id * int(fid_opts.batch_gen)
            end = min(start + int(fid_opts.batch_gen), int(fid_opts.max_items))
            z = torch.from_numpy(_numpy_slice(fid_bank.z, start, end)).to(device)
            c = torch.from_numpy(_numpy_slice(fid_bank.c, start, end)).to(device)
            with _deterministic_rng(_stable_seed(fid_opts.seed, 'fid-warmup-generator', block_id), device):
                latent = G(z, c)
            with _deterministic_rng(_stable_seed(fid_opts.seed, 'fid-warmup-decoder', block_id), device):
                images.append(encoder.decode(latent))
        batch = torch.cat(images)
        if batch.shape[1] == 1:
            batch = batch.repeat([1, 3, 1, 1])
        detector(batch, **_DETECTOR_KWARGS)
    del G, images, batch
    if fid_opts.num_gpus > 1:
        torch.distributed.barrier()
    elapsed = _distributed_max_elapsed(start_time, device, fid_opts.num_gpus)
    if rank == 0:
        print(f'One-time FID CUDA/model warm-up: {_format_time(elapsed)}', flush=True)
    return elapsed

#----------------------------------------------------------------------------

def _validate_requested_ema_stds(snapshot_pkl, ema_state_by_std, requested_ema_stds):
    missing = []
    for ema_std in requested_ema_stds:
        key = _format_ema_std(ema_std)
        if key not in ema_state_by_std and key not in missing:
            missing.append(key)
    if missing:
        available = ', '.join(sorted(ema_state_by_std.keys())) or 'none'
        raise KeyError(
            f'{snapshot_pkl} does not contain requested EMA std(s) {", ".join(missing)}. '
            f'Available stds: {available}')

#----------------------------------------------------------------------------

def _validate_snapshot_compatibility(static, base_G, encoder_kwargs, training_set_kwargs, require_magnitude):
    if int(base_G.z_dim) != int(static.expected_z_dim) or int(base_G.c_dim) != int(static.expected_c_dim):
        raise RuntimeError(
            f'Checkpoint model dimensions changed inside one run: expected z_dim={static.expected_z_dim}, '
            f'c_dim={static.expected_c_dim}; got z_dim={base_G.z_dim}, c_dim={base_G.c_dim}')
    if _encoder_cache_identity(encoder_kwargs) != static.expected_encoder_kwargs:
        raise RuntimeError('Checkpoint encoder_kwargs changed inside one run; static decode/FID caches are no longer compatible.')
    if require_magnitude and _training_cache_identity(training_set_kwargs) != static.expected_training_set_kwargs:
        raise RuntimeError('Checkpoint training_set_kwargs changed inside one run; cached magnitude inputs are no longer compatible.')

#----------------------------------------------------------------------------

def subprocess_fn(rank, args, temp_dir, eval_plan):
    _use_model_code(not args.reference)
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    _init_distributed(rank=rank, num_gpus=args.num_gpus, temp_dir=temp_dir)
    job_start = time.time()

    torch.backends.cudnn.benchmark = not args.nobench
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    need_fid = any(bool(item[1]) for item in eval_plan)
    need_magnitude = any(bool(item[2]) for item in eval_plan)
    need_samples = any(bool(item[3]) for item in eval_plan)
    runtime_opts = _derive_eval_runtime_options(args.run_dir) if need_magnitude else dnnlib.EasyDict(batch_size=None)
    effective_workers, total_cpus, max_workers_per_rank = _resolve_worker_count(args.fid_data_workers, args.num_gpus)
    fid_opts = dnnlib.EasyDict(
        num_gpus=args.num_gpus,
        no_cache=args.no_cache,
        batch_gpu=args.fid_batch_gpu,
        batch_gen=args.fid_batch_gen,
        data_workers=effective_workers,
        max_items=50000,
        gpu_accum_dtype=args.fid_gpu_accum_dtype,
        eigh_eps=args.fid_eigh_eps,
        seed=args.seed,
    )
    if rank == 0:
        if need_magnitude:
            print(f'Using magnitude global_batch_size={runtime_opts.batch_size}, deterministic block_size={_MAGNITUDE_BLOCK_SIZE}', flush=True)
        if need_fid:
            if total_cpus is None:
                print(f'Using FID real-stat DataLoader workers/rank={effective_workers}', flush=True)
            else:
                print(
                    f'Using FID real-stat DataLoader workers/rank={effective_workers} '
                    f'(requested={args.fid_data_workers}, allocation_cpus={total_cpus}, safe_max/rank={max_workers_per_rank})',
                    flush=True,
                )
            print(
                f'Using fid50k_full: 50000 generated images, full manual dataset={args.data}; '
                f'batch_gpu={fid_opts.batch_gpu}, batch_gen={fid_opts.batch_gen}, accum={fid_opts.gpu_accum_dtype}',
                flush=True,
            )
        print(f'Deterministic evaluation protocol: {_EVAL_PROTOCOL_VERSION}; base_seed={args.seed}', flush=True)
        print(f'Static cache protocol: {_CACHE_VERSION}', flush=True)

    try:
        first_snapshot_pkl = eval_plan[0][0]
        preload_start = time.time()
        first_payload = _load_snapshot_payload(first_snapshot_pkl)
        preload_elapsed = _distributed_max_elapsed(preload_start, device, args.num_gpus)
        base_G0, D0, ema_state_by_std0, stds0, training_set_kwargs0, encoder_kwargs0, cur_nimg0 = first_payload
        _validate_requested_ema_stds(
            first_snapshot_pkl,
            ema_state_by_std0,
            list(eval_plan[0][1]) + list(eval_plan[0][3]),
        )
        if rank == 0:
            print(f'One-time first snapshot preload: {_format_time(preload_elapsed)}', flush=True)

        static = _prepare_static_caches(
            rank=rank,
            args=args,
            device=device,
            base_G=base_G0,
            training_set_kwargs=training_set_kwargs0,
            encoder_kwargs=encoder_kwargs0,
            runtime_opts=runtime_opts,
            fid_opts=fid_opts,
            need_fid=need_fid,
            need_samples=need_samples,
            need_magnitude=need_magnitude,
        )
        runtime = _create_runtime_context(
            rank=rank,
            args=args,
            device=device,
            encoder_kwargs=encoder_kwargs0,
            fid_opts=fid_opts,
            need_fid=need_fid,
            need_samples=need_samples,
        )
        if need_fid:
            _warmup_fid_runtime(
                base_G=base_G0,
                ema_state_by_std=ema_state_by_std0,
                preferred_ema_stds=args.ema_stds,
                fid_bank=static.fid_bank,
                encoder=runtime.encoder,
                detector=runtime.detector,
                fid_opts=fid_opts,
                rank=rank,
                device=device,
            )

        del base_G0, D0, ema_state_by_std0, stds0, training_set_kwargs0, encoder_kwargs0, cur_nimg0
        first_payload_available = True
    except Exception:
        if args.num_gpus > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        raise
    try:
        for snapshot_pkl, pending_ema_stds, pending_magnitude, pending_sample_stds in eval_plan:
            checkpoint_start = time.time()
            if rank == 0:
                fid_msg = ', '.join(_format_ema_std(x) for x in pending_ema_stds) if pending_ema_stds else 'none'
                mag_msg = 'yes' if pending_magnitude else 'no'
                samp_msg = ', '.join(_format_ema_std(x) for x in pending_sample_stds) if pending_sample_stds else 'none'
                print(f'Evaluating {os.path.basename(snapshot_pkl)} [FID EMA stds: {fid_msg}; magnitude: {mag_msg}; sample EMA stds: {samp_msg}]...', flush=True)

            load_start = time.time()
            if first_payload_available and os.path.abspath(snapshot_pkl) == os.path.abspath(first_snapshot_pkl):
                payload = first_payload
                first_payload = None
                first_payload_available = False
            else:
                payload = _load_snapshot_payload(snapshot_pkl)
            base_G, D, ema_state_by_std, stds, training_set_kwargs, encoder_kwargs, cur_nimg = payload
            if pending_magnitude and D is None:
                raise RuntimeError(f'{snapshot_pkl} does not contain D; cannot evaluate discriminator magnitudes.')
            _validate_requested_ema_stds(
                snapshot_pkl,
                ema_state_by_std,
                list(pending_ema_stds) + list(pending_sample_stds),
            )
            _validate_snapshot_compatibility(static, base_G, encoder_kwargs, training_set_kwargs, require_magnitude=pending_magnitude)
            load_elapsed = _distributed_max_elapsed(load_start, device, args.num_gpus)

            common_protocol = dict(
                version=_EVAL_PROTOCOL_VERSION,
                cache_version=_CACHE_VERSION,
                base_seed=int(args.seed),
                eval_dataset_path=os.path.abspath(static.eval_set_kwargs.path),
                fid_batch_gen=int(args.fid_batch_gen),
                kernels=_USE_KERNELS,  # CUDA kernels (GPU-dependent results) or --reference
            )

            sample_elapsed = 0.0
            if pending_sample_stds:
                sample_start = time.time()
                if rank == 0:
                    print(f'  Real image grid ready from cache: {os.path.relpath(_reals_png_path(args.run_dir), args.run_dir)}', flush=True)
                    for ema_std in pending_sample_stds:
                        print(f'  Generating deterministic samples using EMA std={_format_ema_std(ema_std)}...', flush=True)
                        _generate_sample_png(
                            base_G=base_G,
                            ema_state_by_std=ema_state_by_std,
                            ema_std=ema_std,
                            sample_bank=static.sample_bank,
                            encoder=runtime.encoder,
                            run_dir=args.run_dir,
                            cur_nimg=cur_nimg,
                            device=device,
                            batch_gen=args.fid_batch_gen,
                        )
                        _append_sample_result(
                            args.run_dir, ema_std, snapshot_pkl, cur_nimg,
                            protocol=dict(common_protocol, phase='samples', sample_cache=os.path.basename(static.sample_bank.path)))
                        print(f'  Sample image written: {os.path.relpath(_sample_png_path(args.run_dir, cur_nimg // 1000, ema_std), args.run_dir)}', flush=True)
                if args.num_gpus > 1:
                    torch.distributed.barrier()
                sample_elapsed = _distributed_max_elapsed(sample_start, device, args.num_gpus)
                if rank == 0:
                    print(f'  Samples total: {_format_time(sample_elapsed)}', flush=True)

            magnitude_elapsed = 0.0
            if pending_magnitude:
                magnitude_start = time.time()
                if rank == 0:
                    print(
                        f'  Deterministic magnitude using cached inputs; checkpoint kimg={cur_nimg / 1000:.1f}; '
                        f'global_batch_size={runtime_opts.batch_size}; block_size={_MAGNITUDE_BLOCK_SIZE}',
                        flush=True,
                    )
                magnitude_results = _compute_magnitude(
                    base_G=base_G,
                    D=D,
                    magnitude_bank=static.magnitude_bank,
                    rank=rank,
                    num_gpus=args.num_gpus,
                    device=device,
                )
                if rank == 0:
                    _append_magnitude_result(
                        args.run_dir,
                        magnitude_results,
                        snapshot_pkl,
                        cur_nimg,
                        protocol=dict(
                            common_protocol,
                            phase='magnitude',
                            block_size=_MAGNITUDE_BLOCK_SIZE,
                            magnitude_cache=os.path.basename(static.magnitude_bank.path),
                        ),
                    )
                    print(f'  Wrote {os.path.relpath(_magnitude_jsonl_path(args.run_dir), args.run_dir)}', flush=True)
                    print(f'  Magnitude tags written: {len(magnitude_results)}', flush=True)
                if args.num_gpus > 1:
                    torch.distributed.barrier()
                magnitude_elapsed = _distributed_max_elapsed(magnitude_start, device, args.num_gpus)
                if rank == 0:
                    print(f'  Magnitude total: {_format_time(magnitude_elapsed)}', flush=True)

            fid_total_elapsed = 0.0
            for ema_std in pending_ema_stds:
                std_key = _format_ema_std(ema_std)
                if std_key not in ema_state_by_std:
                    available = ', '.join(sorted(ema_state_by_std.keys()))
                    raise KeyError(f'{snapshot_pkl} does not contain requested EMA std {std_key}. Available stds: {available}')

                fid_start = time.time()
                G = copy.deepcopy(base_G).eval().requires_grad_(False)
                G.load_state_dict(ema_state_by_std[std_key], strict=True)
                if rank == 0:
                    print(
                        f'  Deterministic FID using cached real stats/bank, EMA std={std_key}; '
                        f'checkpoint kimg={cur_nimg / 1000:.1f}; global 50k bank seed={args.seed}',
                        flush=True,
                    )

                metric_name = _fid_metric_name(ema_std)
                fid_value = _compute_fast_fid(
                    G=G,
                    fid_bank=static.fid_bank,
                    encoder=runtime.encoder,
                    detector=runtime.detector,
                    mu_real=static.mu_real,
                    cov_real=static.cov_real,
                    fid_opts=fid_opts,
                    rank=rank,
                    device=device,
                )
                total_time = _distributed_max_elapsed(fid_start, device, args.num_gpus)
                fid_total_elapsed += total_time
                result_dict = dnnlib.EasyDict(
                    results=dnnlib.EasyDict(fid50k_full=float(fid_value)),
                    metric=metric_name,
                    total_time=float(total_time),
                    total_time_str=_format_time(total_time),
                    num_gpus=args.num_gpus,
                    method=f'cached_bank_gpu_cov_{fid_opts.gpu_accum_dtype}_torch_eigh',
                )

                if rank == 0:
                    _append_fid_result(
                        args.run_dir,
                        ema_std,
                        result_dict,
                        snapshot_pkl,
                        protocol=dict(
                            common_protocol,
                            phase='fid50k_full',
                            max_items=50000,
                            fid_bank_cache=os.path.basename(static.fid_bank.path),
                            real_stats_cache=os.path.basename(static.real_stats_cache_path),
                        ),
                    )
                    print(f'  Wrote {os.path.relpath(_fid_jsonl_path(args.run_dir, ema_std), args.run_dir)}', flush=True)
                    print(f'  {metric_name} = {result_dict.results.fid50k_full:.6g}  time = {result_dict.total_time_str}', flush=True)

                del G
                if args.num_gpus > 1:
                    torch.distributed.barrier()

            del base_G, D, ema_state_by_std, stds, training_set_kwargs, encoder_kwargs, payload
            if args.num_gpus > 1:
                torch.distributed.barrier()
            checkpoint_elapsed = _distributed_max_elapsed(checkpoint_start, device, args.num_gpus)
            if rank == 0:
                print(
                    f'  Checkpoint timing: load={_format_time(load_elapsed)} '
                    f'samples={_format_time(sample_elapsed)} magnitude={_format_time(magnitude_elapsed)} '
                    f'FID={_format_time(fid_total_elapsed)} total={_format_time(checkpoint_elapsed)}',
                    flush=True,
                )

    finally:
        try:
            del runtime, static
        except Exception:
            pass
        if rank == 0:
            print(f'Evaluation subprocess wall time: {_format_time(time.time() - job_start)}', flush=True)
        if args.num_gpus > 1 and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

#----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate deterministic fid50k_full, magnitude statistics, and sample images for every checkpoint in a training run directory, resuming where it left off.')
    parser.add_argument('--run-dir', required=True, help='Training run directory containing snapshots/.')
    parser.add_argument('--data', required=True, help='Manual ImageFolderDataset path used for FID, labels, reals.png, and sample grids.')
    parser.add_argument('--gpus', dest='num_gpus', type=int, required=True, help='Number of GPUs to use.')
    parser.add_argument('--checkpoint', default=None, help='First checkpoint filename/path/kimg to consider. Default: evaluate only exact checkpoint/metric combinations absent from the JSONLs.')
    parser.add_argument('--ema-stds', type=float, nargs='+', required=True, help='List of EMA stds to evaluate for FID, e.g. --ema-stds 0.05 0.1 0.2 0.3')
    parser.add_argument('--no-magnitude', action='store_true', help='Disable magnitude evaluation.')
    parser.add_argument('--reference', action='store_true', help='Run G and D as the plain PyTorch model code in '
                        'R3GAN2-didactic (slower). Default: the CUDA kernels.')
    parser.add_argument('--train-data', default=None, help='Training dataset used for magnitudes (D on real data). Default: the path stored in the checkpoint.')
    parser.add_argument('--no-samples', action='store_true', help='Disable sample image generation.')
    parser.add_argument('--seed', type=int, default=0, help='Base seed for deterministic global sample/block identities. Default: 0.')
    parser.add_argument('--fid-batch-gpu', type=int, default=128, help='FID detector-feature batch size per GPU. Default: 128.')
    parser.add_argument('--fid-batch-gen', type=int, default=None, help='Canonical deterministic generator block size and VAE decode batch size. Default: same as --fid-batch-gpu.')
    parser.add_argument('--fid-data-workers', type=int, default=0, help='Requested DataLoader workers per rank for uncached real FID stats. Safely capped to the CPU allocation. Default: 0.')
    parser.add_argument('--fid-gpu-accum-dtype', choices=['float64', 'float32'], default='float64', help='GPU covariance accumulation dtype. float64 matches the reference FID closely.')
    parser.add_argument('--fid-eigh-eps', type=float, default=0.0, help='Eigenvalue floor for the GPU eigensolver. Default: 0.')
    parser.add_argument('--no-cache', action='store_true', help="Disable the external real-stat cache only when constructing the run-local static cache.")
    parser.add_argument('--rebuild-cache', action='store_true', help='Delete and rebuild run_dir/evaluate_run_cache before evaluation.')
    parser.add_argument('--nobench', action='store_true', help='Disable cuDNN benchmarking.')
    args = parser.parse_args()

    args.run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    args.data = os.path.abspath(os.path.expanduser(args.data))
    if not os.path.exists(args.data):
        raise RuntimeError(f'--data does not exist: {args.data}')
    if args.fid_batch_gen is None:
        args.fid_batch_gen = args.fid_batch_gpu
    if args.fid_batch_gpu < 1 or args.fid_batch_gen < 1:
        raise RuntimeError('--fid-batch-gpu and --fid-batch-gen must be positive')
    if args.fid_batch_gpu % args.fid_batch_gen != 0:
        raise RuntimeError('--fid-batch-gpu must be divisible by --fid-batch-gen')
    if args.fid_data_workers < 0:
        raise RuntimeError('--fid-data-workers must be nonnegative')
    if args.num_gpus < 1:
        raise RuntimeError('--gpus must be at least 1')
    if len(args.ema_stds) == 0:
        raise RuntimeError('--ema-stds must contain at least one value')
    seen = set()
    deduped = []
    for ema_std in args.ema_stds:
        key = _format_ema_std(ema_std)
        if key not in seen:
            seen.add(key)
            deduped.append(float(ema_std))
    args.ema_stds = deduped
    return args

#----------------------------------------------------------------------------

def main():
    args = parse_args()
    eval_plan, requested_start, latest_fid_done, latest_magnitude_done, latest_sample_done = _build_eval_plan(
        args.run_dir, args.checkpoint, args.ema_stds, eval_magnitude=(not args.no_magnitude), eval_samples=(not args.no_samples))

    # Recover TensorBoard from JSONLs left by a previous interrupted Slurm job.
    # The file is rebuilt again at normal shutdown to include this invocation.
    _rewrite_tensorboard(args.run_dir, args.ema_stds)

    if args.rebuild_cache:
        shutil.rmtree(_cache_root(args.run_dir), ignore_errors=True)
        print(f'Removed static cache:       {_cache_root(args.run_dir)}')

    print(f'Run directory:             {args.run_dir}')
    print(f'Number of GPUs:            {args.num_gpus}')
    print(f'Manual eval dataset:       {args.data}')
    print(f'Deterministic protocol:    {_EVAL_PROTOCOL_VERSION} (seed={args.seed})')
    print(f'Requested checkpoint:      {args.checkpoint if args.checkpoint is not None else "none"}')
    print(f'Requested start kimg:      {requested_start if requested_start is not None else "none"}')
    print(f'Requested EMA stds:        {", ".join(_format_ema_std(x) for x in args.ema_stds)}')
    for ema_std in args.ema_stds:
        std_key = _format_ema_std(ema_std)
        latest = latest_fid_done[std_key]
        print(f'Latest FID done [{std_key}]: {latest if latest is not None else "none"}')
    if not args.no_magnitude:
        print(f'Latest magnitude done:     {latest_magnitude_done if latest_magnitude_done is not None else "none"}')
    if not args.no_samples:
        for ema_std in args.ema_stds:
            std_key = _format_ema_std(ema_std)
            latest = latest_sample_done[std_key]
            print(f'Latest sample done [{std_key}]: {latest if latest is not None else "none"}')
    pending_fids = sum(len(stds) for _, stds, _, _ in eval_plan)
    pending_mags = sum(int(flag) for _, _, flag, _ in eval_plan)
    pending_samps = sum(len(stds) for _, _, _, stds in eval_plan)
    print(f'Pending checkpoints:       {len(eval_plan)}')
    print(f'Pending FID jobs:          {pending_fids}')
    if not args.no_magnitude:
        print(f'Pending magnitude jobs:    {pending_mags}')
    if not args.no_samples:
        print(f'Pending sample jobs:       {pending_samps}')
    if len(eval_plan) > 0:
        print(f'First pending:             {os.path.basename(eval_plan[0][0])}')
        print(f'Last pending:              {os.path.basename(eval_plan[-1][0])}')
    print()

    if len(eval_plan) == 0:
        print('Nothing to evaluate.')
        _rewrite_tensorboard(args.run_dir, args.ema_stds)
        return

    try:
        torch.multiprocessing.set_start_method('spawn')
    except RuntimeError:
        pass

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            if args.num_gpus == 1:
                subprocess_fn(rank=0, args=args, temp_dir=temp_dir, eval_plan=eval_plan)
            else:
                torch.multiprocessing.spawn(
                    fn=subprocess_fn,
                    args=(args, temp_dir, eval_plan),
                    nprocs=args.num_gpus,
                )
    finally:
        # JSONLs and PNGs are written immediately after each completed result.
        # TensorBoard is compacted/rebuilt in one pass from those JSONLs.
        _rewrite_tensorboard(args.run_dir, args.ema_stds)

#----------------------------------------------------------------------------

if __name__ == '__main__':
    main()

#----------------------------------------------------------------------------
