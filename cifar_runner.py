#!/usr/bin/env python3


from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import tarfile
import time
import types
import urllib.error
import urllib.request
import zipfile

os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EDM_COMMIT = '008a4e5316c8e3bfe61a62f874bddba254295afb'
NV = 'https://nvlabs-fi-cdn.nvidia.com/edm'
HF = 'https://huggingface.co/datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text'
FILES = {
    'edm-cifar10-32x32-uncond-vp.pkl': (f'{NV}/pretrained/edm-cifar10-32x32-uncond-vp.pkl', '4d5dcc1f1d0d41c8934ad21626eeddbdc0460182becf9fc059a0631b1eedb4da'),
    'edm-cifar10-32x32-cond-vp.pkl': (f'{NV}/pretrained/edm-cifar10-32x32-cond-vp.pkl', 'b27385e4f2f8d4d1e2e2c03864c5a9574a0c58ba81eb11625ae6d15c401f4796'),
    'cifar10-32x32.npz': (f'{NV}/fid-refs/cifar10-32x32.npz', '4ada108cdfd8e43409ed427f5f76631beac9b9617cdcaf416d41b1e161d85969'),
    'inception-2015-12-05.pkl': ('https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/inception-2015-12-05.pkl', 'a31bd1d4522101109044ec28621a5fcb591ed6115e0d58104fc013fa01ef94f7'),
    'cifar10_resnet56-187c023a.pt': ('https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet56-187c023a.pt', '187c023aee0c9cf3093a682d9447a538cbaf5489f7ae78a7df4edf2246ce380b'),
    'cifar10-train.parquet': (f'{HF}/train-00000-of-00001.parquet', '8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883'),
    'cifar10-test.parquet': (f'{HF}/test-00000-of-00001.parquet', '841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de'),
}
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
WEIGHTS = [0., 1., 1.5, 2., 3., 4.]
SCHEMA = 1


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with open(temp, 'wb') as f:
        np.savez(f, **arrays)
    temp.replace(path)


def atomic_torch(path, value):
    temp = Path(path).with_name(Path(path).name + f'.{os.getpid()}.tmp')
    torch.save(value, temp); temp.replace(path)


@contextlib.contextmanager
def lock(path):

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a+b') as f:
        if os.name == 'nt':
            import msvcrt
            if f.tell() == 0:
                f.write(b'0'); f.flush()
            f.seek(0)
            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1); break
                except OSError:
                    time.sleep(1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == 'nt':
                f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class Context:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.work_dir).expanduser().resolve() / ('cifar10_smoke' if args.smoke else 'cifar10')
        self.dl = self.root / 'downloads'; self.cache = self.root / 'cache'
        self.fig = self.root / 'figures'; self.samples = self.root / 'sampling'
        for p in [self.root, self.dl, self.cache, self.fig, self.samples]:
            p.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(args.device)
        self.batch = args.batch
        torch.set_num_threads(args.cpu_threads)
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA unavailable. Install CUDA-enabled PyTorch/use the GPU environment. CPU is allowed only with --device cpu --smoke.')
            if self.device.index is None:
                self.device = torch.device('cuda:0')
            torch.cuda.set_device(self.device)
        elif not args.smoke and args.command not in ('inspect', 'figures', 'prepare'):
            raise RuntimeError('Non-CUDA execution is smoke-only. Pass --smoke; those files are marked non-submission.')
        self.provenance = {
            'schema': SCHEMA, 'source': 'vendor/cifar10_edm_lab.ipynb', 'edm_commit': EDM_COMMIT,
            'source_sha256': digest(Path(__file__).resolve().parent / 'vendor/cifar10_edm_lab.ipynb'),
            'run_mode': 'smoke_non_submission' if args.smoke else 'checkpoint',
            'torch': torch.__version__, 'numpy': np.__version__, 'device': str(self.device),
            'gpu': torch.cuda.get_device_name(self.device) if self.device.type == 'cuda' else None,
            'inference_batch': self.batch, 'cpu_threads': args.cpu_threads,
            'sampler': 'deterministic Heun, 18 levels, sigma 80 to 0.002 then 0, rho=7',
            'initial_noise': 'single CPU torch.Generator tensor per seed; paired across settings and independent of inference batch',
            'evaluation': 'EDM Inception-2015 2048-dimensional features, unbiased sample covariance; FID sample counts recorded',
        }

    def require_compute(self):
        if self.device.type != 'cuda' and not self.args.smoke:
            raise RuntimeError('This operation requires CUDA unless explicitly --smoke.')


def download(url, path, checksum=None):
    if path.exists() and (checksum is None or digest(path) == checksum):
        return
    part = path.with_name(path.name + '.part')
    for attempt in range(8):
        done = part.stat().st_size if part.exists() else 0
        headers = {'User-Agent': 'DSC180A-checkpoint/1', **({'Range': f'bytes={done}-'} if done else {})}
        log(f'downloading {path.name}, attempt {attempt + 1}')
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                with open(part, 'ab' if r.status == 206 else 'wb') as f:
                    shutil.copyfileobj(r, f, 1 << 20)
            if checksum is not None and digest(part) != checksum:
                part.unlink(missing_ok=True)
                raise ValueError(f'Checksum mismatch for {path.name}; retrying from scratch')
            part.replace(path); return
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists() and checksum is not None and digest(part) == checksum:
                part.replace(path); return
            log(str(e))
        except (OSError, ValueError) as e:
            log(str(e))
        time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f'Download failed: {url}. Rerun to resume.')


def prepare_assets(ctx, scope='all'):
    data = ['cifar10-train.parquet', 'cifar10-test.parquet']
    metric = ['cifar10-32x32.npz', 'inception-2015-12-05.pkl', 'cifar10_resnet56-187c023a.pt']
    models = ['edm-cifar10-32x32-uncond-vp.pkl', 'edm-cifar10-32x32-cond-vp.pkl']
    names = data + (metric if scope in ('all', 'metrics') else []) + (models if scope in ('all', 'models') else [])
    with lock(ctx.root / 'prepare.lock'):
        for name in names:
            download(*[FILES[name][0], ctx.dl / name, FILES[name][1]])
        edm_dir = ctx.dl / f'edm-{EDM_COMMIT}'
        if not edm_dir.exists():
            archive = ctx.dl / 'edm.zip'
            download(f'https://github.com/NVlabs/edm/archive/{EDM_COMMIT}.zip', archive)
            extract = ctx.dl / f'.edm-extract-{os.getpid()}'
            extract.mkdir(exist_ok=True)
            try:
                with zipfile.ZipFile(archive) as z:
                    for member in z.infolist():
                        target = (extract / member.filename).resolve()
                        if not target.is_relative_to(extract.resolve()) or member.filename.split('/')[0] != edm_dir.name:
                            raise ValueError('Unexpected path in upstream EDM archive')
                        if (member.external_attr >> 16) & 0o170000 == 0o120000:
                            raise ValueError('Symlink members are not supported in the EDM archive')
                    z.extractall(extract)
                (extract / edm_dir.name).replace(edm_dir)
            finally:
                shutil.rmtree(extract, ignore_errors=True)
        sampler = edm_dir / 'torch_utils/misc.py'
        original = sampler.read_text()
        if 'super().__init__(dataset)' in original:
            sampler.write_text(original.replace('super().__init__(dataset)', 'super().__init__()'))
        atomic_json(ctx.root / 'assets.json', {
            'edm_commit': EDM_COMMIT,
            'files': {name: {'sha256': FILES[name][1], 'bytes': (ctx.dl / name).stat().st_size}
                      for name in FILES if (ctx.dl / name).exists()},
            'compatibility_patch': 'torch_utils/misc.py Sampler super().__init__() for modern PyTorch',
        })
    import_edm(ctx)


def import_edm(ctx):
    try:
        import distutils.util
    except ImportError:
        shim = types.ModuleType('distutils.util')
        shim.strtobool = lambda v: int(str(v).lower() in ('y', 'yes', 't', 'true', 'on', '1'))
        sys.modules['distutils'] = types.ModuleType('distutils')
        sys.modules['distutils'].util = shim; sys.modules['distutils.util'] = shim
    location = str(ctx.dl / f'edm-{EDM_COMMIT}')
    if location not in sys.path:
        sys.path.insert(0, location)


def load_data(ctx, split):
    path = ctx.cache / f'cifar10_{split}.npz'
    with lock(ctx.cache / f'data_{split}.lock'):
        if not path.exists():
            import pandas as pd
            from PIL import Image
            table = pd.read_parquet(ctx.dl / f'cifar10-{split}.parquet')
            images = np.stack([np.asarray(Image.open(io.BytesIO(x['bytes'])).convert('RGB')) for x in table['img']])
            atomic_npz(path, images=images.transpose(0, 3, 1, 2).copy(), labels=table['label'].to_numpy().astype(np.int64))
    with np.load(path) as data:
        return torch.from_numpy(data['images'].copy()), torch.from_numpy(data['labels'].copy())


def subset(images, labels, n):
    indices = torch.cat([torch.nonzero(labels == c).flatten()[:n // 10] for c in range(10)])
    if len(indices) != n:
        raise ValueError('Expected a balanced subset with n divisible by ten')
    return images[indices].float() / 127.5 - 1, labels[indices], indices


def release(*objects):

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def to_uint8(x):
    return (x * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu()


@torch.no_grad()
def D(net, x, sigma, labels=None):
    s = torch.full((len(x),), sigma, device=x.device)
    c = None if labels is None else F.one_hot(labels, 10).float().to(x.device)
    return net(x, s, c).float()


@torch.no_grad()
def edm_sample(denoise, noise, device, record=False):
    i = torch.arange(18, dtype=torch.float64)
    sigmas = (80. ** (1 / 7) + i / 17 * (0.002 ** (1 / 7) - 80. ** (1 / 7))) ** 7
    levels = sigmas.tolist() + [0.]
    x = noise.to(device) * levels[0]
    history = []
    for s, next_s in zip(levels[:-1], levels[1:]):
        estimate = denoise(x, s)
        if record:
            history.append((s, x.cpu(), estimate.cpu()))
        direction = (x - estimate) / s
        euler = x + (next_s - s) * direction
        x = (x + (next_s - s) * (direction + (euler - denoise(euler, next_s)) / next_s) / 2
             if next_s > 0 else euler)
    return (x, history) if record else x


def initial_noise(n, seed):
    return torch.randn(n, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def sample_batched(ctx, denoise_factory, n, seed, labels=None):
    noise = initial_noise(n, seed)
    outputs = []
    for start in range(0, n, ctx.batch):
        stop = min(start + ctx.batch, n)
        lab = labels[start:stop] if labels is not None else None
        outputs.append(to_uint8(edm_sample(denoise_factory(lab), noise[start:stop], ctx.device)))
        if start == 0 or stop == n:
            log(f'sampled {stop}/{n}')
    return torch.cat(outputs)


def load_pretrained(ctx, kind):
    with open(ctx.dl / f'edm-cifar10-32x32-{kind}-vp.pkl', 'rb') as f:
        return pickle.load(f)['ema'].to(ctx.device).eval().requires_grad_(False)


def cfg_factory(uncond, cond, w):
    def factory(labels):
        def denoise(x, s):
            if w == 1:
                return D(cond, x, s, labels)
            u = D(uncond, x, s)
            return u if w == 0 else u + w * (D(cond, x, s, labels) - u)
        return denoise
    return factory


def own_factory(net, w):
    def factory(labels):
        def denoise(x, s):
            if w == 1:
                return D(net, x, s, labels)
            u = D(net, x, s)
            return u if w == 0 else u + w * (D(net, x, s, labels) - u)
        return denoise
    return factory


def save_grid(ctx, name, rows, title, count=10):
    fig, axes = plt.subplots(len(rows), count, figsize=(1.15 * count + 1.4, 1.3 * len(rows)), squeeze=False)
    for r, (label, images) in enumerate(rows.items()):
        for j, ax in enumerate(axes[r]):
            ax.set_xticks([]); ax.set_yticks([])
            if j < len(images):
                image = images[j]
                if torch.is_tensor(image): image = image.numpy()
                ax.imshow(image.transpose(1, 2, 0))
            else:
                ax.axis('off')
        axes[r, 0].set_ylabel(label, rotation=0, ha='right', va='center', fontsize=8)
    fig.suptitle(title + (' [SMOKE: NON-SUBMISSION]' if ctx.args.smoke else ''))
    fig.tight_layout(); fig.savefig(ctx.fig / name, dpi=160, bbox_inches='tight'); plt.close(fig)


def save_trajectory(ctx, name, history, title):
    steps = [0, 3, 6, 8, 10, 12, 14, 17]
    rows = len(history[0][1])
    fig, axes = plt.subplots(2 * rows, len(steps), figsize=(11, 2.6 * rows), squeeze=False)
    for j, k in enumerate(steps):
        s, x, estimate = history[k]
        for i in range(rows):
            axes[2*i, j].imshow(to_uint8(x[i] / math.sqrt(1 + s*s)).permute(1, 2, 0))
            axes[2*i+1, j].imshow(to_uint8(estimate[i]).permute(1, 2, 0))
        axes[0, j].set_title(f'sigma={s:.3g}', fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    for i in range(rows):
        axes[2*i, 0].set_ylabel('noisy x', rotation=0, ha='right', va='center')
        axes[2*i+1, 0].set_ylabel('D(x;sigma)', rotation=0, ha='right', va='center')
    fig.suptitle(title + (' [SMOKE: NON-SUBMISSION]' if ctx.args.smoke else ''))
    fig.tight_layout(); fig.savefig(ctx.fig / name, dpi=160, bbox_inches='tight'); plt.close(fig)
    atomic_npz(ctx.samples / name.replace('.png', '.npz'), sigmas=np.array([h[0] for h in history]),
               noisy=np.stack([h[1].numpy() for h in history]), denoised=np.stack([h[2].numpy() for h in history]))


class ClassifierBlock(torch.nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(cout)
        self.conv2 = torch.nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = torch.nn.BatchNorm2d(cout)
        self.downsample = (torch.nn.Sequential(torch.nn.Conv2d(cin, cout, 1, stride, bias=False),
                                             torch.nn.BatchNorm2d(cout)) if stride != 1 or cin != cout else None)
    def forward(self, x):
        out = self.bn2(self.conv2(torch.relu(self.bn1(self.conv1(x)))))
        return torch.relu(out + (x if self.downsample is None else self.downsample(x)))


class ResNet56(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = torch.nn.BatchNorm2d(16)
        def stage(cin, cout, stride):
            return torch.nn.Sequential(ClassifierBlock(cin, cout, stride), *[ClassifierBlock(cout, cout, 1) for _ in range(8)])
        self.layer1, self.layer2, self.layer3 = stage(16, 16, 1), stage(16, 32, 2), stage(32, 64, 2)
        self.fc = torch.nn.Linear(64, 10)
    def forward(self, x):
        x = self.layer3(self.layer2(self.layer1(torch.relu(self.bn1(self.conv1(x))))))
        return self.fc(x.mean((2, 3)))


class Evaluator:
    def __init__(self, ctx):
        from metrics import GaussianReference
        self.ctx = ctx
        with open(ctx.dl / 'inception-2015-12-05.pkl', 'rb') as f:
            self.detector = pickle.load(f).to(ctx.device).eval().requires_grad_(False)
        self.classifier = ResNet56()
        self.classifier.load_state_dict(torch.load(ctx.dl / 'cifar10_resnet56-187c023a.pt', map_location='cpu', weights_only=True))
        self.classifier.to(ctx.device).eval().requires_grad_(False)
        with np.load(ctx.dl / 'cifar10-32x32.npz') as ref:
            self.mean = ref['mu'].copy(); self.cov = ref['sigma'].copy()
        self.reference = GaussianReference(self.mean, self.cov)
        self.class_references = None

    @torch.no_grad()
    def features(self, images):
        result = []
        for start in range(0, len(images), self.ctx.batch):
            result.append(self.detector(images[start:start+self.ctx.batch].to(self.ctx.device), return_features=True).float().cpu().numpy())
        return np.concatenate(result)

    @torch.no_grad()
    def classify(self, images):
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
        result = []
        for start in range(0, len(images), self.ctx.batch):
            x = (images[start:start+self.ctx.batch].float() / 255 - mean) / std
            result.append(self.classifier(x.to(self.ctx.device)).argmax(1).cpu().numpy())
        return np.concatenate(result)

    def score(self, images, labels=None, class_reference=None):
        from metrics import GaussianReference
        features = self.features(images)
        result = {'n_images': len(images), 'fid': float(self.reference.fid(features)),
                  'fid_reference': '50,000 real CIFAR-10 training images, official EDM statistics'}
        if labels is not None:
            labels = np.asarray(labels)
            predicted = self.classify(images)
            result['accuracy'] = float((predicted == labels).mean())
            result['predicted_class_counts'] = np.bincount(predicted, minlength=10).tolist()
            if class_reference is not None:
                if self.class_references is None:
                    self.class_references = [GaussianReference(class_reference['mean'][c], class_reference['cov'][c]) for c in range(10)]
                per_class = [float(self.class_references[c].fid(features[labels == c])) for c in range(10)]
                result['fid_per_class'] = per_class; result['fid_class'] = float(np.mean(per_class))
                result['n_per_class'] = [int((labels == c).sum()) for c in range(10)]
        return result


def class_reference(ctx, evaluator):
    path = ctx.cache / 'class_reference.npz'
    with lock(ctx.cache / 'class_reference.lock'):
        if not path.exists():
            images, labels = load_data(ctx, 'train')
            if ctx.args.smoke:
                ids = torch.cat([torch.nonzero(labels == c).flatten()[:20] for c in range(10)])
                images, labels = images[ids], labels[ids]
            feature_path = ctx.cache / 'real_inception_features.npy'
            if not feature_path.exists():
                temp = feature_path.with_name(feature_path.name + '.tmp')
                values = np.lib.format.open_memmap(temp, mode='w+', dtype=np.float32, shape=(len(images), 2048))
                for start in range(0, len(images), ctx.batch):
                    values[start:start+ctx.batch] = evaluator.features(images[start:start+ctx.batch])
                    if start % (ctx.batch * 50) == 0:
                        log(f'real reference features {start}/{len(images)}')
                values.flush(); del values; temp.replace(feature_path)
            values = np.load(feature_path, mmap_mode='r')
            means, covs = [], []
            for c in range(10):
                f = np.asarray(values[labels.numpy() == c], dtype=np.float64)
                means.append(f.mean(0)); covs.append(np.cov(f, rowvar=False, ddof=1))
            atomic_npz(path, mean=np.stack(means), cov=np.stack(covs), n_real=np.array(len(images)))
            del images, labels, values
    with np.load(path) as data:
        return {k: data[k].copy() for k in data.files}


def classifier_check(ctx, evaluator):
    path = ctx.samples / 'classifier_check.json'
    if path.exists(): return
    images, labels = load_data(ctx, 'test')
    if ctx.args.smoke: images, labels = images[:100], labels[:100]
    predicted = evaluator.classify(images)
    atomic_json(path, {'n_test': len(images), 'accuracy': float((predicted == labels.numpy()).mean()), **ctx.provenance})


def generate_illustrations(ctx, uncond, cond):
    if (ctx.samples / 'illustrations_complete.json').exists(): return
    images = sample_batched(ctx, cfg_factory(uncond, cond, 0), 30, 0)
    save_grid(ctx, 'unconditional_samples.png', {f'images {k*10+1}-{k*10+10}': images[k*10:(k+1)*10] for k in range(3)}, 'Unconditional EDM, seed 0')
    atomic_npz(ctx.samples / 'unconditional_grid.npz', images=images.numpy())
    rows = {}
    for c in range(10):
        labels = torch.full((8,), c)
        rows[CLASSES[c]] = sample_batched(ctx, cfg_factory(uncond, cond, 1), 8, 1, labels)
    save_grid(ctx, 'conditional_samples.png', rows, 'Conditional EDM: paired initial noise across classes, seed 1', 8)
    atomic_npz(ctx.samples / 'conditional_grid.npz', **{k: v.numpy() for k, v in rows.items()})
    labels = torch.full((8,), 3)
    rows = {f'w={w:g}': sample_batched(ctx, cfg_factory(uncond, cond, w), 8, 2, labels) for w in WEIGHTS}
    save_grid(ctx, 'cfg_cat_samples.png', rows, 'CFG toward cat: paired initial noise, seed 2', 8)
    atomic_npz(ctx.samples / 'cfg_cat_grid.npz', **{k: v.numpy() for k, v in rows.items()})
    for w, name in [(0, 'unconditional'), (1, 'conditional_w1'), (4, 'cfg_w4')]:
        _, history = edm_sample(cfg_factory(uncond, cond, w)(torch.full((3,), 3)), initial_noise(3, 0), ctx.device, record=True)
        save_trajectory(ctx, f'trajectory_{name}.png', history, f'{name}: cat condition when applicable; paired seed 0')
    atomic_json(ctx.samples / 'illustrations_complete.json', ctx.provenance)
    atomic_json(ctx.samples / 'questions_to_answer.json', {
        'part3': ['At which noise level does the class first appear in D(x;sigma)? Is it earlier with w=4?',
                  'From which noise level onward does the image barely change?',
                  'How do w=4 estimates differ from w=1 at low noise?'],
        'part5': 'Which w would you choose, and what does each measure miss? Interpret the actual images and numbers.',
        'status': 'Student interpretation required after inspecting generated results; no answers fabricated.'})


def command_prepare(ctx):
    prepare_assets(ctx, ctx.args.scope)
    load_data(ctx, 'train'); load_data(ctx, 'test')
    if ctx.args.class_reference:
        ctx.require_compute(); prepare_assets(ctx, 'metrics')
        evaluator = Evaluator(ctx); class_reference(ctx, evaluator); classifier_check(ctx, evaluator)
    log(f'Prepared {ctx.root}')


def command_sample(ctx):
    ctx.require_compute(); prepare_assets(ctx, 'all')
    n = ctx.args.n_eval
    if n % 10 or n < 20: raise ValueError('--n-eval must be >=20 and divisible by ten')
    if not ctx.args.smoke and n != 1000:
        raise ValueError('Checkpoint protocol requires 1,000 images per setting; use --smoke for smaller checks')
    uncond, cond = load_pretrained(ctx, 'uncond'), load_pretrained(ctx, 'cond')
    if not ctx.args.skip_illustrations:
        with lock(ctx.samples / 'illustrations.lock'):
            generate_illustrations(ctx, uncond, cond)
    labels = torch.arange(n) % 10
    for w in ctx.args.weights:
        path = ctx.samples / f'cfg_w{w:g}_n{n}.npz'
        if not path.exists():
            images = sample_batched(ctx, cfg_factory(uncond, cond, w), n, 1000, labels)
            atomic_npz(path, images=images.numpy(), labels=labels.numpy(), w=np.array(w), seed=np.array(1000))
            save_grid(ctx, f'cfg_w{w:g}_examples.png', {f'class {c}': images[labels == c][:10] for c in range(10)}, f'CFG w={w:g}: first ten images per requested class')
    del uncond, cond; release()
    evaluator = Evaluator(ctx)
    reference = class_reference(ctx, evaluator)
    classifier_check(ctx, evaluator)
    for w in ctx.args.weights:
        result_path = ctx.samples / f'cfg_w{w:g}_n{n}.json'
        if result_path.exists():
            log(f'reusing metrics w={w:g}'); continue
        with np.load(ctx.samples / f'cfg_w{w:g}_n{n}.npz') as data:
            images = torch.from_numpy(data['images'].copy()); lab = data['labels'].copy()
        started = time.monotonic()
        result = evaluator.score(images, lab, reference if w != 0 else None)
        result.update(w=float(w), fid_class=result.get('fid_class'), seed=1000, seconds=time.monotonic()-started, **ctx.provenance)
        atomic_json(result_path, result)
        log(f'w={w:g}: accuracy={result["accuracy"]:.4f}, FID={result["fid"]:.4f}, FID_class={result["fid_class"]}')
    command_figures(ctx)


def small_model(ctx):
    from training.networks import EDMPrecond
    return EDMPrecond(img_resolution=32, img_channels=3, label_dim=10, model_type='SongUNet',
                      label_dropout=0.1, model_channels=64, channel_mult=[1, 2, 2], num_blocks=2,
                      attn_resolutions=[16], dropout=0., embedding_type='positional', encoder_type='standard',
                      decoder_type='standard', channel_mult_noise=1, resample_filter=[1, 1]).to(ctx.device)


def capture_rng(gen):
    return {'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            'numpy': np.random.get_state(), 'python': random.getstate(), 'batch_generator': gen.get_state()}


def restore_rng(rng, gen):
    torch.set_rng_state(rng['torch']); gen.set_state(rng['batch_generator'])
    if rng['cuda'] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(rng['cuda'])
    np.random.set_state(rng['numpy']); random.setstate(rng['python'])


def read_jsonl(path):
    if not path.exists(): return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try: rows.append(json.loads(line))
            except json.JSONDecodeError: break
    return rows


def command_train(ctx):
    ctx.require_compute(); prepare_assets(ctx, 'data')
    from training.loss import EDMLoss
    args = ctx.args
    folder = ctx.root / f'training{args.size}'; folder.mkdir(exist_ok=True)
    if args.steps < 1 or args.snapshots < 1 or args.steps < args.snapshots or args.steps % args.snapshots:
        raise ValueError('--steps must be divisible by --snapshots and >= snapshots')
    if not args.smoke and (args.steps != 20000 or args.snapshots != 5):
        log('NOTICE: non-default training duration; actual settings will be disclosed in results. Required evaluation sample counts remain 1,000.')
    images, labels = load_data(ctx, 'train'); x_train, y_train, indices = subset(images, labels, args.size)
    del images, labels
    config = {'size': args.size, 'steps': args.steps, 'snapshots': args.snapshots, 'train_batch': args.train_batch,
              'lr': 2e-4, 'label_dropout': .1, 'seed': 0, 'architecture': 'SongUNet channels=64, mult=[1,2,2], blocks=2',
              'subset_indices': indices.tolist(), 'ema': '0.9 through update1000; 0.999 subsequently', **ctx.provenance}
    last = folder / 'latest.pt'; logs = folder / 'train.jsonl'
    with lock(folder / 'train.lock'):
        torch.manual_seed(0); random.seed(0); np.random.seed(0)
        net = small_model(ctx).train(); ema = copy.deepcopy(net).eval().requires_grad_(False)
        optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
        loss_fn, gen = EDMLoss(), torch.Generator().manual_seed(0)
        start_step = 0
        if last.exists():
            state = torch.load(last, map_location='cpu', weights_only=False)
            for key in ('size', 'steps', 'snapshots', 'train_batch', 'lr', 'label_dropout', 'seed', 'architecture'):
                if state['config'][key] != config[key]:
                    raise ValueError(f'Cannot resume with changed {key}: {state["config"][key]} vs {config[key]}. Use a new --work-dir.')
            net.load_state_dict(state['net']); ema.load_state_dict(state['ema']); optimizer.load_state_dict(state['optimizer'])
            restore_rng(state['rng'], gen); start_step = state['step']
            old = [r for r in read_jsonl(logs) if r['step'] <= start_step]
            logs.write_text(''.join(json.dumps(r) + '\n' for r in old))
            log(f'resuming size={args.size} from update {start_step}')
        elif logs.exists():
            raise RuntimeError('Log exists without latest.pt; use a fresh work directory or inspect interrupted run manually')
        atomic_json(folder / 'config.json', {**config, 'parameters': sum(p.numel() for p in net.parameters())})
        interval = args.steps // args.snapshots
        started = time.monotonic()
        def save_state(step):
            atomic_torch(last, {'step': step, 'net': net.state_dict(), 'ema': ema.state_dict(),
                                'optimizer': optimizer.state_dict(), 'rng': capture_rng(gen), 'config': config})
        if start_step == 0: save_state(0)
        step = start_step
        try:
            with open(logs, 'a', buffering=1) as f:
                for step in range(start_step + 1, args.steps + 1):
                    ids = torch.randint(len(x_train), (args.train_batch,), generator=gen)
                    c = F.one_hot(y_train[ids], 10).float().to(ctx.device)
                    loss = loss_fn(net, x_train[ids].to(ctx.device), c).mean()
                    if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite loss at step {step}')
                    optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
                    with torch.no_grad():
                        decay = .9 if step <= 1000 else .999
                        for p_ema, p in zip(ema.parameters(), net.parameters()): p_ema.lerp_(p, 1 - decay)
                    row = {'step': step, 'loss': float(loss.item()), 'session_seconds': time.monotonic() - started}
                    f.write(json.dumps(row) + '\n')
                    if step % 100 == 0:
                        log(f'size={args.size} update={step}/{args.steps} loss={row["loss"]:.4f} session_elapsed={row["session_seconds"]:.1f}s')
                    if step % interval == 0:
                        atomic_torch(folder / f'snapshot_{step:06d}.pt', {'step': step, 'ema': ema.state_dict(), 'config': config})
                    if step % args.save_every == 0 or step == args.steps or step % interval == 0: save_state(step)
        except KeyboardInterrupt:

            log('Interrupted. Resume from the last atomic latest.pt; any later log rows will be trimmed.')
            raise
        atomic_json(folder / 'training_complete.json', {'step': step, 'snapshots_saved': len(list(folder.glob('snapshot_*.pt'))), **config})
    command_figures(ctx)


def nearest_comparison(ctx, folder, net, images, labels, n):
    x_train, _, indices = subset(images, labels, n)
    samples = sample_batched(ctx, own_factory(net, 0), 100, 20, torch.arange(100) % 10)
    test_images, _ = load_data(ctx, 'test')
    def distances(value):
        return torch.cdist(value.float().flatten(1) / 127.5 - 1, x_train.flatten(1)).min(1)
    d_gen, i_gen = distances(samples); d_test, _ = distances(test_images[:100])
    save_grid(ctx, f'subset{n}_nearest.png', {'generated': samples[:10], 'nearest training': images[indices][i_gen[:10]]}, f'{n} training images: generated samples and nearest pixel neighbors')
    atomic_npz(folder / 'nearest_images.npz', samples=samples.numpy(), nearest=images[indices][i_gen].numpy(),
               generated_distances=d_gen.numpy(), test_distances=d_test.numpy())
    return {'metric': 'Euclidean pixel distance in [-1,1]', 'n_generated': 100, 'n_test': 100,
            'generated_median': float(d_gen.median()), 'test_median': float(d_test.median())}


def command_evaluate_training(ctx):
    ctx.require_compute(); prepare_assets(ctx, 'metrics')
    n = ctx.args.n_eval
    if not ctx.args.smoke and n != 1000: raise ValueError('Snapshot FID requires 1,000 images in checkpoint mode')
    folder = ctx.root / f'training{ctx.args.size}'
    snapshots = sorted(folder.glob('snapshot_*.pt'))
    if not snapshots: raise FileNotFoundError(f'No snapshots yet in {folder}; run train first')
    evaluator = Evaluator(ctx)
    rows = []
    for path in snapshots:
        result_path = path.with_suffix('.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result['n_images'] != n: raise ValueError('Cached snapshot metric sample count differs')
            rows.append(result); continue
        state = torch.load(path, map_location='cpu', weights_only=False)
        net = small_model(ctx).eval().requires_grad_(False); net.load_state_dict(state['ema'])
        images = sample_batched(ctx, own_factory(net, 0), n, 10, torch.arange(n) % 10)
        result = evaluator.score(images)
        result.update(step=state['step'], size=ctx.args.size, seed=10, training_config=state['config'], **ctx.provenance)
        atomic_npz(path.with_suffix('.npz'), images=images.numpy())
        atomic_json(result_path, result); rows.append(result)
        save_grid(ctx, f'subset{ctx.args.size}_step{state["step"]}_samples.png', {'unconditional': images[:10]}, f'{ctx.args.size} train images, update {state["step"]}, FID {result["fid"]:.2f}')
        del net; release()
    final = snapshots[-1]
    state = torch.load(final, map_location='cpu', weights_only=False)
    net = small_model(ctx).eval().requires_grad_(False); net.load_state_dict(state['ema'])
    data, labels = load_data(ctx, 'train')
    nearest = nearest_comparison(ctx, folder, net, data, labels, ctx.args.size)
    cfg_rows, cfg_metrics = {}, {}
    for w in [0, 1, 2, 4]:
        requested = torch.arange(100) % 10
        generated = sample_batched(ctx, own_factory(net, w), 100, 30, requested)
        accuracy = float((evaluator.classify(generated) == requested.numpy()).mean())
        cfg_rows[f'w={w}, accuracy={accuracy:.0%}'] = generated[:10]
        cfg_metrics[str(w)] = {'accuracy': accuracy, 'n_images': 100}
        atomic_npz(folder / f'cfg_w{w}.npz', images=generated.numpy(), labels=requested.numpy())
    save_grid(ctx, f'subset{ctx.args.size}_cfg.png', cfg_rows, f'{ctx.args.size} training images: one-network CFG, paired seed 30')
    atomic_json(folder / 'evaluation.json', {'size': ctx.args.size, 'evaluated_snapshot': state['step'],
                                           'snapshots': rows, 'nearest': nearest, 'cfg': cfg_metrics, **ctx.provenance})
    command_figures(ctx)


def command_figures(ctx):
    with lock(ctx.root / 'figures.lock'):
        build_figures(ctx)


def build_figures(ctx):
    results = []
    for path in ctx.samples.glob('cfg_w*_n*.json'):
        row = json.loads(path.read_text())
        if 'w' in row: results.append(row)
    results.sort(key=lambda r: r['w'])
    if results:
        atomic_json(ctx.samples / 'cfg_sweep.json', {'results': results, 'required_weights': WEIGHTS,
                                                   'complete': {r['w'] for r in results} >= set(WEIGHTS)})
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
        for ax, metric, title in zip(axes, ['accuracy', 'fid', 'fid_class'], ['Label accuracy', 'FID, 1,000 images', 'Mean class FID, 100 images/class']):
            rows = [r for r in results if r.get(metric) is not None]
            ax.plot([r['w'] for r in rows], [r[metric] for r in rows], 'o-')
            ax.set(xlabel='Guidance w', ylabel=metric, title=title)
        if ctx.args.smoke: fig.suptitle('SMOKE: NON-SUBMISSION (see actual sample counts in JSON)')
        fig.tight_layout(); fig.savefig(ctx.fig / 'cfg_sweep.png', dpi=160); plt.close(fig)
        unconditional = next((r for r in results if r['w'] == 0 and 'predicted_class_counts' in r), None)
        if unconditional is not None:
            fig, ax = plt.subplots(figsize=(9, 3.8))
            ax.bar(CLASSES, unconditional['predicted_class_counts'])
            ax.set(ylabel='Generated images', title=f"Unconditional model (w=0): predicted classes of {unconditional['n_images']} images")
            ax.tick_params(axis='x', rotation=35)
            if ctx.args.smoke: fig.suptitle('SMOKE: NON-SUBMISSION')
            fig.tight_layout(); fig.savefig(ctx.fig / 'unconditional_class_histogram.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6)); any_loss = any_fid = False
    for size in (100, 1000):
        folder = ctx.root / f'training{size}'
        train = read_jsonl(folder / 'train.jsonl')
        if train:
            k = min(200, len(train)); losses = np.array([r['loss'] for r in train])
            axes[0].plot([r['step'] for r in train][k-1:], np.convolve(losses, np.ones(k)/k, mode='valid'), label=f'{size} images'); any_loss = True
        metrics = [json.loads(p.read_text()) for p in sorted(folder.glob('snapshot_*.json'))]
        if metrics:
            axes[1].plot([r['step'] for r in metrics], [r['fid'] for r in metrics], 'o-', label=f'{size} images'); any_fid = True
    axes[0].set(xlabel='Training update', ylabel='EDM loss (rolling mean)', yscale='log', title='Training loss')
    axes[1].set(xlabel='Training update', ylabel='FID', title='FID across snapshots (see JSON for sample count)')
    if any_loss: axes[0].legend()
    if any_fid: axes[1].legend()
    if any_loss or any_fid:
        if ctx.args.smoke: fig.suptitle('SMOKE: NON-SUBMISSION')
        fig.tight_layout(); fig.savefig(ctx.fig / 'training_curves.png', dpi=160)
    plt.close(fig)
    atomic_json(ctx.root / 'figure_index.json', {'figures': [str(p.relative_to(ctx.root)) for p in sorted(ctx.fig.glob('*.png'))], **ctx.provenance})


def sync(ctx):
    if ctx.device.type == 'cuda': torch.cuda.synchronize(ctx.device)


def command_benchmark(ctx):
    ctx.require_compute(); prepare_assets(ctx, 'all')
    from training.loss import EDMLoss
    args = ctx.args; results = {}
    uncond = load_pretrained(ctx, 'uncond')

    edm_sample(lambda x, s: D(uncond, x, s), initial_noise(2, 123), ctx.device)
    sync(ctx); start = time.perf_counter()
    generated = sample_batched(ctx, cfg_factory(uncond, None, 0), args.samples, 123)
    sync(ctx); results['unconditional_sample_seconds'] = time.perf_counter() - start
    results['sample_images'] = args.samples
    del uncond; release()
    images, labels = load_data(ctx, 'train'); x, y, _ = subset(images, labels, 100)
    torch.manual_seed(0); net = small_model(ctx).train(); optimizer = torch.optim.Adam(net.parameters(), lr=2e-4)
    loss_fn = EDMLoss()
    sync(ctx); start = time.perf_counter()
    for step in range(args.updates):
        ids = torch.arange(args.train_batch) % len(x)
        loss = loss_fn(net, x[ids].to(ctx.device), F.one_hot(y[ids], 10).float().to(ctx.device)).mean()
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
    sync(ctx); results['training_seconds'] = time.perf_counter()-start; results['training_updates'] = args.updates
    del net, optimizer; release()
    evaluator = Evaluator(ctx)
    sync(ctx); start = time.perf_counter(); feats = evaluator.features(generated); sync(ctx)
    results['inception_seconds'] = time.perf_counter()-start
    from metrics import fid_from_features
    start = time.perf_counter(); value = fid_from_features(feats, evaluator.mean, evaluator.cov)
    results['fid_algebra_seconds'] = time.perf_counter()-start
    results.update(benchmark_fid=float(value), note='Timing experiment only; not a checkpoint result; no extrapolated completion guarantee', **ctx.provenance)
    atomic_json(ctx.root / 'benchmark.json', results); log(json.dumps(results, indent=2))


def command_inspect(ctx):
    result = {'root': str(ctx.root), 'sample_metrics': [p.name for p in sorted(ctx.samples.glob('cfg_w*_n*.json'))],
              'figures': len(list(ctx.fig.glob('*.png'))), 'training': {}}
    for size in (100, 1000):
        folder = ctx.root / f'training{size}'; rows = read_jsonl(folder / 'train.jsonl')
        result['training'][str(size)] = {'last_logged_update': rows[-1]['step'] if rows else 0,
                                       'snapshots': [p.name for p in sorted(folder.glob('snapshot_*.pt'))],
                                       'complete': (folder / 'training_complete.json').exists(),
                                       'evaluated': (folder / 'evaluation.json').exists()}
    print(json.dumps(result, indent=2))


def parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--work-dir', type=Path, default=Path(__file__).resolve().parent / 'runs')
    common.add_argument('--device', default='cuda', help='e.g. cuda or cuda:0; CPU is smoke-only for computation')
    common.add_argument('--batch', type=int, default=64, help='Inference batch, preserving total evaluation sample count')
    common.add_argument('--cpu-threads', type=int, default=4)
    common.add_argument('--smoke', action='store_true', help='Mark non-submission and write to a separate cifar10_smoke tree')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', parents=[common]); prep.add_argument('--scope', choices=['data', 'metrics', 'models', 'all'], default='all'); prep.add_argument('--class-reference', action='store_true')
    sample = sub.add_parser('sample', parents=[common]); sample.add_argument('--n-eval', type=int, default=1000); sample.add_argument('--weights', type=float, nargs='+', default=WEIGHTS); sample.add_argument('--skip-illustrations', action='store_true')
    train = sub.add_parser('train', parents=[common]); train.add_argument('--size', type=int, choices=[100, 1000], required=True); train.add_argument('--steps', type=int, default=20000); train.add_argument('--snapshots', type=int, default=5); train.add_argument('--train-batch', type=int, default=64); train.add_argument('--save-every', type=int, default=500)
    evaluation = sub.add_parser('evaluate-training', parents=[common]); evaluation.add_argument('--size', type=int, choices=[100, 1000], required=True); evaluation.add_argument('--n-eval', type=int, default=1000)
    benchmark = sub.add_parser('benchmark', parents=[common]); benchmark.add_argument('--updates', type=int, default=100); benchmark.add_argument('--samples', type=int, default=64); benchmark.add_argument('--train-batch', type=int, default=64)
    sub.add_parser('figures', parents=[common]); sub.add_parser('inspect', parents=[common])
    return p


def main():
    args = parser().parse_args()
    if args.batch < 1 or args.cpu_threads < 1: raise ValueError('Batch and CPU thread count must be positive')
    for name in ('save_every', 'train_batch', 'updates', 'samples'):
        if hasattr(args, name) and getattr(args, name) < 1: raise ValueError(f'{name} must be positive')
    if hasattr(args, 'samples') and args.samples < 2: raise ValueError('Benchmark FID requires at least two samples')

    if args.command in ('inspect', 'figures'):
        args.device = 'cpu'
    elif args.command == 'prepare' and not args.class_reference:
        args.device = 'cpu'
    ctx = Context(args)
    globals()['command_' + args.command.replace('-', '_')](ctx)


if __name__ == '__main__':
    main()
