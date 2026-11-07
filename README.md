## Setup

I used RTX 4090 GPUs with Python 3.12, PyTorch 2.8.0, and CUDA 12.8.
Use a CUDA-enabled PyTorch environment, then run:

```bash
git clone https://github.com/xxzhangzzx/DSC180A-D32-Checkpoint.git
cd DSC180A-D32-Checkpoint
bash bootstrap.sh
```

The scripts download CIFAR-10, MNIST, and the pretrained models automatically.
The original course notebooks are in `vendor/`.

## Run the experiments

CIFAR-10:

```bash
bash run.sh cifar sample --n-eval 1000 --batch 64
bash run.sh cifar train --size 100 --steps 20000 --snapshots 5
bash run.sh cifar evaluate-training --size 100 --n-eval 1000 --batch 64
bash run.sh cifar train --size 1000 --steps 20000 --snapshots 5
bash run.sh cifar evaluate-training --size 1000 --n-eval 1000 --batch 64
bash run.sh cifar figures
```

The sampling command produces the sample grids, denoising trajectories, and
CFG results for `w = 0, 1, 1.5, 2, 3, 4`. Each setting uses 1,000 images.
The training evaluation produces snapshot FID, nearest-neighbor comparisons,
and CFG grids for each subset.

MNIST:

```bash
bash run.sh mnist train --device cuda --epochs 10
bash run.sh mnist evaluate --device cuda --n-eval 1000
bash run.sh mnist figures
```

This trains on all 60,000 training images with 10% label dropout, then evaluates
`w = 0, 1, 2, 4`. I chose 10 epochs and 1,000 generated images per weight.

## Results and notes

- CIFAR-10 figures: `runs/cifar10/figures/`
- CIFAR-10 metrics: `runs/cifar10/sampling/`, `runs/cifar10/training100/`, and `runs/cifar10/training1000/`
- MNIST figures and metrics: `runs/mnist/`
- Written answers and experiment notes: [notes.md](notes.md)

Saved results are in [results/gpu1](results/gpu1) and [results/gpu2](results/gpu2).
Recreate the report's three metric plots and four tables from these results:

```bash
python plot_results.py
```

The PNG plots and CSV tables are saved in `results/summary/`.
After running fresh experiments, use `python plot_results.py --runs runs`.
The sampling commands above produce the image grids and trajectories;
training evaluation produces the nearest-neighbor and subset CFG grids.
Datasets and large model checkpoints are excluded from the repo.

## References

- Karras et al., [Elucidating the Design Space of Diffusion-Based Generative Models](https://arxiv.org/abs/2206.00364)
- [NVIDIA EDM code](https://github.com/NVlabs/edm)
- October 28 course notebooks and assignment from Qingsong Wang and Yusu Wang.
