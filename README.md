# Class Guidance and Steering in Diffusion Models

**Zhixiang Zhang · DSC 180A · Domain D32 · Fall 2026**

I explored how well generated images conform to the desired category and its association with the quality of the images. Experiment one involved varying the amount of classifier free guidance for CIFAR-10 and MNIST and tested if small CIFAR-10 models copied the images they were trained on. Experiment two consisted of reproducing the CIFAR-10 test between noise alignment and RFM guidance. Since the experiments use different generators and evaluation approaches, FID values will be compared in each experiment.

## Get the code and inspect the saved results

```bash
git clone https://github.com/xxzhangzzx/DSC180A-D32-Q1Project.git
cd DSC180A-D32-Q1Project
```

The checkpoint experiments include saved metrics and sample images in `results/gpu1/` and `results/gpu2/`. The `PA7/` directory contains the executed notebook and its original report. Both can be viewed on GitHub without a GPU. [Checkpoint summaries](https://github.com/xxzhangzzx/DSC180A-D32-Q1Project/tree/main/results/summary) · [PA7 notebook and PDF](https://github.com/xxzhangzzx/DSC180A-D32-Q1Project/tree/main/PA7)

Use a Python 3.12 environment to regenerate the checkpoint summary plots and tables on the CPU using the saved run logs by executing the commands below. This will generate three PNG files and four CSV files inside `runs/saved-summary/` directory. Note that the accuracy in those CSV files is represented as a fraction, multiply it by 100.

```bash
python -m pip install 'numpy>=1.26,<3' 'matplotlib>=3.8,<4'
python plot_results.py --output runs/saved-summary
```

## GPU setup and data

I used Python 3.12, PyTorch 2.8.0, torchvision 0.23.0 and CUDA 12.8. The checkpoint experiments ran on RTX 4090 GPU, the steering replication ran on an NVIDIA L40S. To reproduce the experiments on a Linux machine with a compatible NVIDIA driver, Git and internet access, run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
bash bootstrap.sh
```

| Experiment | How the code obtains its inputs | Where the inputs are stored |
| --- | --- | --- |
| CIFAR-10 guidance | The runner downloads CIFAR-10 parquet files from \`uoft-cs/cifar10\`, NVIDIA EDM weights, the evaluation models and FID reference statistics. | \`runs/cifar10/downloads/\` for downloads and \`runs/cifar10/cache/\` for processed data |
| MNIST guidance | Torchvision downloads the digits. The evaluator comes with the repository. | \`data/\` for MNIST and \`assets/evaluator.pt\` for the frozen digit classifier |
| PA7 steering | Notebook section 0 downloads CIFAR-10 and the OpenAI CIFAR-10 diffusion checkpoint distributed by Training-Free-Guidance. | Under the notebook's working directory: \`cifar10/train_by_class/\` and \`na-rfm/data/checkpoints/openai_cifar10.pt\` |

## Reproduce the checkpoint experiments

Run from the repository root. The pretrained sweep uses 1000 samples per guidance weight. The two small CIFAR-10 runs each use 20000 training updates and save five snapshots. The MNIST run trains for ten epochs.

```bash
bash run.sh cifar sample --n-eval 1000 --batch 64
bash run.sh cifar train --size 100 --steps 20000 --snapshots 5
bash run.sh cifar evaluate-training --size 100 --n-eval 1000 --batch 64
bash run.sh cifar train --size 1000 --steps 20000 --snapshots 5
bash run.sh cifar evaluate-training --size 1000 --n-eval 1000 --batch 64
bash run.sh cifar figures

bash run.sh mnist train --device cuda --epochs 10
bash run.sh mnist evaluate --device cuda --n-eval 1000
bash run.sh mnist figures
python plot_results.py --runs runs --output runs/summary
```

## Reproduce the PA7 steering experiment

Open `PA7/narfm_cifar10_runpod.ipynb` and run its cells in order, or run the following from the repository root with the GPU environment active. The notebook compares five settings using the same 256 seeds per class and 100 DDIM steps.

```bash
python -m pip install nbconvert ipykernel
cd PA7
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --output narfm_cifar10_runpod.executed.ipynb narfm_cifar10_runpod.ipynb
cd ..
```

Section 0 installs the notebook dependencies and pins `na-rfm` to `8e9619bc6735b03d73056bfdc13dd3659b96e127` and `Training-Free-Guidance` to `f8d17f3ec2f0e7377dedf7b7bc62fad15f36cb77`. The notebook changes the evaluator's dataset name to `uoft-cs/cifar10` and imports `scipy.linalg._matfuncs_sqrtm` before importing `within_block_loop`. Its working directory is `/content` if present, then `/workspace` if present, otherwise the notebook's current directory. Generated outputs go under `na-rfm/results/replication/` within that directory.

## Find each result in the Q1 final report

The numbering below follows the **combined Q1 report**. For a fresh checkpoint run, summary files are in `runs/summary/`, CIFAR-10 grids in `runs/cifar10/figures/`, and the MNIST grid in `runs/mnist/eval_step_004690_n1000_seed20261106_steps16/`. The PA7 output names refer to the notebook's replication directory above.

| Final report item | Command or notebook section | Output files |
| --- | --- | --- |
| Table 1 and Figure 1 · RFM validation AUC, class means and PCA directions | PA7 Section 5a | `rfm_auc.csv`, `means_and_pca.png` |
| Table 2 and Figure 2 · pretrained CIFAR-10 guidance | `cifar sample`, then `plot_results.py` | `cifar_guidance.csv`, `cifar_metrics.png`; the classifier's real-image accuracy is in `classifier_check.json` |
| Table 3 and Figure 3 · snapshot FID and training loss of the small CIFAR-10 models | Both `cifar train` and `cifar evaluate-training` runs, then `plot_results.py` | `training_snapshots.csv`, `training_metrics.png` |
| Table 4 · nearest-image distances of the small CIFAR-10 models | `cifar evaluate-training` for each subset size, then `plot_results.py` | `nearest_images.csv` |
| Table 5 and Figures 4–5 · MNIST guidance | `mnist evaluate` produces the grid and metrics; `plot_results.py` writes the table and Figure 4 | `mnist_guidance.csv`, `mnist_metrics.png`, `cfg_grid.png`; network evaluations, pixel variance and the classifier's real-image accuracy are in `metrics.json` |
| Figure 6 · MNIST training loss | `mnist train` logs the loss; `mnist figures` plots it with a 100-update mean | `loss.jsonl`, `training_loss.png` |
| Table 6 · replication versus the paper | PA7 Section 5b generates samples; Section 5c evaluates and times them | `comparison.csv`, `timing.json`, one `quality.json` per setting |
| Figures A1–A3 · pretrained CIFAR-10 samples | `cifar sample` | A1: `unconditional_samples.png`. A2: `conditional_samples.png`. A3: `cfg_cat_samples.png`. |
| Figures A4–A6 · denoising trajectories | `cifar sample` | A4: `trajectory_unconditional.png`. A5: `trajectory_conditional_w1.png`. A6: `trajectory_cfg_w4.png`. |
| Figures A7–A10 · nearest training images and small-model guidance grids | `cifar evaluate-training` for each subset size | A7: `subset100_nearest.png`. A8: `subset100_cfg.png`. A9: `subset1000_nearest.png`. A10: `subset1000_cfg.png`. The grid accuracies are in each `evaluation.json`. |
| Figures A11–A15 · first 16 seeds per class | PA7 Section 5d | A11: `unguided_first16.png`. A12: `na3_first16.png`. A13: `na8_first16.png`. A14: `rfm_first16.png`. A15: `na_rfm_first16.png`. |
