# Checkpoint experiment notes

I adapted the October 28 assignment and the supplied [CIFAR-10 EDM notebook](vendor/cifar10_edm_lab.ipynb) and [MNIST guidance notebook](vendor/guidance_mnist.ipynb). The CIFAR experiments use NVIDIA's EDM implementation associated with Karras et al., *Elucidating the Design Space of Diffusion-Based Generative Models* (2022). Reproduction commands are in the [README](README.md).

## Part 3: trajectories

The [w=1](results/gpu1/cifar10/figures/trajectory_conditional_w1.png) and [w=4](results/gpu1/cifar10/figures/trajectory_cfg_w4.png) figures request cats from the same three initial noise samples. They use 18 Heun noise levels, with eight displayed. Upper rows show scaled noisy states, x/sqrt(1+sigma²); lower rows show clean estimates.

**At which noise level does the class first show in D(x;σ)? Is it earlier with w=4?** At w=4, cat heads and ears are recognizable in the first and third examples around sigma=3.26; the second is clearer by 1.09. At w=1, cat structure becomes clearer around 1.09, while the second example remains soft until about 0.296. Stronger guidance appears earlier in these examples, but recognition is subjective.

**From which noise level on does the image barely change?** The broad layout is mostly established by sigma=1.09. Clean estimates change little after 0.296, especially between 0.0599 and 0.002. The noisy states still contain visible noise at 0.296. These are approximate observations from the displayed levels.

**How do the w=4 estimates differ from the w=1 ones at low noise?** They have stronger contrast and more distinct orange/brown markings. Guidance also changes content: the first pale, sideways cat at w=1 becomes an upright orange cat at w=4. It does more than sharpen the same image.

## Part 5: guidance choice and metric limits

I would choose **w=1.5** in the [pretrained sweep](results/gpu1/cifar10/sampling/cfg_sweep.json): accuracy is 98.7%, FID is 31.285, and mean class FID is lowest at 107.823. At w=1, accuracy is 95.7% and FID is slightly better, 30.938, but class FID is 111.296. The [paired grid](results/gpu1/cifar10/figures/cfg_cat_samples.png) shows clearer faces with moderate guidance; larger weights produce stronger colors and exaggerated features.

Accuracy measures requested-label agreement, not realism or variety. The evaluator reaches 94.38% on real test images. Overall FID ignores requested labels. Class FID checks each requested class but uses only 100 generated images per class. At w=0, requested labels are ignored and class FID is omitted under the course protocol. Each weight uses the same noise bank and 1,000 samples; small score differences need repeated runs. These scores are not directly comparable with published 50,000-sample FID.

## Part 6: small-subset training

Both fresh models completed 20,000 updates with batch size 64 and 10% label dropout. Training loss decreased, but FID worsened at every measured snapshot. From updates 4,000 to 20,000, FID rose from 79.36 to 107.06 for [100 training images](results/gpu1/cifar10/training100/evaluation.json), and from 90.53 to 128.21 for [1,000 images](results/gpu2/cifar10/training1000/evaluation.json). Each snapshot uses 1,000 unconditional samples against the full CIFAR-10 reference.

The [100-image neighbor grid](results/gpu1/cifar10/figures/subset100_nearest.png) shows near copies of training images. Median pixel distance to the training subset is 1.27 for generated images versus 23.67 for held-out test images. For [1,000 images](results/gpu2/cifar10/figures/subset1000_nearest.png), these medians are 14.24 and 21.25. One cat closely matches its training neighbor, but most displayed pairs differ visibly. This supports much stronger memorization in the 100-image run. The neighbor reference sets differ in size, and the same update budget exposes each 100-image training example about ten times as often. The larger subset did not achieve better FID here.

On the separate 100-sample CFG checks, accuracy at w=0/1/2/4 is 9/96/99/100% for the 100-image model and 6/45/76/84% for the 1,000-image model. Stronger guidance improves class control, but high accuracy can coexist with memorization.

## MNIST

The course U-Net trained from scratch on all 60,000 images for ten epochs: 4,690 updates and 600,000 presentations, with 10% null labels. In the [evaluation](results/gpu2/mnist/eval_step_004690_n1000_seed20261106_steps16/metrics.json), 1,000 samples per weight give accuracy 9.5/96.7/100/100% and FID-M 220.39/33.89/100.25/239.72 at w=0/1/2/4. I prefer w=1: higher guidance clarifies the displayed six but thickens several strokes and worsens FID-M. Chance accuracy at w=0 is expected because labels are ignored. FID-M uses the frozen classifier's 128-dimensional features and 10,000 real test images, so it cannot be compared numerically with CIFAR FID.
