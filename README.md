<h1 align="center">Reliable Vision</h1>

<p align="center">
  <b>Teaching an image classifier to say how sure it is: calibration, conformal prediction sets, selective answering and detection of unseen classes, measured on CIFAR-10</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="DINOv2" src="https://img.shields.io/badge/DINOv2-ViT--S%2F14-0467DF">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="tests" src="https://github.com/Profesor47/reliable-vision/actions/workflows/tests.yml/badge.svg">
</p>

---

A classifier that is right 96.6 % of the time is still wrong on one image in thirty, and its top-class probability alone does not say which. This study takes two classifiers of very different quality, a logistic regression on frozen DINOv2 features (96.6 % test accuracy) and one on raw pixels (41.0 %), and measures four ways of attaching an honest statement of uncertainty to their predictions:

1. **Calibration.** Do predicted probabilities match observed frequencies, and does temperature scaling fix them?
2. **Conformal prediction.** Can the model return a *set* of labels that contains the true one with a chosen probability, for example 95 %, without any assumption about the model?
3. **Selective classification.** How much accuracy is gained by declining the least confident images?
4. **Open-set detection.** When an image comes from a class the model has never seen, which score notices?

<p align="center"><img src="assets/examples.png" width="88%" alt="Prediction sets for test images: single labels for easy images, several labels for ambiguous ones, and wrong labels for classes the model never saw"></p>

## Main findings

| Question | Answer, measured |
|---|---|
| Does split conformal prediction deliver the promised coverage? | Yes. Over 500 random calibration sets of 1,000 images, mean coverage was 95.00 % for a 95 % target, 99.0 % for 99 % and 90.0 % for 90 %, for both models; the spread of coverage across calibration sets matches the theoretical Beta distribution |
| What does a weak model pay for the same guarantee? | Set size. At 95 %, sets average 0.97 labels for the DINOv2 model and 6.7 labels for the pixel model (out of 10) |
| Does the guarantee hold within each class? | Not for plain conformal sets. With the pixel model, *automobile* is covered only 92.2 % of the time at a 95 % target; one threshold per class lifts every class to 95 % or above, for 0.3 more labels per set |
| Is temperature scaling enough for calibration? | It reduced the DINOv2 model's expected calibration error from 1.6 % to 0.3 %. On the pixel model it made the error larger (2.5 % to 4.0 %), because it optimises log-loss, which barely changed |
| What does abstaining buy? | Answering only the 80 % most confident test images raises DINOv2 accuracy from 96.6 % to 99.7 %. The pixel model only goes from 41.0 % to 45.7 % |
| Which score best detects unseen classes? | Distance to the nearest training images in feature space (AUROC 0.978 for cats, deer, dogs and horses unseen in training). Softmax confidence was the weakest (0.932) |
| Do conformal sets protect against unseen classes? | No. At 95 %, 53 % of images from unseen classes received a single, necessarily wrong, label |

## 1. Calibration

<p align="center"><img src="assets/reliability.png" width="88%" alt="Reliability diagrams before and after temperature scaling"></p>

The DINOv2 classifier is *under*-confident as trained: its strong L2 penalty (C = 0.005, chosen in [label-efficient-vision](https://github.com/Profesor47/label-efficient-vision)) shrinks the logits, so the learned temperature is below one (0.76) and sharpens them. Temperature scaling (Guo et al., 2017) was fitted on 1,000 held-out training images that no other step uses.

| Model | Test accuracy | Temperature | ECE before | ECE after | NLL before | NLL after |
|---|---|---|---|---|---|---|
| DINOv2 + logistic regression | 96.6 % | 0.76 | 1.6 % | **0.3 %** | 0.109 | 0.103 |
| Pixels + PCA + logistic regression | 41.0 % | 1.07 | 2.5 % | 4.0 % | 1.716 | 1.715 |

ECE uses 15 equal-width confidence bins on the 10,000 test images. The pixel model shows a limitation of temperature scaling that is easy to miss: a single scalar fitted for log-loss can move a different calibration measure in the wrong direction when the model is already close to calibrated.

## 2. Conformal prediction sets

Split conformal prediction (Vovk et al., 2005; Angelopoulos and Bates, 2023) turns any classifier into one that outputs a set of labels guaranteed to contain the true label with probability at least 1 − α, provided calibration and test images are exchangeable. Three ways of building the sets were compared:

- **LAC** (Sadinle et al., 2019) includes every label whose probability exceeds a calibrated threshold, which gives the smallest sets on average.
- **APS** (Romano et al., 2020) adds labels in order of probability until a calibrated amount of probability mass is reached, and adapts the set size to how hard the image is.
- **Class-conditional LAC** calibrates one threshold per class, so the guarantee holds within every class.

Each of 500 trials drew 1,000 calibration images at random from 14,000 held-out images (4,000 held-out training images and the 10,000 test images) and evaluated on the other 13,000. Probabilities are temperature-scaled; the temperature split is never used for calibration.

<p align="center"><img src="assets/conformal.png" width="92%" alt="Coverage over 500 calibration draws against theory, and per-class coverage for the pixel model"></p>

| Model | Target | Method | Coverage (mean ± s.d.) | Mean set size | Single-label sets | Worst class coverage |
|---|---|---|---|---|---|---|
| DINOv2 | 90 % | LAC | 90.0 ± 1.0 % | 0.91 | 90.7 % | 77.8 % |
| DINOv2 | 90 % | APS | 90.0 ± 1.1 % | 1.01 | 85.1 % | 88.4 % |
| DINOv2 | 95 % | LAC | 95.0 ± 0.8 % | 0.97 | 97.0 % | 89.4 % |
| DINOv2 | 95 % | APS | 95.0 ± 0.8 % | 1.11 | 86.4 % | 93.9 % |
| DINOv2 | 95 % | Class-conditional LAC | 95.5 ± 0.7 % | 1.00 | 96.0 % | 91.8 % |
| DINOv2 | 99 % | LAC | 99.0 ± 0.3 % | 1.13 | 90.4 % | 97.9 % |
| DINOv2 | 99 % | APS | 99.0 ± 0.4 % | 1.40 | 80.1 % | 98.5 % |
| DINOv2 | 99 % | Class-conditional LAC | 99.5 ± 0.3 % | 5.16 | 0.0 % | 97.8 % |
| Pixels | 95 % | LAC | 95.0 ± 0.7 % | 6.72 | 0.3 % | 92.2 % |
| Pixels | 95 % | APS | 95.0 ± 0.7 % | 6.96 | 0.3 % | 92.1 % |
| Pixels | 95 % | Class-conditional LAC | 95.5 ± 0.7 % | 7.03 | 0.2 % | 91.6 % |
| Pixels | 99 % | LAC | 99.0 ± 0.3 % | 8.81 | 0.0 % | 97.4 % |

"Worst class coverage" is the lowest per-class coverage within a trial, averaged over trials; the per-class figure above averages each class over trials. The full table for every model, method and level is in [`results/results.json`](results/results.json).

Three things stand out:

- **A set size below one is not an error.** When the model is more accurate than the target, LAC meets a 90 % target partly by returning *empty* sets (9.3 % of images): it declines rather than guesses. An empty set is a useful signal, but a system consuming these sets has to handle it.
- **Class-conditional guarantees need data per class.** At 99 % with about 100 calibration images per class, the per-class threshold has to be the most extreme calibration score, and the sets balloon to 5.2 labels. Conditional guarantees are only affordable with more calibration data or a looser target.
- **The guarantee is about the average, not each class.** The per-class panel shows plain LAC at 95 % covering *automobile* only 92.2 % of the time with the pixel model, because the classes that are easy for the model absorb the slack.

## 3. Selective classification

<p align="center"><img src="assets/selective.png" width="62%" alt="Accuracy against the share of images answered"></p>

| Model | Answer all | Answer the 90 % most confident | 80 % | 50 % | AURC (lower is better) |
|---|---|---|---|---|---|
| DINOv2 + logistic regression | 96.6 % | 99.4 % | 99.7 % | 100.0 % | 0.002 |
| Pixels + PCA + logistic regression | 41.0 % | 43.3 % | 45.7 % | 53.4 % | 0.445 |

Abstaining is only as useful as the ranking behind it: the DINOv2 model's confidence orders its mistakes almost perfectly, while the pixel model's confidence carries little information about which of its answers are right.

## 4. Unseen classes

A separate six-class classifier was trained only on airplane, automobile, bird, frog, ship and truck (98.3 % accuracy on those classes). It was then shown 4,000 test images of cats, deer, dogs and horses (near out-of-distribution: natural photos of animals it has never seen) and 2,000 MNIST handwritten digits (far out-of-distribution), embedded with the same frozen DINOv2 backbone.

<p align="center"><img src="assets/ood.png" width="92%" alt="Score distributions for known, near-unknown and far-unknown images"></p>

| Score (higher = familiar) | Near OOD: AUROC | Near OOD: FPR at 95 % TPR | Far OOD: AUROC | Far OOD: FPR at 95 % TPR |
|---|---|---|---|---|
| Max softmax probability (Hendrycks and Gimpel, 2017) | 0.932 | 42.9 % | 0.968 | 16.5 % |
| Energy (Liu et al., 2020) | 0.955 | 23.7 % | 0.994 | 0.3 % |
| Mahalanobis distance (Lee et al., 2018) | 0.963 | 17.1 % | **0.996** | **0.3 %** |
| k-NN distance, k = 50 (Sun et al., 2022) | **0.978** | **12.8 %** | 0.985 | 3.8 % |

FPR at 95 % TPR is the share of unseen-class images accepted as known when the threshold keeps 95 % of known-class images. The scores that look at the features (Mahalanobis, k-NN) beat the ones that only look at the classifier's output, most clearly on the hard, near-OOD case. Even the best score still accepts one unseen animal in eight.

**Conformal sets do not detect novelty.** A 95 % conformal predictor calibrated on the six known classes gave a single label to 96.2 % of known images, but also to 53.1 % of unseen animals and 36.3 % of digits. Every one of those labels is wrong, since the true class is not among the options. The rest received empty sets. The coverage guarantee assumes the test images come from the calibration distribution. An empty set is a hint, but a feature-space novelty score is the right tool for this.

## Method details

| Step | Details |
|---|---|
| Features | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m` via timm), frozen; images resized from 32 to 168 pixels; 384-dimensional CLS embedding |
| Strong model | standardised features, multinomial logistic regression, C = 0.005, trained on 45,000 training images |
| Weak model | raw pixels, standardised, PCA to 200 dimensions, multinomial logistic regression, C = 1 |
| Splits | the 5,000 held-out training images of label-efficient-vision: 1,000 fit the temperature, 4,000 join the 10,000 test images as the pool for conformal calibration and evaluation |
| Conformal | finite-sample quantile at ⌈(n + 1)(1 − α)⌉ / n; randomised APS; 500 random splits with n = 1,000 calibration images |
| Unknown classes | cat, deer, dog and horse removed from training, calibration and temperature fitting of the six-class model; MNIST: first 2,000 test digits, grey replicated to three channels |

## Reproducing

```bash
pip install -r requirements.txt
cd src
python -m reliable.features --out ../features                # DINOv2 features for CIFAR-10 (about an hour on a CPU)
python -m reliable.features --out ../features --mnist 2000   # MNIST digits for the far-OOD test
python -m reliable.run --features ../features --out ../results --figures ../assets   # about 3 minutes
cd .. && PYTHONPATH=src pytest -q tests
```

CIFAR-10 (Python version) and `mnist.npz` are looked up in `data/` or the Keras dataset cache; set `CIFAR10_ROOT` and `MNIST_NPZ` to point elsewhere.

## Layout

```text
src/reliable/
  data.py       CIFAR-10, MNIST, cached features, fixed splits
  features.py   frozen DINOv2 embeddings
  methods.py    temperature scaling, ECE, LAC / APS / class-conditional conformal sets,
                risk-coverage, MSP / energy / Mahalanobis / k-NN novelty scores
  run.py        every experiment in this README
  plots.py      figures
tests/          coverage on synthetic data, quantile edge cases, APS rule, metrics
results/        results.json with every number above
```

## Limitations

Coverage is guaranteed only under exchangeability. Here the calibration pool mixes held-out training images with test images, which come from the same collection process; under distribution shift, such as new cameras or seasons, the guarantee lapses, as the unseen-class experiment shows. Both classifiers are linear on fixed features, and fine-tuned networks are typically more over-confident, so calibration results will differ for them. The open-set split was chosen once, by meaning (vehicles, birds and frogs known; four mammals unknown), and other splits will give different numbers.

## References

- Angelopoulos, A. N. and Bates, S. (2023). Conformal prediction: a gentle introduction. *Foundations and Trends in Machine Learning*.
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML*.
- Hendrycks, D. and Gimpel, K. (2017). A baseline for detecting misclassified and out-of-distribution examples in neural networks. *ICLR*.
- Lee, K., Lee, K., Lee, H. and Shin, J. (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *NeurIPS*.
- Liu, W., Wang, X., Owens, J. and Li, Y. (2020). Energy-based out-of-distribution detection. *NeurIPS*.
- Oquab, M. et al. (2023). DINOv2: Learning robust visual features without supervision. arXiv:2304.07193.
- Romano, Y., Sesia, M. and Candès, E. (2020). Classification with valid and adaptive coverage. *NeurIPS*.
- Sadinle, M., Lei, J. and Wasserman, L. (2019). Least ambiguous set-valued classifiers with bounded error levels. *JASA*.
- Sun, Y., Ming, Y., Zhu, X. and Li, Y. (2022). Out-of-distribution detection with deep nearest neighbors. *ICML*.
- Vovk, V., Gammerman, A. and Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
- Geifman, Y., Uziel, G. and El-Yaniv, R. (2019). Bias-reduced uncertainty estimation for deep neural classifiers. *ICLR*.
