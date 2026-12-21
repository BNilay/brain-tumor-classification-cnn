# Brain Tumor MRI Classification & Regional Robustness

A comparative deep learning coursework project for three-class brain tumor classification from contrast-enhanced T1-weighted MRI slices. The study compares a custom CNN with three ImageNet-pretrained backbones and investigates how localized Gaussian blur affects classification performance.

## Overview

- Four CNN architectures: Custom CNN, ResNet50, MobileNetV2, and EfficientNetB0.
- Patient-disjoint training, validation, and test partitions to prevent slices from the same patient crossing splits.
- Class-weighted training, validation-loss checkpointing, and model diagnostics.
- Matched-pixel-count inside/outside tumor blur at two strengths.
- Class-level recall, changes from correct to incorrect predictions (and vice versa), and paired patient-cluster bootstrap confidence intervals.

## Dataset

[Brain tumor dataset — Jun Cheng, Figshare, version 5](https://doi.org/10.6084/m9.figshare.1512427.v5), licensed CC BY 4.0 by its author. The dataset comprises 3,064 contrast-enhanced T1-weighted MRI slices from 233 patients, with tumor masks and class labels. The original data are downloaded from the publisher's repository by the notebook and are not bundled here.

| Split | Patients | Slices | Meningioma | Glioma | Pituitary tumor |
|---|---:|---:|---:|---:|---:|
| Train | 163 | 2,153 | 514 | 980 | 659 |
| Validation | 35 | 457 | 111 | 236 | 110 |
| Test | 35 | 454 | 83 | 210 | 161 |
| Total | 233 | 3,064 | 708 | 1,426 | 930 |

Images are resized to 128 × 128 × 1 and divided by their maximum intensity (with a minimum denominator of 1). Masks are resized using nearest-neighbor interpolation. GroupShuffleSplit uses patient IDs as groups, with a fixed random state of 42. The recorded split has no patient overlap.

## Model training

The final custom CNN has three Conv2D–ReLU–MaxPooling blocks (32, 64, 128 filters), global average pooling, a 128-unit dense layer, dropout (0.3) and a three-class softmax output. Earlier batch-normalized variants are retained in the notebook as validation-based troubleshooting experiments; the final custom model omits batch normalization.

Transfer learning uses frozen ImageNet backbones, grayscale-to-three-channel conversion, architecture-specific input preprocessing, and the same classification head. The final four models were trained using Adam (initial learning rate 0.001), sparse categorical cross-entropy, balanced class weights, batch size 32 and at most 30 epochs. Early stopping, learning rate reduction and selection of the best validation-loss checkpoints were used.

## Held-out test results

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Total parameters |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 73.13% | 74.59% | 76.70% | 71.73% | 109,571 |
| ResNet50 | 84.36% | 80.87% | 82.37% | 81.35% | 23,850,371 |
| MobileNetV2 | 87.00% | 83.62% | 85.15% | 84.23% | 2,422,339 |
| EfficientNetB0 | **87.44%** | **84.79%** | **87.70%** | **85.70%** | 4,213,926 |

EfficientNetB0 achieved the highest observed test accuracy and macro F1; MobileNetV2 achieved similar performance with fewer parameters. This ranking is descriptive, not a claim of statistically significant superiority.

![Held-out test accuracy and macro F1](figures/figure_1_model_comparison.png)

## Regional blur experiment

For each of the 454 test slices, the tumor mask defined an inside region. The outside region contained the same number of nearest nonzero image pixels outside the tumor mask, selected using Euclidean distance to the tumor. Regions did not overlap. This is an image-based neighborhood, not an anatomical segmentation of healthy tissue.

| Condition | Region | Gaussian sigma |
|---|---|---:|
| D0 | Original | — |
| D1 | Inside tumor | 1 |
| D2 | Inside tumor | 3 |
| D3 | Outside tumor | 1 |
| D4 | Outside tumor | 3 |

Only pixels in the designated region were replaced with their Gaussian-filtered values. All other pixels were checked to remain unchanged. The same four trained checkpoints were evaluated across conditions without retraining.

![Change in macro F1 relative to original images, percentage points](figures/figure_2_regional_impact.png)

### Paired patient-level bootstrap

The analysis resampled the 35 held-out patients with replacement (2,000 replicates, seed 42), retaining all eligible slices of each sampled patient and using the same resampling indices across conditions. The percentile intervals account for within-patient clustering. The plot compares macro F1 under inside versus outside blur at matched strength.

![Inside minus outside macro F1 with 95% confidence intervals, percentage points](figures/figure_3_bootstrap_ci.png)

For heavy blur, ResNet50 and MobileNetV2 had higher macro F1 under inside blur than under outside blur (+3.44 and +5.22 percentage points, respectively; nominal 95% intervals excluded zero). Custom CNN showed no observed difference; EfficientNetB0 showed a small negative difference with an interval spanning zero. Some blur conditions improved observed metrics relative to original images; the experiment does not show that blurring improves clinical diagnosis.

This is an incremental, controlled robustness comparison, not a claim to be the first regional perturbation study or a novel network architecture.

## Repository structure

```text
brain-tumor-classification-cnn/
├── notebooks/
│   └── brain_tumor_classification.ipynb
├── results/
│   ├── baseline_test_results.csv
│   ├── regional_blur_results.csv
│   ├── class_level_results.csv
│   ├── bootstrap_results.csv
│   └── regional_comparison.csv
├── figures/
│   ├── efficientnetb0_confusion_matrix.png
│   ├── figure_1_model_comparison.png
│   ├── figure_2_regional_impact.png
│   └── figure_3_bootstrap_ci.png
├── requirements.txt
├── .gitignore
└── README.md
```

The EfficientNetB0 confusion matrix is from **validation**, not the held-out test set. The other three plots summarize held-out test experiments. CSV metrics are proportions; plot differences are percentage points.

## Getting started

### Option A — Google Colab

1. Open or upload `notebooks/brain_tumor_classification.ipynb` in Colab.
2. Select a GPU runtime. The original experiment used TensorFlow 2.21.0 in Colab.
3. If needed, install dependencies from `requirements.txt`; restart the runtime if TensorFlow or Keras changed.
4. Run cells in order. The notebook downloads the Figshare archive and trains the models, then evaluates regional perturbations and generates tables/figures.

### Option B — Local Jupyter

In a compatible Python environment, from the repository root:

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/brain_tumor_classification.ipynb
```

GPU acceleration is recommended; a full retraining run may take substantial time. Dataset and pretrained weight downloads require network access. The notebook writes regenerated outputs to the ignored `artifacts/` directory so the checked-in historical tables and figures remain intact.

### Reusing original checkpoints (optional)

The original private backup contains the prepared arrays and model checkpoints, which are deliberately not included in Git. If you have authorized access to that archive, extract its files into `artifacts/`. Follow the recovery instructions in the notebook to load the saved arrays and three selected checkpoints, then load the saved EfficientNetB0 checkpoint and run evaluation without retraining. Do not commit the backup or patient-level data.

## Limitations

- Single public dataset and a single patient-disjoint split; no external validation.
- 2D slice classification, not patient-level diagnosis or tumor segmentation.
- ImageNet transfer learning with small grayscale MR images.
- Outside-region selection uses nonzero pixels rather than anatomical tissue boundaries. Matched area does not guarantee matched information content; blur may combine information across the mask boundary.
- Confidence intervals are exploratory (no multiple-comparison adjustment). This study does not establish causality or clinical readiness.
- The notebook has been adapted to portable paths and syntax-checked. The archived baseline metrics were independently checked against saved labels and predictions during packaging, but the models were not retrained and the full notebook was not executed again. Dependency versions other than TensorFlow/Keras were not recorded; file ordering and runtime differences can affect exact retraining results.

## References

- Cheng et al. (2015). *Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition*. PLOS ONE. [DOI](https://doi.org/10.1371/journal.pone.0140381).
- Cheng (2017). *Brain tumor dataset*, version 5. Figshare. [DOI](https://doi.org/10.6084/m9.figshare.1512427.v5).
- He et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR. [DOI](https://doi.org/10.1109/CVPR.2016.90).
- Sandler et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [DOI](https://doi.org/10.1109/CVPR.2018.00474).
- Tan & Le (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML. [Paper](https://proceedings.mlr.press/v97/tan19a.html).
- Kingma & Ba (2015). *Adam: A Method for Stochastic Optimization*. ICLR. [Paper](https://arxiv.org/abs/1412.6980).
- Fong & Vedaldi (2017). *Interpretable Explanations of Black Boxes by Meaningful Perturbation*. ICCV. [DOI](https://doi.org/10.1109/ICCV.2017.371).
- Akter et al. (2026). *Tumour-Guided Attention with Mask-Supervised Pooling for Leakage-Aware and Explainable Brain Tumour Classification in MRI: A Reproducibility and Evaluation Study*. Life. [DOI](https://doi.org/10.3390/life16111864).

**Research and educational use only.** Not intended for clinical decision-making.
