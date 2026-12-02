# Hybrid-CNN-ViT-Explainable-Breast-Cancer
Hybrid EfficientNet-B0 + Swin-Tiny model for mammogram diagnosis on DMID, explained with Grad-CAM, attention rollout and TCAV concept scores.
# Hybrid CNN–Vision Transformer with Intrinsic and Concept-Based Explainability for Breast Cancer Diagnosis

### EfficientNet-B0 + Swin-Tiny on DMID mammograms, explained with Grad-CAM, attention rollout and TCAV

![Model](https://img.shields.io/badge/model-hybrid%20CNN--ViT-orange)
![Backbones](https://img.shields.io/badge/backbones-EfficientNet--B0%20%7C%20Swin--T-blue)
![XAI](https://img.shields.io/badge/XAI-Grad--CAM%20%7C%20Rollout%20%7C%20TCAV-purple)
![Dataset](https://img.shields.io/badge/dataset-DMID-lightgrey)
[![IJERT](https://img.shields.io/badge/IJERT-Vol.%2014%20Issue%2006-00629B)](https://www.ijert.org/design-and-evaluation-of-a-hybrid-cnn-vision-transformer-architecture-with-intrinsic-and-concept-based-explainability-for-breast-cancer-diagnosis-ijertconv14is060161)
![Paper licence](https://img.shields.io/badge/paper-open%20access%20CC%20BY%204.0-brightgreen)


> A computer-aided diagnosis model for mammography that fuses a CNN (EfficientNet-B0, local texture) with a hierarchical vision transformer (Swin-Tiny, global context) and explains its output at three levels: **where** it looks (Grad-CAM), **what the transformer attends to** (attention rollout) and **which clinical concepts drive the prediction** (TCAV). On a held-out split of the 510-image DMID dataset the paper reports **accuracy 0.985** and **recall 0.933**.

**Published paper:** [Design and Evaluation of a Hybrid CNN-Vision Transformer Architecture with Intrinsic and Concept-Based Explainability for Breast Cancer Diagnosis](https://www.ijert.org/design-and-evaluation-of-a-hybrid-cnn-vision-transformer-architecture-with-intrinsic-and-concept-based-explainability-for-breast-cancer-diagnosis-ijertconv14is060161) (open access, [PDF](https://www.ijert.org/research/IJERTCONV14IS060161.pdf))

DOI: [10.5281/zenodo.22892200](https://doi.org/10.5281/zenodo.22892200) · *International Journal of Engineering Research & Technology (IJERT)*, Vol. 14, Issue 06, ACSCON – 2026 conference issue, published 15 June 2026 · ISSN 2278-0181

> **Research use only.** This is a research prototype evaluated on a small public dataset. It is not a medical device and must not be used for clinical decisions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Reproducibility Notes](#reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Reading mammograms is hard: lesions can be small, breast tissue can be dense, and agreement between readers varies. CNNs are good at local patterns such as texture and edges but model long-range spatial relationships less well, while vision transformers capture global context. Clinicians also need to see *why* a model made a call before they can trust it, so accuracy alone is not enough for computer-aided diagnosis (CAD).

**What this project does**

- Builds a **hybrid CAD model** that runs an ImageNet-pretrained **EfficientNet-B0** and a **Swin Transformer-Tiny** on the same mammogram and **concatenates** their features before a linear classification head.
- Trains and evaluates it on the **DMID** digital mammography dataset (510 images; 310 lesion-present, 200 normal, as reported in the paper).
- Adds **three explanation methods**: Grad-CAM on the CNN branch, attention rollout on the Swin branch, and TCAV for concept-level sensitivity.
- Reports accuracy, precision, recall and F1, training and validation curves, and TCAV scores for five clinical-style concepts.

**Who it is for.** Medical-imaging and explainable-AI researchers, students learning hybrid CNN–transformer design, and teams looking for a starting point for explainable mammography models.

**Tech stack.** Python and a deep-learning framework. The paper does not name its framework, so PyTorch with `timm` or `torchvision` is a natural choice. See [Getting Started](#getting-started).

```mermaid
flowchart LR
    X["Mammogram<br/>384 × 384"] --> A["EfficientNet-B0<br/>(ImageNet-pretrained)"]
    X --> B["Swin Transformer-Tiny"]
    A --> C["Concatenate<br/>[F_CNN, F_ViT]"]
    B --> C
    C --> D["Linear + sigmoid<br/>prediction"]
    A -.-> G["Grad-CAM<br/>heatmaps"]
    B -.-> R["Attention rollout<br/>maps"]
    D -.-> T["TCAV<br/>concept scores"]
```

*Hybrid architecture and where each explanation method attaches. Solid arrows are the forward pass; dashed arrows are explanation methods.*

**Scope.** One dataset, one hybrid design, and a small evaluation. The work is a proof of concept for combining intrinsic (attention-based) and post-hoc concept-based explanations in a hybrid model.

---

## Objectives

**Aim:** design a hybrid CNN–ViT model for mammographic breast cancer diagnosis and add multi-level explainability so its predictions are easier for clinicians to inspect.

The paper states this objective but no formal research questions. The questions below are framed from it:

1. Can combining a CNN and a vision transformer give a useful mammogram classifier on a small dataset?
2. Do Grad-CAM, attention rollout and TCAV highlight regions and concepts that make clinical sense?
3. Can explanations at pixel, patch and concept level be combined into one more transparent CAD pipeline?

**Contributions claimed by the paper**

1. An EfficientNet-B0 + Swin-T hybrid for mammographic diagnosis.
2. A combination of Grad-CAM, attention rollout and TCAV explanations in one framework.
3. A claim that few studies combine intrinsic and concept-based explainability in hybrid models.

---

## Data Sources

| Item | Detail |
|---|---|
| **Dataset** | DMID: Digital Mammography Dataset for Breast Cancer Diagnosis Research (Oza et al., *Biomedical Engineering Letters*, 2024) |
| **Source** | [Figshare](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883); anonymised images from Samved Hospital, Ahmedabad, India, per the DMID article |
| **Size (as reported)** | 510 mammograms: 310 lesion-present, 200 normal |
| **Formats / annotations (as reported)** | DICOM and TIFF, with pixel-level segmentation masks and radiologist reports including BI-RADS scores |
| **Preprocessing** | Resize to 384 × 384, histogram equalisation, Gaussian-filter denoising |
| **Augmentation** | Rotation, flipping, brightness adjustment |
| **Split** | 70 / 15 / 15 stratified train / validation / test (counts per split not reported) |

> The data are not redistributed here. DMID is available for research purposes only; download it from its source and follow its terms.

---

## Methodology

### Hybrid model

- **CNN branch:** EfficientNet-B0, ImageNet-pretrained, used as a feature extractor.
- **Transformer branch:** Swin Transformer-Tiny, shifted-window self-attention on the same input.
- **Fusion:** concatenation of the two feature vectors, followed by a linear layer with sigmoid output:

$$h(x)=\big[F_{\mathrm{CNN}}(x),\,F_{\mathrm{ViT}}(x)\big], \qquad \hat{y}=\sigma\big(W\,h(x)+b\big)$$

- **Input:** 384 × 384 images.

### Training

- **Optimiser:** Adam, learning rate 1 × 10⁻⁴.
- **Early stopping** on validation loss.
- **Split:** 70 / 15 / 15, stratified.
- Epoch count, batch size, loss function, scheduler and hardware are not consistently reported; see [Reproducibility Notes](#reproducibility-notes).

### Explainability

| Method | Applied to | What it shows |
|---|---|---|
| **Grad-CAM** | EfficientNet-B0 stream | Pixel-level regions that drive the prediction |
| **Attention rollout** | Swin-T branch | Patch-level attention, propagated through all layers |
| **TCAV** | Hybrid model | Sensitivity of the prediction to five human-level concepts (malignant indicators, benign indicators, opacity-related features, general abnormality descriptors, clear / normal findings) |

TCAV score: the fraction of examples for which moving along a concept direction increases the target-class output. A score near 0.5 means no consistent influence.

---

## Evaluation Metrics

| Metric | Purpose |
|---|---|
| **Accuracy** | Overall share of correct predictions |
| **Precision** | Share of predicted positives that are correct |
| **Recall (sensitivity)** | Share of true positives found; key in screening, where missed lesions are costly |
| **F1-score** | Harmonic mean of precision and recall |
| **Training loss / validation accuracy curves** | Convergence and stability across epochs |
| **TCAV scores** | Concept-level sensitivity of the model |
| **Grad-CAM / rollout maps** | Qualitative localisation and attention |

No AUC, confusion matrix, per-class metrics or baseline comparison is reported.

---

## Results

### Held-out test performance (as reported)

| Metric | Value |
|---|---|
| Accuracy | **0.985** |
| Precision | 0.817 |
| Recall | **0.933** |
| F1-score | 0.770 |

> The reported F1 does not match the reported precision and recall (which imply about 0.871). See [Reproducibility Notes](#reproducibility-notes).

### TCAV concept scores (paper Table I)

| Concept | TCAV score |
|---|---|
| Malignant indicators | 0.42 |
| Benign indicators | 0.59 |
| Opacity-related features | 1.00 |
| General abnormality descriptors | 1.00 |
| Clear / normal findings | 0.01 |

### Qualitative explanations

- **Grad-CAM** activations concentrate on irregular or spiculated masses, dense opacities and asymmetric tissue patterns.
- **Attention rollout** shows where the Swin branch focuses at patch level.
- No quantitative localisation metric is reported, and the explanations were not reviewed by radiologists.

The training-loss and validation-accuracy curves, performance bar chart, Grad-CAM heatmaps, rollout maps and TCAV chart are Figs. 2–7 in the [paper](https://www.ijert.org/research/IJERTCONV14IS060161.pdf).

---

## Key Insights

1. **Two views of the same image.** EfficientNet-B0 captures local texture and edges while Swin-T models wider spatial context. The hybrid is designed to use both, though the paper does not include a CNN-only or transformer-only comparison to show the gain.
2. **Recall is the metric to watch in screening.** Reported recall (0.933) is higher than precision (0.817), so the model errs towards catching positives rather than avoiding false alarms, which suits a screening aid where missed lesions are costly.
3. **Three questions, three explanations.** Grad-CAM answers where the CNN looks, attention rollout answers what the transformer attends to, and TCAV answers which clinical-style concepts influence the output. Together they give a layered view that a single heatmap does not.
4. **Explanations point to plausible regions.** Heatmaps highlight spiculated masses, dense opacities and asymmetry, which are features radiologists look for. This is qualitative evidence only.
5. **This is a proof of concept.** The dataset is small (510 images, roughly 77 test images if the 15% split applies) and from one source, so the numbers show feasibility rather than clinical readiness.

---

## Conclusion

The paper shows that a hybrid EfficientNet-B0 + Swin-T model can be trained on DMID and paired with Grad-CAM, attention rollout and TCAV to give multi-level explanations of mammographic predictions. The authors argue these explanations can support clinician decision-making in breast cancer screening.

**Limitations (stated or evident in the paper)**

- The paper names dataset size and demographic representativeness as limitations.
- There is no baseline, ablation or comparison with prior work, so the benefit of the hybrid design is not demonstrated.
- Several reported figures are inconsistent (see below), and the test set is small.
- Explanations are qualitative and not validated against radiologists or the dataset's segmentation masks.

**Future work (stated)**

- Build larger, multi-institutional datasets.
- Evaluate multimodal fusion.
- Assess readiness for clinical deployment.

**Suggested next steps**

- Add EfficientNet-only and Swin-only baselines and a confusion matrix, ROC-AUC and confidence intervals.
- Score Grad-CAM and rollout maps against the DMID segmentation masks (for example with a pointing-game or IoU measure).
- Evaluate with patient-level splits or cross-validation on a larger external dataset.

---

## Reproducibility Notes

Items to confirm against the code before relying on the numbers in this README.

1. **F1 does not match precision and recall.** Precision 0.817 and recall 0.933 give F1 ≈ 0.871, not 0.770. One of the three values needs correcting. Also report the confusion matrix with counts and which class is positive.
2. **Epoch count.** The methodology says 50 epochs with early stopping, while the findings say ten epochs. State the epochs actually run and the early-stopping patience.
3. **Task definition.** The text describes lesion-present vs normal (310 / 200), a three-way Normal / Benign / Malignant encoding, and benign-vs-malignant classification, while the head is a single sigmoid. State the exact task, label counts per class and per split.
4. **TCAV interpretation.** Scores of 0.42 for malignant indicators and 0.59 for benign indicators point in the opposite direction to the usual reading (above 0.5 means the concept pushes the target class up), and two concepts score exactly 1.00. Document the target class, how concept sets were built, which layer was probed, how many random runs and what significance test were used.
5. **No baselines.** Add EfficientNet-B0-only and Swin-T-only runs trained under identical settings before claiming the hybrid helps.
6. **Small test set.** About 77 images if the 15% split applies, so one error moves accuracy by more than a point. Report the test-set size and confidence intervals (for example by bootstrap or repeated stratified splits).
7. **Leakage checks.** Mammograms often come in several views per patient. Confirm the split is by patient and that augmentation was applied after splitting, on training data only.
8. **Missing training details.** Record batch size, loss function, scheduler, layer-freezing policy, exact EfficientNet-B0 and Swin-T checkpoints (including how 384 × 384 input was handled for Swin-T), parameter counts, hardware, framework versions and random seeds.
9. **Grad-CAM details.** State the target layer and class, and whether maps were computed on the original or resized image.

---

Core dependencies (adjust): `torch`, `timm` (EfficientNet-B0 and Swin-T), `pydicom`, `opencv-python`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, plus explanation libraries such as `pytorch-grad-cam` and `captum` (for TCAV).

**Data:** download DMID from [Figshare](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883), place it in `data/raw/`, and run preprocessing (resize to 384 × 384, histogram equalisation, Gaussian denoising) before creating the stratified 70 / 15 / 15 split.

**Run (example entry points):**

```bash
python src/preprocess.py --config configs/dmid.yaml
python src/train.py      --config configs/hybrid_effb0_swint.yaml
python src/evaluate.py   --checkpoint runs/best.pt
python src/explain.py    --checkpoint runs/best.pt --methods gradcam rollout tcav
```

---

## Repository Structure

├── data/
│   ├── raw/              # DMID files (research use only; do not commit)
│   └── processed/        # Preprocessed 384 x 384 images and split files
├── src/
│   ├── models/           # EfficientNet-B0 + Swin-T hybrid
│   ├── explain/          # Grad-CAM, attention rollout, TCAV
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── configs/              # Hyperparameters, split seeds, checkpoints
├── notebooks/            # Exploration and figures
├── images/               # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```


## Key References

Method and dataset references for the components used. The paper's own reference list is on the [IJERT page](https://www.ijert.org/design-and-evaluation-of-a-hybrid-cnn-vision-transformer-architecture-with-intrinsic-and-concept-based-explainability-for-breast-cancer-diagnosis-ijertconv14is060161).

1. M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural networks," ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946)
2. Z. Liu et al., "Swin Transformer: Hierarchical vision transformer using shifted windows," ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
3. A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
4. R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
5. S. Abnar and W. Zuidema, "Quantifying attention flow in transformers," ACL 2020. [arXiv:2005.00928](https://arxiv.org/abs/2005.00928)
6. B. Kim et al., "Interpretability beyond feature attribution: Quantitative testing with concept activation vectors (TCAV)," ICML 2018. [arXiv:1711.11279](https://arxiv.org/abs/1711.11279)
7. P. Oza et al., "Digital mammography dataset for breast cancer diagnosis research (DMID) with breast mass segmentation analysis," *Biomedical Engineering Letters*, vol. 14, pp. 317–330, 2024. [doi:10.1007/s13534-023-00339-y](https://doi.org/10.1007/s13534-023-00339-y)

---

## Citation

If you use this work, please cite the paper:

```
O. V. Omolade, J. O. Ogunlola, B. A. Abiola, A. E. Adesola, A. O. Akande, and
O. Adewole, "Design and Evaluation of a Hybrid CNN-Vision Transformer
Architecture with Intrinsic and Concept-Based Explainability for Breast Cancer
Diagnosis," Int. J. Eng. Res. Technol. (IJERT), vol. 14, no. 6, ACSCON – 2026,
Jun. 2026, doi: 10.5281/zenodo.22892200.
[Online]. Available: https://www.ijert.org/design-and-evaluation-of-a-hybrid-cnn-vision-transformer-architecture-with-intrinsic-and-concept-based-explainability-for-breast-cancer-diagnosis-ijertconv14is060161
```

```bibtex
@article{omolade_hybrid_cnn_vit_breast_cancer,
  author    = {Omolade, Opeyemi Victor and Ogunlola, John Olalere and Abiola, Babatunde Alexander and Adesola, Adedeji Edward and Akande, Afeez Oluwaseun and Adewole, Oluwakemisola},
  title     = {{Design and Evaluation of a Hybrid CNN-Vision Transformer Architecture with Intrinsic and Concept-Based Explainability for Breast Cancer Diagnosis}},
  journal   = {International Journal of Engineering Research \& Technology (IJERT)},
  volume    = {14},
  number    = {6},
  year      = {2026},
  month     = jun,
  issn      = {2278-0181},
  doi       = {10.5281/zenodo.22892200},
  url       = {https://www.ijert.org/design-and-evaluation-of-a-hybrid-cnn-vision-transformer-architecture-with-intrinsic-and-concept-based-explainability-for-breast-cancer-diagnosis-ijertconv14is060161},
  note      = {ACSCON -- 2026 conference issue}
}
```

---

## Authors

University of Greater Manchester, United Kingdom.

| Author | ORCID |
|---|---|
| Opeyemi Victor Omolade | [0009-0007-6034-0778](https://orcid.org/0009-0007-6034-0778) |
| John Olalere Ogunlola | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Babatunde Alexander Abiola | [0009-0004-8193-440X](https://orcid.org/0009-0004-8193-440X) |
| Adedeji Edward Adesola | [0009-0001-8666-8292](https://orcid.org/0009-0001-8666-8292) |
| Afeez Oluwaseun Akande | [0009-0004-7412-4222](https://orcid.org/0009-0004-7412-4222) |
| Oluwakemisola Adewole | [0009-0005-2027-9496](https://orcid.org/0009-0005-2027-9496)|

**Contact:** open an issue on this repository.

---

## License

The paper is open access under CC BY 4.0 as listed on the IJERT page. The DMID data are available for research purposes only and are subject to their own terms.

---

## Acknowledgements

- The DMID authors and Samved Hospital, Ahmedabad, for the public mammography dataset.
- The authors of EfficientNet, Swin Transformer, Grad-CAM, attention rollout and TCAV, whose methods this work builds on.
- University of Greater Manchester.
