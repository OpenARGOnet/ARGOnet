# Training ARGO<sub>net</sub>

This document describes how the released ARGO<sub>net</sub> model was trained, in enough detail to reproduce the training from scratch. It mirrors Sections 2.1–2.6 of the accompanying NeuroImage Technical Note and adds the implementation details needed to rebuild the pipeline.

The training code is not part of this repository. It can be shared for non-commercial academic use upon request to the authors. The pre-trained weights and the end-to-end inference pipeline are released here under CC BY-NC 4.0 (see [README](README.md)). All results reported in the paper can be reproduced exactly with the released weights.

---

## 1. Environment

| Component | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.5.1 |
| PyTorch Geometric | 2.7.0 |
| DIPY | 1.11.0 |
| scikit-learn | `StandardScaler` for feature and target normalization |

Training runs entirely on CPU; no GPU or CUDA is required.

## 2. Data

- **Dataset:** UCLA Consortium for Neuropsychiatric Phenomics LA5c study, [OpenNeuro ds000030](https://openneuro.org/datasets/ds000030) (Poldrack et al., 2016).
- **Acquisition:** Siemens TrioTim 3T, single-shell EPI, b = 1000 s/mm², 64 gradient directions plus one b = 0 volume (65 volumes in total), 2.0 mm isotropic, matrix 96 × 96, 50–60 axial slices. The gradient scheme is identical for all subjects.
- **Subjects:** 85 healthy controls retained after screening for artifacts and b-vector consistency, split a priori with a fixed random seed (42) into 59 training, 12 validation and 14 test subjects. The schizophrenia (n = 10) and bipolar disorder (n = 10) groups were used only at inference time, never for training or validation.

The lists below give the split. The training list is also the order in which subjects are presented at every epoch (see Section 7).

<details>
<summary>Training subjects (59), in iteration order</summary>

```
sub-10963 sub-10159 sub-10855 sub-10345 sub-10273 sub-11030 sub-10269 sub-10325
sub-10206 sub-10788 sub-10523 sub-10575 sub-10471 sub-10893 sub-10692 sub-10686
sub-10448 sub-10958 sub-10525 sub-10631 sub-10271 sub-10429 sub-10517 sub-10377
sub-10235 sub-10779 sub-10217 sub-10565 sub-10438 sub-10455 sub-10557 sub-11059
sub-10304 sub-10785 sub-10227 sub-10871 sub-10697 sub-10329 sub-10877 sub-10361
sub-10680 sub-10274 sub-10724 sub-10193 sub-10321 sub-10492 sub-10228 sub-10844
sub-10225 sub-10478 sub-10949 sub-10746 sub-10638 sub-10570 sub-11044 sub-10292
sub-10376 sub-10524 sub-10707
```
</details>

<details>
<summary>Validation subjects (12)</summary>

```
sub-10365 sub-10629 sub-10356 sub-10527 sub-11019 sub-10940 sub-10704 sub-10440
sub-10987 sub-10708 sub-10762 sub-10912
```
</details>

<details>
<summary>Test subjects (14)</summary>

```
sub-10487 sub-10388 sub-10171 sub-10678 sub-10340 sub-10189 sub-10347 sub-10975
sub-10934 sub-10339 sub-10719 sub-10882 sub-10290 sub-10674
```
</details>

## 3. Reduced 12-direction scheme

A low-angular-resolution acquisition is simulated by keeping 12 of the 64 directions. Twelve point charges on the unit hemisphere were dispersed by electrostatic repulsion (`disperse_charges` in DIPY; Jones et al., 1999). Each resulting direction was then matched to the closest acquired direction by absolute cosine similarity.

The retained volumes are listed below as **0-based indices in the dataset's `.bval`/`.bvec` files** (65 volumes, volume 0 = b = 0):

```
0 (b = 0), 8, 12, 13, 17, 25, 27, 29, 30, 31, 37, 47, 55
```

Pairwise angular separation of the 12 directions: mean 62.0°, minimum 25.74°.

## 4. Preprocessing (per subject)

1. **In-plane upsampling.** The raw 4D DWI is upsampled in-plane by a factor of 1.5 with linear interpolation (order 1), from 2.0 × 2.0 mm² to about 1.33 × 1.33 mm². The slice direction is unchanged. Upsampling is applied to the DWI signal only, never to spherical harmonic (SH) coefficients.
2. **Brain mask.** `median_otsu` (DIPY), followed by one binary erosion.
3. **Reference FODs (training targets).** Constrained spherical deconvolution (Tournier et al., 2007) on all 65 volumes:
   - single-tissue, single-shell response from `auto_response_ssst` (`roi_radii = 10`, `fa_thr = 0.7`);
   - SH order 8 (45 coefficients), **`descoteaux07` basis** (DIPY's default, not MRtrix3's `tournier07`);
   - 50 iterations.
4. **Model input.** Order-8 CSD with the same settings, fitted to the 13 retained volumes (b = 0 plus the 12 directions), gives 45 SH coefficients per voxel. A DTI fit on the same 13 volumes gives FA and MD.

Each voxel is therefore described by a **47-dimensional feature vector** (45 SH + FA + MD), and its target is the **45-dimensional reference SH vector**.

## 5. White matter graph

- **Nodes:** voxels inside the brain mask with FA ≥ 0.3, with FA from the 12-direction DTI fit. The threshold is stricter than the usual 0.2 because 12-direction acquisitions overestimate FA: FA = 0.20 on the 64-direction reference corresponds to FA = 0.272 ± 0.009 from 12 directions.
- **Edges:** unweighted and undirected (stored in both directions). Each node is connected to its 26 spatial neighbors that are also nodes. Mean node degree is 18.09 ± 0.37; maximum degree is 26.
- **Normalization:** two separate `StandardScaler`s, one for the 47 input features and one for the 45 targets, both fitted on the **training subjects only** and applied unchanged to all other subjects. The loss is computed in this standardized space.
- **Training region:** the model is trained on the **11 central axial slices** of each subject (central slice ± 5), which include the corpus callosum, internal capsule and corticospinal tract. Inference, and all results in the paper, are whole-brain.

## 6. Architecture

About 100,077 trainable parameters. Its exact definition is the one used by the released inference pipeline.

| Block | Layers |
|---|---|
| GAT branch | `GATConv(47 → 32, heads = 2, concat, attention dropout 0.1)` → ELU → `GATConv(64 → 32, heads = 2, concat, attention dropout 0.1)` → ELU → BatchNorm(64) |
| GraphSAGE branch | `SAGEConv(47 → 64, mean aggregation)` → ELU → `SAGEConv(64 → 64)` → ELU → BatchNorm(64) |
| Fusion | concatenation → 128 |
| Residual block | Linear(128 → 256) → BatchNorm → ELU → Dropout(0.1) → Linear(256 → 128) → BatchNorm → **+ skip** → ELU |
| Output | Linear(128 → 64) → BatchNorm → ELU → Linear(64 → 45) |

## 7. Loss and optimization

**Loss.** For node *i* with prediction $\hat{\mathbf{y}}_i$ and target $\mathbf{y}_i$ (standardized SH vectors), each voxel is weighted by its squared FA:

$$
w_i = \frac{\max(\mathrm{FA}_i^2,\ 0.01)}{\sum_j \max(\mathrm{FA}_j^2,\ 0.01)}
$$

$$
\mathcal{L} = \sum_i w_i \Big[\, \alpha\, \mathrm{MSE}_{1:45}(\hat{\mathbf{y}}_i, \mathbf{y}_i)
+ \beta\, \mathrm{MSE}_{1:15}(\hat{\mathbf{y}}_i, \mathbf{y}_i)
+ \gamma \big(1 - \cos(\hat{\mathbf{y}}_i, \mathbf{y}_i)\big)
+ \delta \big(\lVert \hat{\mathbf{y}}_i \rVert_2 - \lVert \mathbf{y}_i \rVert_2\big)^2 \Big]
$$

with α = 0.4, β = 0.3, γ = 0.2 and δ = 0.1. MSE<sub>1:45</sub> is the mean over all 45 coefficients; MSE<sub>1:15</sub> is the mean over the first 15 (SH order ≤ 4). The weights are normalized within each subject graph.

**Optimization.**

| Setting | Value |
|---|---|
| Optimizer | Adam, learning rate 2.5 × 10⁻⁴, weight decay 10⁻⁵ (Adam's L2 term, not AdamW) |
| Gradient clipping | global norm 1.0 |
| Batch | one full subject graph per optimization step (no mini-batching or neighbor sampling) |
| Subject order | fixed, as in the training list above, no shuffling |
| LR schedule | `ReduceLROnPlateau` on validation loss: factor 0.5, patience 5, minimum LR 10⁻⁶ |
| Epochs | up to 200 |
| Early stopping | 10 epochs without improvement in validation loss |
| Model selection | weights at the epoch with the lowest validation loss |
| Validation loss | same loss, averaged over the 12 validation graphs, in evaluation mode |
| Initialization | PyTorch / PyTorch Geometric defaults, no fixed seed |

Because no seed is fixed, a retrained model will differ slightly from the released one. Use the released weights to reproduce the reported numbers exactly.

## 8. Inference

Whole-brain inference with the released weights follows the same preprocessing (Sections 3–5), with the stored training scalers and no retraining. See the [README](README.md) for the end-to-end pipeline and the demo.

## Citation

If you use ARGO<sub>net</sub> or this training recipe, please cite:

> Doda B., Marinozzi F., Bini F. *ARGOnet for Lightweight Angular Super-Resolution of Fiber Orientation Distributions from 12-Direction dMRI.* NeuroImage, Technical Note (DOI to be added upon publication).

Code and model record: Zenodo, [10.5281/zenodo.20745034](https://doi.org/10.5281/zenodo.20745034).
