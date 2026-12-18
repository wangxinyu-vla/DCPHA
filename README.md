# DCPHA

[English](README.md) | [中文](README_zh.md)

Official evaluation code for **Deep Consistency-Preserving Hash Auto-encoders for Neuroimage Cross-Modal Retrieval**.

DCPHA embeds paired neuroimages from different modalities (T1-weighted sMRI and PET) into a shared Hamming space so that clinically related scans can be retrieved by hash code. The model is a pair of asymmetric auto-encoders with two semantics-preserving attention branches, trained with a multi-semantic consistency loss and a multi-manifold similarity-preserving loss.

> Xinyu Wang and Xianhua Zeng. Deep consistency-preserving hash auto-encoders for neuroimage cross-modal retrieval. *Scientific Reports* 13, 2316 (2023).  
> https://doi.org/10.1038/s41598-023-29320-6 · https://www.nature.com/articles/s41598-023-29320-6  
> A copy of the paper is in [`docs/`](docs/).

This repository contains the network definition and the script that evaluates the released checkpoints. It reports mean average precision (mAP) for MRI→PET and PET→MRI retrieval. The three-stage training procedure in the paper (encoder pre-training, decoder pre-training, joint fine-tuning) is described there for reimplementation; this release runs evaluation only.

## Method

![DCPHA architecture](docs/figures/dcpha-architecture.png)

*Figure 1. DCPHA uses asymmetric auto-encoders and two semantics-preserving attention branches. The encoder extracts features from each modality; the decoder maps those features into Hamming space. From Wang and Zeng, Scientific Reports 13, 2316 (2023), Figure 1.*

For each modality the forward pass is:

1. **Feature encoder** (`FeatureLearningSubmodel`): an AlexNet trunk. Convolutional features are flattened and passed through the classifier up to the 4096-d representation. A linear semantics-preserving attention branch maps that vector to a 3-class prediction.
2. **Hash decoder** (`HashcodeLearningSubmodel`): a linear layer maps the 4096-d feature to a `K`-bit code (`K ∈ {16, 32, 64, 128}`). A second attention branch maps the code to a 3-class prediction.
3. **Quantization**: at test time the code is `sign(hash values)`.

Retrieval uses cosine distance. mAP is computed over the full returned list (`evaluate.topALL`), which is the metric reported in the paper. The objective minimized during training is

```text
J = α J1 + β J2 + quantization regularizer
```

`J1` is multi-semantic consistency (Eq. 7): the encoder prediction, the hash-code prediction, and the semantic label are pulled together. `J2` is multi-manifold similarity-preserving (Eq. 8): continuous similarity on heterogeneous and homogeneous sub-manifolds, shown in the paper to be equivalent to a Laplacian-eigenmap embedding. On ADNI2 the paper uses `α = 0.3`, `β = 1.0`. On OASIS3 it uses `α = 0.1`, `β = 1.0`.

## Repository layout

```text
DCPHA/
├── README.md                # English
├── README_zh.md             # 中文
├── model.py                 # DCPHA: AlexNet encoder + hash decoder + attention branches
├── load_data.py             # test-split loader (.mat → MRI, PET, 3-class labels)
├── test_model.py            # hash-code inference
├── evaluate.py              # full-list mAP with cosine (or L2) distance
├── valid_model.py           # evaluate 16/32/64/128-bit checkpoints
├── data/                    # test .mat files (not shipped; see below)
├── pretrain_models/         # released checkpoints (not shipped; see below)
└── docs/                    # paper PDF
    └── figures/dcpha-architecture.png
```

## Environment

Tested with:

| Package      | Version        |
|--------------|----------------|
| Python       | 3.6            |
| PyTorch      | 1.8.1+cu101    |
| torchvision  | 0.9.1+cu101    |
| NumPy        | 1.18.5         |
| SciPy        | (with NumPy 1.18) |

Checkpoints are full `nn.Module` objects written by `torch.save`, not state dicts. Load them with PyTorch 1.8. CPU fallback is built in: `valid_model.py` uses CUDA when it is available.

```bash
pip install numpy==1.18.5 scipy "torch==1.8.1+cu101" "torchvision==0.9.1+cu101" -f https://download.pytorch.org/whl/torch_stable.html
```

A newer PyTorch can load these files only if it can still unpickle an AlexNet module from the 1.8 torchvision package. If loading fails, use the versions above.

## Data

The paper evaluates three datasets. This entry point runs the ADNI2 test split.

| Dataset | What the paper uses | Split |
|---------|---------------------|-------|
| ADNI2 | 300 strongly paired T1-weighted sMRI / PET slices (600 images) from ADNI-2 | train / test = 8 / 2 |
| OASIS3 | 300 subjects, T1-weighted MRI and PET, strongly paired (600 images) | train / test = 8 / 2 |
| MIRFLICKR25K | image–text pairs, following the split and features of DSCMR | — |

Place the ADNI2 test mats here:

```text
data/ADNI2/test_MRI.mat    # MATLAB variable: test_MRI
data/ADNI2/test_PET.mat    # MATLAB variable: test_PET
data/ADNI2/test_lb.mat     # MATLAB variable: test_lb, integer labels in {1, 2, 3}
```

`load_data.py` one-hots `test_lb` into 3 classes (`label - 1`). Each sample is a single slice stored NHWC; the encoder transposes a square slice to NCHW before AlexNet.

A partial ADNI2 test set is available at <https://pan.baidu.com/s/1SbiEetuQUcZz5pvHwIn0MQ> (password: `data`). The processed sets used in the paper can also be requested from the corresponding author. ADNI and OASIS raw scans stay under their own data-use agreements and are not redistributed here.

## Pretrained models

Download the checkpoints from <https://pan.baidu.com/s/1h8NNO9GKD1R1EDtC_Ty2Kw> (password: `mxss`) and put them at:

```text
pretrain_models/DCPHA_ADNI2_16bits.pth
pretrain_models/DCPHA_ADNI2_32bits.pth
pretrain_models/DCPHA_ADNI2_64bits.pth
pretrain_models/DCPHA_ADNI2_128bits.pth
```

`valid_model.py` expects that naming pattern: `pretrain_models/DCPHA_{dataset}_{K}bits.pth`.

## Evaluate

From the repository root:

```bash
python valid_model.py
```

The script loads `data/ADNI2/`, runs each bit length, and prints:

```text
MRI → PET = 0.6600
PET → MRI = 0.6534
 Aver mAP = 0.6567
```

To score another split that uses the same `.mat` keys, change `dataset` at the top of `valid_model.py`. Batch size is 20, matching the paper.

Training settings reported in the paper, for reimplementation: Adam, batch size 20, 500 iterations, initial learning rate `1e-6`, AlexNet backbone, one Tesla V100. Run those steps from the paper; this repository ships the evaluation entry point.

## Results

mAP of all returned neighbors, cosine similarity. **M→P** is T1-weighted MRI query against the PET database; **P→M** is the reverse. Numbers are from the paper.

**ADNI2** (Table 2). DCPHA is the best average at every bit length. At 128 bits the average mAP is 0.6813, ahead of CSQ (0.6428), DPN (0.6297), and DIHN (0.6127).

| Bits | M→P | P→M | Average |
|------|------|------|---------|
| 16 | 0.6600 | 0.6534 | 0.6567 |
| 32 | 0.6732 | 0.6912 | 0.6822 |
| 64 | 0.6700 | 0.6857 | 0.6779 |
| 128 | 0.6827 | 0.6798 | 0.6813 |

**OASIS3** (Table 3):

| Bits | M→P | P→M | Average |
|------|------|------|---------|
| 16 | 0.6491 | 0.6541 | 0.6516 |
| 32 | 0.6495 | 0.6494 | 0.6495 |
| 64 | 0.6633 | 0.6388 | 0.6511 |
| 128 | 0.6335 | 0.6487 | 0.6411 |

**MIRFLICKR25K**, image↔text average mAP (Table 5): 0.7017 / 0.7049 / 0.7062 / 0.7060 at 16 / 32 / 64 / 128 bits.

Ablations on ADNI2 (Table 4) drop one term at a time. DCHA keeps only multi-semantic consistency; DPHA keeps only multi-manifold similarity. Both are below the full model at every bit length (for example, 32-bit average mAP is 0.6436 for DCHA and 0.6275 for DPHA, against 0.6822 for DCPHA).

## Citation

```bibtex
@article{wang2023dcpha,
  title   = {Deep consistency-preserving hash auto-encoders for neuroimage cross-modal retrieval},
  author  = {Wang, Xinyu and Zeng, Xianhua},
  journal = {Scientific Reports},
  volume  = {13},
  pages   = {2316},
  year    = {2023},
  doi     = {10.1038/s41598-023-29320-6}
}
```

## Contact

Xinyu Wang — College of Computer Science and Technology, Chongqing University of Posts and Telecommunications. xiinyu.wang@foxmail.com

Corresponding author: Xianhua Zeng, zengxh@cqupt.edu.cn
