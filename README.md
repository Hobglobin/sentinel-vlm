# Sentinel-VLM: a multispectral vision-language model for Sentinel-1/2 land cover

A small language model that answers questions about Sentinel-1 radar and Sentinel-2 multispectral images. Frozen [DOFA](https://github.com/zhu-xlab/DOFA) features from all 15 bands are projected into [SmolLM2-1.7B](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) (the text tower of SmolVLM2-2.2B), trained on SEN12MS and evaluated on the high-resolution labels of DFC2020.

> **Research use only.** The code and weights are licensed for non-commercial research and educational use; see [Licence](#licence-research-use-only).

## Results

DFC2020 **test** set (5,128 scenes, high-resolution labels, 8 classes). Checkpoints and all settings were chosen on the validation set (986 scenes); the test set was scored once per final model.

| Model | Training labels | Micro F1 | Macro F1 | Exact match | False "yes" rate | Dominant OA | Dominant AA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1: linear probe on DOFA features | MODIS 500 m | 0.570 | 0.441 | 0.261 | 1.9% | 0.747 | 0.525 |
| B1: linear probe on DOFA features | WorldCover 10 m | 0.740 | 0.578 | 0.395 | 10.3% | 0.738 | 0.480 |
| Run 1: Sentinel-VLM | MODIS 500 m | 0.707 | 0.572 | 0.328 | 5.9% | 0.750 | 0.545 |
| Run 2: Sentinel-VLM | MODIS, savanna unlabelled | 0.659 | 0.529 | 0.273 | 5.9% | **0.757** | **0.556** |
| **Run 3: Sentinel-VLM (released)** | **WorldCover 10 m** | **0.762** | **0.647** | **0.439** | 12.9% | 0.733 | 0.523 |

Zero-shot SmolVLM2 on a true-colour composite scored 0.091 micro F1 on validation. On question wordings held out from training, run 3 scored 0.758 micro F1 on test.

Run 3 is the best model for saying which classes are present, and the only one that recognises Shrubland (F1 0.48 vs 0.21) and Barren (0.25 vs 0.08). The MODIS-trained runs are more conservative: fewer false "yes" answers and slightly better dominant-class accuracy. Per-class results and validation numbers are in `results/`.


The full write-up is in [`docs/technical_report.md`](docs/technical_report.md).

## Main finding

Training-label resolution mattered more than any modelling choice. Replacing SEN12MS's 500 m MODIS labels with 10 m ESA WorldCover labels raised a linear probe by about 10 points of micro F1, and was the only change that made Shrubland and Barren recognisable. Coarse labels teach the model that these classes cover whole patches, whereas in DFC2020 they are typically 10–15% fringes.

## Architecture

```text
+--------------------------------------------------------------+
|  Sentinel-1 (VV, VH)  +  Sentinel-2 (13 bands)               |
|  15 channels, 256 x 256 px                                   |
+--------------------------------------------------------------+
                                |  per-band standardisation, resize to 224 px
                                v
+--------------------------------------------------------------+
|  DOFA ViT-B/16                                     [frozen]  |
|  wavelength-conditioned patch embedding                      |
+--------------------------------------------------------------+
                                |  196 x 768 tokens
                                v
+--------------------------------------------------------------+
|  2 x 2 average merge                  [cached once to disk]  |
+--------------------------------------------------------------+
                                |  49 x 768 tokens
                                v
+--------------------------------------------------------------+
|  MLP projector                       [trained, 5.8M params]  |
|  LayerNorm -> 768 to 2048 -> GELU -> 2048 to 2048            |
+--------------------------------------------------------------+
                                |  49 x 2048 image embeddings
                                v
+--------------------------------------------------------------+
|  [start] 49 image embeddings [end]  +  question text         |
+--------------------------------------------------------------+
                                |
                                v
+--------------------------------------------------------------+
|  SmolLM2-1.7B                          [trained in Stage 2]  |
+--------------------------------------------------------------+
                                |
                                v
                           answer text
```

SmolVLM2's own SigLIP image encoder is not used. Training has two stages: Stage 1 trains the projector on captions with the language model frozen; Stage 2 trains the projector and the full language model on captions plus multi-turn question-answer conversations.

## Quick start

Tested on Ubuntu with Python 3.12, CUDA 12.8 and one RTX PRO 6000 (96 GB). Training needs about 25 GB of GPU memory; inference about 8 GB.

```bash
uv venv -p 3.12 && source .venv/bin/activate
uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

Liger kernels compile with Triton, which needs the Python development headers (`python3.12-dev` on Ubuntu). With a uv-managed Python, point `C_INCLUDE_PATH` at its `include/python3.12` folder.

### Data

1. **SEN12MS** (training, about 420 GB): `scripts/download_sen12ms.sh`. It downloads from [mediaTUM](https://mediatum.ub.tum.de/1474000) with parallel range requests and checks every archive against the published SHA-512 sums.
2. **DFC2020** (evaluation): download the validation and test sets from [IEEE DataPort](https://ieee-dataport.org/competitions/2020-ieee-grss-data-fusion-contest) (free account required) and unpack them so that `data/raw/dfc2020/` contains `s1_validation`, `s2_validation`, `dfc_validation`, `s1_0`, `s2_0` and `dfc_0`. Use the `dfc_*` high-resolution labels; some benchmark mirrors ship the 500 m `lc_*` labels instead.
3. **ESA WorldCover 2021** (training labels for the released model) is read directly from the public AWS bucket by `scripts/07_worldcover_labels.py`; nothing to download by hand.

### Reproduce

```bash
LABELS=worldcover ./reproduce.sh   # released model (run 3)
LABELS=nosav      ./reproduce.sh   # run 2: MODIS labels, savanna treated as unlabelled
LABELS=modis      ./reproduce.sh   # run 1: MODIS labels as published
```

Each step is resumable. On one RTX PRO 6000, preprocessing takes about 30 minutes, DOFA feature caching about 1 minute, Stage 1 about 20 minutes and Stage 2 about 70–90 minutes.

## Using the released model

The released model (run 3) is on Hugging Face at [sambit9238/sentinel-vlm](https://huggingface.co/sambit9238/sentinel-vlm), under the same research-only licence. The folder holds `lm/` (the fine-tuned SmolLM2 in Hugging Face format), `proj.pt` (projector and image start/end vectors) and `band_stats.json` (per-band normalisation; new imagery must be standardised with exactly these values).

```bash
hf download sambit9238/sentinel-vlm --local-dir checkpoints/sentinel-vlm
```

```python
import sys; sys.path[:0] = [".", "scripts"]
from pathlib import Path
from eval_dfc import load
from eo_vlm.model import SMOLVLM2

model, tok = load(Path("checkpoints/sentinel-vlm"), SMOLVLM2)
```

`scripts/eval_dfc.py` shows the full path from DOFA features to presence scores, dominant-class scores and generated captions.


## Demo: forest change plot check

`demo/` builds a static page that runs the released model on 36 plots in West Africa and Sumatra, comparing the end of 2020 with 2025 to flag possible forest loss or gain, and checks each verdict against ESA WorldCover and Hansen forest-loss maps. Try it on Hugging Face: [sambit9238/sentinel-vlm-demo](https://huggingface.co/spaces/sambit9238/sentinel-vlm-demo), or open the built page locally (`python -m http.server -d demo/site 8000`). How it's built: [demo/README.md](demo/README.md).

## Repository layout

| Path | Contents |
| --- | --- |
| `eo_vlm/common.py` | Classes, official IGBP-to-DFC mapping, band list and wavelengths, spectral facts |
| `eo_vlm/templates.py` | Question and caption templates (169 core phrasings, about 14% held out for evaluation) |
| `eo_vlm/model.py` | Projector, language-model loading, sequence formatting |
| `eo_vlm/evaluate.py` | Structured scoring: P(Yes) vs P(No) for presence, answer likelihood for dominant class |
| `scripts/01`–`07_*.py` | Data pipeline: index, patch selection, arrays, text, DFC2020, DOFA cache, WorldCover labels |
| `scripts/train.py` | Stage 1 and Stage 2 training (`--lora` for LoRA) |
| `scripts/eval_dfc.py` | DFC2020 metrics and a caption sample for fact-checking |
| `scripts/analyze.py` | Threshold tuning with cross-validation and weak-class diagnosis |
| `scripts/baseline_b0_zeroshot.py`, `scripts/baseline_b1_linear.py` | Zero-shot SmolVLM2 and linear-probe baselines |
| `results/` | Metrics and training logs for every run reported |

## Evaluation protocol

- **Classes:** DFC2020's 10 classes minus Savanna and Snow/Ice, which have no pixels in DFC2020: 8 classes.
- **Presence:** a class is present if it covers at least 5% of the scene's high-resolution label pixels. The model's answer is P(" Yes") vs P(" No") from one forward pass.
- **Dominant class:** each class name is scored as the answer and the most likely one is taken.
- **Splits:** validation (986 scenes) was used for checkpoint selection and all development decisions; test (5,128 scenes) was evaluated once per final model.

## Limitations

- **Screening, not a determination.** About one in six answers about an absent class is a false "yes".
- **Single date.** The model cannot answer questions about change over time.
- **Label and imagery dates differ.** SEN12MS imagery is from 2016–17; WorldCover labels are from 2021. Land that changed in between is mislabelled in training.
- **Patch-level answers only.** No maps or object locations.
- **Weak classes.** Barren and Wetland remain the least reliable.

## Licence: research use only

Everything in this repository, and the released model weights, is licensed for **non-commercial research and educational use only** (see `LICENSE`). Commercial use requires written permission. The model's answers are screening aids, not determinations.

The project builds on third-party models and datasets that keep their own terms. None of the datasets is redistributed here.

| Component | Terms | Source |
| --- | --- | --- |
| SmolVLM2-2.2B-Instruct / SmolLM2-1.7B | Apache-2.0 | [Hugging Face](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) |
| DOFA weights | CC-BY-4.0 | [Hugging Face](https://huggingface.co/earthflow/DOFA), loaded through TorchGeo |
| ESA WorldCover 2021 v200 | CC-BY-4.0 | [ESA WorldCover](https://esa-worldcover.org) |
| SEN12MS | Evaluation, education and research use; not commercial | [mediaTUM](https://mediatum.ub.tum.de/1474000), [GitHub](https://github.com/schmitt-muc/SEN12MS) |
| DFC2020 | Contest terms: publications using the data are subject to approval by the IEEE GRSS IADF Technical Committee and TUM, and must cite and acknowledge as below | [IEEE DataPort](https://ieee-dataport.org/competitions/2020-ieee-grss-data-fusion-contest) |
| Copernicus Sentinel-1/2 data | Free and open | European Union, Copernicus programme |

## Citation and acknowledgements

Please cite the works this project builds on:

- **DOFA:** Xiong et al., "Neural Plasticity-Inspired Foundation Model for Observing the Earth Crossing Modalities", arXiv:2403.15356.
- **SmolVLM2:** Hugging Face, SmolVLM2-2.2B-Instruct.
- **SEN12MS:** M. Schmitt, L. H. Hughes, C. Qiu and X. X. Zhu, "SEN12MS – A curated dataset of georeferenced multi-spectral Sentinel-1/2 imagery for deep learning and data fusion", ISPRS Ann. Photogramm. Remote Sens. Spatial Inf. Sci., IV-2/W7, 153–160, 2019.
- **DFC2020:** 2020 IEEE GRSS Data Fusion Contest. Online: http://www.grss-ieee.org/community/technical-committees/data-fusion. Dataset: M. Schmitt, L. Hughes, P. Ghamisi, N. Yokoya and R. Hänsch, IEEE DataPort, 2019, doi:10.21227/rha7-m332.
- **ESA WorldCover:** © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium.

**Acknowledgement.** The authors would like to thank the research group for Signal Processing in Earth Observation at the Technical University of Munich for providing the data, and the IEEE GRSS Image Analysis and Data Fusion Technical Committee for organizing the Data Fusion Contest.
