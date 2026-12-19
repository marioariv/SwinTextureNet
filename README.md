# SwinTextureNet: 4× super-resolution of lung CT slices

Code, patient-level splits and trained weights for the manuscript
*SwinTextureNet: A Compact Swin Transformer for Lung CT Super-Resolution and the Limited Value of Inter-Patient References*
(under review). The repository trains and evaluates seven 2D super-resolution (SR) networks on two public chest CT
cohorts and contains every analysis reported in the paper: whole-image, regional and patient-level metrics, transfer
between cohorts, robustness to noise and blur, replacement of the reference at inference, the ablation of the
reference branch, and tumor/infection segmentation on super-resolved slices.

> **Research code, not a medical device.** The networks were trained and tested on synthetically downsampled
> slices of two small public cohorts. They have not been validated on real low-resolution scans or by radiologists
> and must not be used for diagnosis.

## Networks

| Name in the code | Name in the paper | Notes |
|---|---|---|
| `SwinCTextureFusion` | **SwinTextureNet** | CTextureFusion topology with Swin stages; HR reference of another patient fused at 128² and 256² (1.66 M parameters) |
| `SwinCTextureFusion_noref` | SwinTextureNet without the reference | ablation: same network, reference branch removed |
| `STFusionNet` | CTextureFusion | our earlier CNN with PSNR-based reference retrieval and multi-head attention |
| `SRCNN`, `EDSR`, `SRResNet`, `RCAN`, `SwinIR` | same | single-image baselines |
| `SwinTextureNetRef` | network evaluated in the first submission | two cascaded ×2 Swin stages; the reference enters only as a second LR input channel |
| `SwinIR_boost` | its ablation | same, without the reference |
| `UNet` | segmentation network | trained on HR slices, applied to each SR output |
| `Bicubic` | bicubic interpolation | no training |

The reference is the most similar slice (PSNR at low resolution) of *another* patient from the training pool; a slice
never retrieves a slice of its own patient (`stfusion/models/retrieval.py`). `scripts/ref_probe.py` replaces it at
inference by a random slice, a blank image, the adjacent slice of the same patient or the target itself.

## Installation

Python 3.10–3.12 and a CUDA GPU are recommended (CPU works for evaluation, slowly).

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt
python -m pytest tests -q
```

## Data

Both datasets are public; they are not redistributed here. Download them and place them under a data folder
(`$STF_DATA`, default `~/stf_data`):

| Cohort | Source | Expected layout |
|---|---|---|
| NSCLC (63 labelled patients) | Medical Segmentation Decathlon, Task06_Lung — <http://medicaldecathlon.com/> (CC BY-SA 4.0) | `raw/Task06_Lung/imagesTr/`, `raw/Task06_Lung/labelsTr/` |
| COVID-19 (20 scans, 18 patients) | COVID-19 CT Lung and Infection Segmentation Dataset v1.0 — <https://doi.org/10.5281/zenodo.3757476> (CC BY 4.0) | `raw/COVID/COVID-19-CT-Seg_20cases/`, `raw/COVID/Infection_Mask/`, `raw/COVID/Lung_and_Infection_Mask/` |

`scripts/prepare_data.py` reads the NIfTI files, applies the lung window, keeps lung slices, resizes the full field
of view to 256×256 (HR) and generates the 64×64 LR input with the same anti-aliased resize (2D, in-plane, ×4). Whole
patients are assigned to training, validation, test and reference groups with seed 42. The resulting split is in
[`splits/`](splits/). `prepare_data.py` reproduces it and prints a fingerprint of the split, which should match the one in those files.

```bash
python scripts/prepare_data.py --config configs/nsclc.yaml
python scripts/prepare_data.py --config configs/covid.yaml
```

## Reproducing the paper

All networks use the same protocol: Adam, L1 loss, batch 16, learning rate halved after 5 epochs without
improvement, early stopping after 15 (`configs/*.yaml`).

```bash
# NSCLC
python scripts/train_sr.py   --config configs/nsclc.yaml --models SRCNN,EDSR,SRResNet,RCAN,SwinIR,STFusionNet,SwinCTextureFusion
python scripts/train_unet.py --config configs/nsclc.yaml
python scripts/evaluate.py   --config configs/nsclc.yaml --highlight SwinCTextureFusion

# COVID-19, every network initialised with its NSCLC weights (main COVID-19 results)
python scripts/train_sr.py   --config configs/covid_pretrained.yaml --init-from $STF_DATA/runs_v2/NSCLC \
       --models SRCNN,EDSR,SRResNet,RCAN,SwinIR,STFusionNet,SwinCTextureFusion
python scripts/evaluate.py   --config configs/covid_pretrained.yaml --highlight SwinCTextureFusion --tag eval_sctf

# COVID-19 from random initialisation
python scripts/train_sr.py   --config configs/covid.yaml --models SRCNN,EDSR,SRResNet,RCAN,SwinIR,STFusionNet,SwinCTextureFusion

# Ablation: the same network without the reference branch
python scripts/train_sr.py   --config configs/nsclc.yaml --models SwinCTextureFusion_noref

# Further analyses (see the docstring of each script)
python scripts/region_metrics.py   --config configs/covid_pretrained.yaml --eval-dir $STF_DATA/results_v2_pt/COVID/eval_sctf
python scripts/degradation_eval.py --config configs/covid_pretrained.yaml
python scripts/ref_probe.py        --config configs/covid_pretrained.yaml --checkpoint $STF_DATA/runs_v2_pt/COVID/SwinCTextureFusion/best.pt
python scripts/evaluate.py         --config configs/nsclc.yaml --checkpoints $STF_DATA/runs_v2_pt/COVID --foreign-refs --tag eval_covidpt_on_nsclc
python scripts/lpips_eval.py       --config configs/covid_pretrained.yaml --tag eval_sctf   # LPIPS of the saved predictions
python scripts/make_figures.py     --config configs/covid_pretrained.yaml --tag eval_sctf
```

`evaluate.py` writes per-slice metrics, means with 95% confidence intervals, paired Wilcoxon tests and the
segmentation results. Because slices of one patient are correlated, it also averages each patient
(`per_patient_metrics.csv`) and gives patient-level differences with bootstrap 95% confidence intervals.

**Hardware.** Most networks were trained on a cloud NVIDIA A100 GPU. Some were trained on an 8 GB laptop GPU with
`--amp --micro-batch 2 --no-grad-checkpoint` (bf16 and gradient accumulation; same effective batch). On GPUs with
less memory the default gradient checkpointing keeps the Swin networks within about 5 GB. Each network was trained
once; GPU non-determinism means that retraining gives slightly different numbers (two runs of SwinTextureNet that
differed only in the reference branch reached the same validation loss but differed by 0.2 dB on the COVID-19 test set).

## Trained weights

The weights used in the paper are attached to the [GitHub release](../../releases), one archive per setting:
`NSCLC`, `COVID_pretrained` (initialised from NSCLC) and `COVID_scratch`. `manifest.json` lists the selected epoch,
validation loss and SHA-256 of each file. To evaluate them without training:

```bash
unzip weights_COVID_pretrained.zip -d weights/COVID_pretrained
python scripts/evaluate.py --config configs/covid_pretrained.yaml --checkpoints weights/COVID_pretrained \
       --unet weights/COVID_pretrained/UNet.pt --highlight SwinCTextureFusion
```

The networks with a reference rebuild their reference pool from the prepared data, so the data must be prepared
first. The weights were trained on the datasets above and are released under the same terms
(CC BY-SA 4.0 for the NSCLC weights, CC BY 4.0 for the COVID-19 weights).

## Repository layout

```
configs/    nsclc.yaml, covid.yaml, covid_pretrained.yaml (paper), synthetic.yaml (pipeline test)
splits/     patients in each group (training, validation, test, reference)
stfusion/   package: models/, data.py, nifti.py, training.py, metrics.py, masks.py, checkpoint.py, plotting.py
scripts/    prepare_data, train_sr, train_unet, evaluate, region_metrics, degradation_eval, ref_probe,
            make_figures, lesion_figure, make_synthetic_data
tests/      shapes, parameter counts, checkpoints, retrieval never using the same patient
```

A quick check without real data:

```bash
python scripts/make_synthetic_data.py
python scripts/prepare_data.py --config configs/synthetic.yaml
python scripts/train_sr.py --config configs/synthetic.yaml --smoke
```

## License and citation

Code: MIT License (see `LICENSE`). Datasets and weights: see above.

If you use this code, please cite the paper (reference to be added on publication) and our earlier work on
CTextureFusion.
