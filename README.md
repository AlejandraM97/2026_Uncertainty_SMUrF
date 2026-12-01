# G-SMURf: Geometric Uncertainty Modeling for Pulmonary Nodule Relabeling

Research code accompanying the manuscript:

> **G-SMURf: A Geometric Space for Gaussian Mixture Modeling of Uncertainty in Nodule Malignancy Relabeling from a Probabilistic Clean–Noisy Representation**
>
> Alejandra Moreno, Andrea Rueda, and Fabio Martínez

<p align="center">
  <img src="Pipeline_SMURF_Relab.png" width="533" alt="G-SMURf training pipeline with Gaussian mixtures, noisy label correction, and MorphMixUp">
</p>

G-SMURf addresses uncertainty in radiologist-assigned malignancy labels for pulmonary nodules on CT. The method learns a geometric representation of nodule patches and uses Gaussian mixtures to estimate label reliability. The study evaluates label refinement during training and guided correction of simulated noisy annotations at test time.

### Highlights

- Gaussian mixtures guide malignancy label refinement in geometric embeddings.
- A geometric encoder learns robust nodule representations under label noise.
- Segmentation-guided MorphMixUp preserves nodule structure during training.
- Tversky-based optimization mitigates false positives in lung cancer screening.
- Gaussian-guided relabeling is tested across simulated radiologist error rates.

## Repository Structure

| Path | Contents |
| --- | --- |
| [`main.py`](main.py) | YAML-driven training entry point |
| [`models/tcl/`](models/tcl/) | Training, pseudo-label estimation, and mixing functions |
| [`models/tcl/configs/`](models/tcl/configs/) | LIDC-IDRI training and guided-test configurations |
| [`models/`](models/) | Dataset loaders, experimental variants, and SPD layers |
| [`network/`](network/) | Geometric encoder and ResNet backbones |
| [`torch_clustering/`](torch_clustering/) | Clustering and mixture-model utilities |
| [`utils/`](utils/) | Feature extraction, logging, and training utilities |
| [`Metrics_calculation.ipynb`](Metrics_calculation.ipynb) | Experiment metrics notebook |

## Method Overview

1. **Geometric encoding.** The encoder maps 2D nodule patches into embeddings based on symmetric positive definite (SPD) feature covariance representations.
2. **Training label refinement.** Class-conditional Gaussian mixtures estimate whether malignancy labels are reliable. Segmentation-guided MorphMixUp, cross-supervision, entropy regularization, and a Tversky-based objective support learning from corrupted labels.
3. **Guided testing.** In the manuscript, the learned mixtures assess the reliability of an input annotation. A low-confidence annotation is revised when the classifier predicts a different class. See [Testing](#testing) for the available evaluation modes.

## Installation

Clone the repository and create a Python environment:

```bash
git clone https://github.com/AlejandraM97/2026_Uncertainty_SMUrF.git
cd 2026_Uncertainty_SMUrF
python -m venv .venv
source .venv/bin/activate
```

Install a CUDA-enabled build of PyTorch and TorchVision compatible with your system using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then install the listed requirements and the additional packages imported by the training code:

```bash
python -m pip install -c constraints.txt -r requirements.txt \
    numpy pyyaml pillow pandas scikit-image scikit-learn scipy \
    albumentations matplotlib networkx tqdm einops
```

The training code uses CUDA. The repository pins NumPy in `constraints.txt` but does not provide a fully pinned environment.

## Data Availability

The source CT images and radiological annotations are available through [LIDC-IDRI at The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/). The manuscript uses **251 nodules for training** (162 benign and 89 malignant) and **31 for testing** (13 benign and 18 malignant). The experiment CSV, processed arrays, and checkpoints are not included in this checkout.

## Dataset Preparation

The active [LIDC-IDRI loader](models/basic_template_nodules_SPD_MorphM_GuidedTest_Rad.py) expects preprocessed NumPy images and masks and a CSV named `dataset_LIDC_all_best_matches_2612_with_masks.csv` inside the configured `data_folder`.

| CSV field | Use |
| --- | --- |
| `best_match`, `seg` | Paths to the nodule image and segmentation mask arrays |
| `label_type` | Selects `Clean agreement` for training and `Clean label` for testing |
| `agreement`, `radiologist` | Filters eligible test rows |
| `MMV`, `malignancy_agg` | Consensus malignancy score and aggregate reference score |
| `R1`–`R4` | Individual reader scores used by the training corruption procedure when present |

Use paths that resolve from the working directory, or absolute paths. The loader excludes indeterminate consensus scores and resizes inputs to 32 × 32. A raw TCIA download needs to be preprocessed before it can be used with this loader.

## Configuration

Copy the [training configuration](models/tcl/configs/TR0.1_TES0.0_train_only_or_perfect_guidance.yml) or the [radiologist-guided configuration](models/tcl/configs/TR0.1_Radiologist_train_and_guided_test.yml). Set `data_folder` to the directory containing your CSV, `guided_export_root` to a writable directory, and `wandb: false` for local runs without Weights & Biases. The bundled configurations use `model_name: tcl`, `encoder_name: spd_head_module`, and distributed training on one GPU.

## Training

With a prepared dataset and your local configuration saved as `lidc_local.yml`, use the launcher required by the bundled distributed configuration:

```bash
torchrun --standalone --nproc-per-node=1 main.py lidc_local.yml
```

Set `train_noise` in the YAML to change the fraction of training samples selected for simulated corruption. The active loader uses seed 42 for that selection.

## Model Variants

The default entry point uses the SPD encoder. The [models directory](models/) also contains experimental ResNet, SPD, and segmentation-based variants. These files are research variants and are not exposed as separate commands by the default entry point.

## Testing

Set `guided_test: true` to enable guided evaluation. Select the source of guidance in the YAML:

- **Simulated annotations.** Leave `test_reader` unset and use `r_test` to set the corruption fraction. The manuscript evaluates 0.2, 0.4, and 0.6. The [20% configuration](models/tcl/configs/TR0.1_TES0.2_guided_test_only.yml) shows the settings.
- **Individual radiologist annotations.** Set `test_reader` to the desired reader column (`R1`–`R4`) and `r_test: 0.0`. If guidance is unavailable for a nodule, evaluation uses the classifier prediction.

For checkpoint-only evaluation, set `guided_test_only: true` and provide `resume_name` and a positive `resume_epoch` in a complete training YAML. Use one process.

## Guided Decision Threshold

The updated code supports `gmm_strict` and `gmm_adaptive`. Both estimate the probability that a guided label belongs to the clean mixture component. Strict guidance uses the `gmm_clean_threshold` to decide whether to keep the label. Adaptive guidance uses that probability to blend the guided label with the classifier score. The `strict` and `weighted` modes provide classifier-based comparisons.

## Outputs

Guided evaluation exports per-nodule predictions and confidence scores to CSV under `guided_export_root`. The training configuration controls checkpoint saving through `save_checkpoints` and `save_freq`.

## Reproducibility

Record the repository commit, YAML configuration, software versions, data split, and corruption settings. The analysis notebooks include [manuscript figures](SMUrF_Analisis_Con_Figuras_Paper.ipynb), [guided relabeling analysis](SMUrF_Epoch_Selection_and_Relabeling_Visual_Analysis_GMMConsensus.ipynb), and [patient-level bootstrap analysis](Statistical_tests_SMUrF_PatientBootstrap_31AUCs.ipynb). Reproducing the manuscript results also requires the original preprocessed data and split metadata.

## Citation

When referring to this work, use the manuscript title and author list above.

## License

The code is available under the [MIT License](LICENSE).

## Contact

For questions about G-SMURf, contact Alejandra Moreno at <alejandra.moreno@saber.uis.edu.co>.
