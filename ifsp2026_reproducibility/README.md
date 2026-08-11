# IFSP 2026 Reproducibility Package

This folder preserves the lightweight reproducibility assets for the IFSP 2026 paper:

**SI-SDR-Guided Failure-Aware Fine-Tuning for Mandarin Speech Enhancement under Chinese Real-World Noises**

Paper ID: **P1024**

The package is intentionally small. It does not duplicate large public audio corpora, generated noisy-clean training audio, cache files, or model checkpoints. Instead, it records the exact local synthesis recipe, split metadata, evaluation scripts, and result tables needed to reconstruct the experiment.

## Folder Contents

```text
ifsp2026_reproducibility/
  dataset_synthesis/
    noisyspeech_synthesizer.cfg
    noisyspeech_synthesizer_singleprocess.py
    audiolib.py
    utils.py
    filter_noise_keep_lists.py
    requirements_dns_synthesis.txt
    train.lst
    logs/source_files.csv
    keep_lists/
  split/
    split_train.py
    split_manifest_20260124_150324.json
    train_metadata.csv
    val_metadata.csv
    test_metadata.csv
  training_code/
    ans_training/
    training, evaluation, analysis, and figure-generation scripts
    failure target JSON files
  results/
    per-utterance and summary CSV/JSON outputs used by the paper
  paper_figs/
    tables and figures generated for the paper
  paper/
    paper source/final files and paper figures
  FILE_MANIFEST.csv
```

## External Data Sources

The large audio folders are not included here. Reconstruct them from the following sources and place them under the same relative folder structure used by the scripts.

### Clean Mandarin Speech

- AISHELL-1 / OpenSLR SLR33
  - local relative folder used in this project: `datasets/clean/train_clean/slr33_aishell`
- THCHS-30 / OpenSLR SLR18
  - local relative folder used in this project: `datasets/clean/train_clean/SLR18_THCHS00`

### Public Noise Sources

- WHAM! noise
  - local relative folder: `datasets/noisy_online/wham_noise`
- MUSAN
  - local relative folder: `datasets/noisy_online/musan`
- ESC-50
  - local relative folder: `datasets/noisy_online/ESC-50`
- DEMAND
  - local relative folder: `demand`

### Self-Collected Chinese Real-World Noise

This repository itself contains the self-collected noise dataset:

- scenes: `hospital`, `market`, `rail_station`, `restaurant`
- total files: 3338 WAV files
- total duration: 7.42 h

## Noisy-Clean Pair Synthesis

The original paired noisy-clean data were generated with:

```bash
python noisyspeech_synthesizer_singleprocess.py --cfg noisyspeech_synthesizer.cfg
```

Key settings preserved in `dataset_synthesis/noisyspeech_synthesizer.cfg`:

- sample rate: 16 kHz
- target sample length: 30 s
- SNR range: -5 dB to 15 dB
- randomized SNR: enabled
- triangular SNR mode: -2 dB
- target level range: -35 dBFS to -15 dBFS
- single utterance clean speech mode: enabled
- multi-source noise: enabled
- noise overlay probability: 0.35
- random noise gain envelope: enabled
- ISR speech-aware adjustment: enabled

The synthesizer script uses:

- `np.random.seed(5)`
- `random.seed(5)`

The generated pair list is preserved in:

- `dataset_synthesis/train.lst`

It contains 17,785 noisy-clean pairs.

The source-file trace is preserved in:

- `dataset_synthesis/logs/source_files.csv`

The filtered noise file lists are preserved under:

- `dataset_synthesis/keep_lists/`

## Train / Validation / Test Split

The generated paired data were split with:

- `split/split_train.py`
- `split/split_manifest_20260124_150324.json`

Final split sizes:

| Split | Pairs |
|---|---:|
| training | 14,185 |
| validation | 1,800 |
| test | 1,800 |

The final metadata files are:

- `split/train_metadata.csv`
- `split/val_metadata.csv`
- `split/test_metadata.csv`

Note: the split manifest may contain an older absolute Windows root such as `D:\DNS\DNS_Dataset\...`. Replace that root with your local project root when reproducing.

## Failure-Aware Fine-Tuning

The main paper experiment is reproduced with the scripts in `training_code/`.

Important files:

- `training_code/README.md`
- `training_code/train_ans.py`
- `training_code/evaluate_official.py`
- `training_code/evaluate_group_robustness.py`
- `training_code/build_enhanced_failure_targets.py`
- `training_code/experiment_utils.py`
- `training_code/failure_targets_bottom10_sisdr.json`
- `training_code/failure_targets_bottom20_sisdr.json`
- `training_code/failure_targets_bottom30_sisdr.json`

The paper compares the same checkpoint, architecture, loss, learning rate, and epoch budget while changing only the second-stage sampling distribution.

## Results

The final result tables and per-utterance outputs are under:

- `results/`
- `paper_figs/`

Important result files include:

- `results/test_full_system_summary.json`
- `results/test_full_system_per_utterance.csv`
- `results/test_bottom_ablation_same_eval_summary.json`
- `results/test_bottom_ablation_same_eval_per_utterance.csv`
- `results/val_random_ft_per_utterance.csv`
- `results/train_random_ft_sisdr_per_utterance.csv`

## Checkpoints

Model checkpoint files are not included in this lightweight cloud package.

To reproduce from scratch, regenerate the paired dataset, rebuild cache if desired, and rerun the training commands in `training_code/README.md`.

If retaining exact local checkpoints separately, keep the `best.pt` files for:

- `no spk_loss`
- `continue_ft_uniform`
- `failure_aware_bottom10_sisdr`
- `failure_aware_bottom20_sisdr`
- `failure_aware_bottom30_sisdr`

## Integrity

`FILE_MANIFEST.csv` records file paths, sizes, and SHA256 hashes for this reproducibility package.

