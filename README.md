# Chinese Real-World Noise Dataset

This repository contains self-collected Chinese real-world environmental noise recordings for speech enhancement and noise-robust speech processing research.

## Overview

- **Dataset name:** Chinese Real-World Noise Dataset
- **Audio format:** WAV
- **Sample rate:** 16 kHz
- **Scenes:** hospital, market, rail_station, restaurant
- **Number of audio files:** 3338
- **Total duration:** 7.42 hours
- **License:** CC BY-NC 4.0

## Directory Structure

```text
.
??? hospital/
??? market/
??? rail_station/
??? restaurant/
??? metadata.csv
??? scene_summary.csv
??? README.md
??? LICENSE
??? CITATION.cff
??? .gitattributes
??? .gitignore
```

Each scene folder may contain several recording-session subfolders, such as `hospital_1_16k` or `market_3_16k`.

## Scene Summary

| Scene | Files | Duration | Description |
|---|---:|---:|---|
| hospital | 167 | 0.37 h | Hospital indoor ambient noise and public-area acoustic background. |
| market | 1799 | 4.00 h | Market noise with crowd activity and vendor/environmental sounds; used as a test-only unseen scene in our experiments. |
| rail_station | 323 | 0.72 h | Rail-station background noise, including station ambience and announcement-like acoustic conditions. |
| restaurant | 1049 | 2.33 h | Restaurant noise with dining-room ambience and multi-speaker background activity. |

## Metadata

The file `metadata.csv` provides one row per WAV file with the following fields:

- `file_path`: relative path to the audio file
- `scene`: top-level acoustic scene label
- `subfolder`: recording-session folder
- `duration_sec`: audio duration in seconds
- `sample_rate`: sampling rate in Hz
- `channels`: number of audio channels
- `bit_depth`: WAV bit depth
- `format`: audio format
- `location_type`: coarse location category
- `collection_source`: self-collected
- `split_note`: how the scene was used in our experiments
- `license`: dataset license

The file `scene_summary.csv` provides per-scene file counts and total duration.

## Recommended Experimental Usage

In our Mandarin speech enhancement experiments, hospital, rail_station, and restaurant are used as seen self-collected noise scenes. The market scene is reserved as a test-only unseen scene to evaluate generalisation to a new real-world acoustic environment.

This is only a recommended protocol. Users may define their own train, validation, and test splits as long as they avoid overlap of exact noise segments between training and evaluation.

## Intended Use

This dataset is intended for academic and non-commercial research on:

- speech enhancement
- Mandarin speech enhancement
- noise-robust speech processing
- domain adaptation under Chinese real-world noises
- unseen-scene robustness evaluation

## IFSP 2026 Reproducibility

A lightweight reproducibility package for the associated IFSP 2026 paper is available in:

```text
ifsp2026_reproducibility/
```

It includes the noisy-clean synthesis recipe, train/validation/test split metadata, failure-aware fine-tuning code, result tables, paper figures, and final paper files. Large public audio corpora, generated paired audio, cache files, and model checkpoints are intentionally not duplicated in this repository.

## Privacy and Ethical Notes

The recordings are intended to capture environmental noise rather than private conversations. Users should not attempt to identify individuals, locations, or speakers from the audio. If any privacy-sensitive content is discovered, please contact the maintainer so that the corresponding file can be reviewed or removed.

## License

This dataset is released under the **Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)**.

You may share and adapt the dataset for non-commercial purposes, provided that appropriate credit is given. Commercial use is not permitted without additional permission.

See `LICENSE` or visit: https://creativecommons.org/licenses/by-nc/4.0/

## Citation

If you use this dataset, please cite the associated paper or this repository. A `CITATION.cff` file is included for GitHub citation support.

```bibtex
@misc{mei2026_chinese_real_world_noise,
  title={Chinese Real-World Noise Dataset},
  author={Mei, Lingxiang},
  year={2026},
  howpublished={GitHub repository},
  note={Self-collected Chinese real-world noise recordings for speech enhancement research}
}
```

## Maintainer

Lingxiang Mei  
International School, Beijing University of Posts and Telecommunications  
Email: meilx@bupt.edu.cn
