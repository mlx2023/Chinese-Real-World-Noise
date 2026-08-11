# DNS experiment patch for the revised IFSP submission

This folder contains replacement/new scripts for:

- held-out test-only objective evaluation
- ECAPA speaker-similarity evaluation with a documented fallback
- lambda_spk trade-off tables
- unseen-noise test-set construction
- SNR-bin and noise-scene analysis
- pseudo-ASR on held-out test utterances
- RTF wording as "no extra inference cost"
- bootstrap confidence intervals

Copy these files into:

```text
D:\DNS\DNS_Dataset\training model
```

The current Codex session only had read permission for that folder, so the files were generated here instead of overwriting your project directly.

## Minimal command flow

```powershell
cd "D:\DNS\DNS_Dataset\training model"

python build_metadata.py --dataset_dir dataset\testing_set --split test --seen_status seen

python evaluate_official.py `
  --split test `
  --dataset_dir dataset\testing_set `
  --systems noisy,official,lambda0,lambda01,lambda02 `
  --save_per_utterance `
  --out_json output\eval_test_only.json `
  --out_csv output\eval_test_only.csv

python build_unseen_noise_test.py `
  --clean_dir dataset\testing_set\clean `
  --unseen_noise_dir "D:\DNS\DNS_Dataset\ICASSP_2021_DNS_Challenge\datasets\noisy_self_unseen" `
  --out_dir dataset\unseen_noise_test_set `
  --num_samples 400 `
  --snr_lower -5 `
  --snr_upper 15 `
  --seed 2026

python evaluate_official.py `
  --split unseen_noise_test `
  --dataset_dir dataset\unseen_noise_test_set `
  --systems official,lambda0,lambda01 `
  --save_per_utterance `
  --out_json output\eval_unseen_noise.json `
  --out_csv output\eval_unseen_noise.csv

python evaluate_spk_sim.py `
  --split test `
  --dataset_dir dataset\testing_set `
  --systems noisy,official,lambda0,lambda01,lambda02 `
  --model ecapa_tdnn `
  --out_json output\spk_similarity_test.json `
  --out_csv output\spk_similarity_test.csv

python pseudo_asr_proxy.py `
  --split test `
  --dataset_dir dataset\testing_set `
  --num_samples 400 `
  --seed 2026 `
  --systems noisy,official,lambda0,lambda01 `
  --out_json output\pseudo_asr_test400.json `
  --out_csv output\pseudo_asr_test400.csv

python analyze_by_snr.py `
  --eval_csv output\eval_test_only.csv `
  --metadata_csv dataset\testing_set\metadata.csv `
  --out_csv paper_figs\table_snr_bin.csv `
  --out_fig paper_figs\fig_snr_bin_sisdr.png

python analyze_by_scene.py `
  --eval_csv output\eval_test_only.csv `
  --metadata_csv dataset\testing_set\metadata.csv `
  --out_csv paper_figs\table_scene_metrics.csv `
  --out_fig paper_figs\fig_scene_gain.png

python bootstrap_ci.py `
  --eval_csv output\eval_test_only.csv `
  --out_csv paper_figs\table_bootstrap_ci.csv `
  --n_bootstrap 1000 `
  --seed 2026

python rtf_benchmark.py `
  --dataset_dir dataset\testing_set `
  --systems official,lambda0,lambda01 `
  --out_csv paper_figs\table_rtf_no_extra_latency.csv

python compare_summary.py `
  --eval_test output\eval_test_only.csv `
  --eval_unseen output\eval_unseen_noise.csv `
  --spk output\spk_similarity_test.csv `
  --asr output\pseudo_asr_test400.csv `
  --out_dir paper_figs
```

## Failure-aware fine-tuning workflow

This is the revised paper direction. It keeps the ZipEnhancer architecture and enhancement loss unchanged, and only changes the second-stage sampling distribution.

```powershell
cd "D:\DNS\DNS_Dataset\training model"

python build_metadata.py --dataset_dir dataset --out_dir dataset

python evaluate_official.py `
  --split validation `
  --dataset_dir dataset\validation_set `
  --systems official,random_ft `
  --random-ft-run-dir "output\no spk_loss" `
  --save_per_utterance `
  --out_json output\val_random_ft_summary.json `
  --out_csv output\val_random_ft_per_utterance.csv

python analyze_failure_groups.py `
  --metadata_csv dataset\val_metadata.csv `
  --per_utt_csv output\val_random_ft_per_utterance.csv `
  --metric sisdr `
  --bottom_ratio 0.2 `
  --out_json failure_groups.json `
  --out_csv output\failure_group_report.csv

python train_ans.py `
  --stage failure_aware `
  --no-resume `
  --init-ckpt "output\no spk_loss\checkpoints\best.pt" `
  --run-name failure_aware_ft `
  --train-metadata-csv dataset\train_metadata.csv `
  --failure-groups-json failure_groups.json `
  --failure-ratio 0.5 `
  --spk-loss-weight 0.0 `
  --lr 5e-6 `
  --epochs 3 `
  --steps-per-epoch 3000

python evaluate_official.py `
  --split test `
  --dataset_dir dataset\testing_set `
  --systems official,random_ft,failure_aware_ft `
  --random-ft-run-dir "output\no spk_loss" `
  --failure-aware-run-dir "output\failure_aware_ft" `
  --save_per_utterance `
  --out_json output\test_failure_aware_summary.json `
  --out_csv output\test_failure_aware_per_utterance.csv

python evaluate_group_robustness.py `
  --metadata_csv dataset\test_metadata.csv `
  --per_utt_csv output\test_failure_aware_per_utterance.csv `
  --failure_groups failure_groups.json `
  --out_dir paper_figs
```

## Important paper wording

Use:

```text
The validation set is used only for model selection and hyperparameter selection.
All final objective metrics are reported on the held-out test set only.
```

Use:

```text
CER/WER evaluates downstream ASR robustness and phonetic content preservation.
```

Avoid:

```text
CER/WER proves speaker identity preservation.
```

Use:

```text
Because the speaker-aware loss is used only during training and the ZipEnhancer backbone is unchanged, the method introduces no additional inference parameters. The measured RTF remains comparable to the official model under identical OLA settings.
```

Avoid:

```text
Fine-tuning improves RTF.
```
