import argparse
import csv
import json
import os
import time
import random
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

# Silence non-actionable warnings that tend to spam the console/log.
warnings.filterwarnings(
    "ignore",
    message=r"pkg_resources is deprecated as an API\..*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"expandable_segments not supported on this platform.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    message=r"`torch\.cuda\.amp\.autocast\(args\.\.\.\)` is deprecated\..*",
    category=FutureWarning,
)

try:
    from preprocess_cache import preprocess_dataset
except Exception:
    preprocess_dataset = None
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

try:
    from modelscope.models.audio.ans.zipenhancer import mag_pha_istft as _ms_mag_pha_istft
    from modelscope.models.audio.ans.zipenhancer import mag_pha_stft as _ms_mag_pha_stft

    mag_pha_stft = _ms_mag_pha_stft
    mag_pha_istft = _ms_mag_pha_istft
except Exception:
    from ans_training.audio_tf import mag_pha_istft, mag_pha_stft
from ans_training.audio_tf import mag_pha_istft as _local_mag_pha_istft
from ans_training.dataset import DnsMagPhaDataset, collate_dns, resolve_pairs
from ans_training.losses import MultiLoss
from ans_training.metrics import si_sdr_db, try_pesq, try_stoi
from ans_training.model import ZipEnhancerConfig, ZipEnhancerLike


def _to_float(x: Any) -> Optional[float]:
    if x in [None, ""]:
        return None
    try:
        v = float(x)
        if not np.isfinite(v):
            return None
        return v
    except Exception:
        return None


def _snr_bin(snr_v: Any) -> str:
    s = _to_float(snr_v)
    if s is None:
        return ""
    if s < 0:
        return "low_snr"
    if s < 10:
        return "mid_snr"
    return "high_snr"


def _read_csv_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _load_failure_targets(path: str) -> Tuple[List[str], List[str]]:
    obj = json.load(open(path, "r", encoding="utf-8"))
    if isinstance(obj, dict):
        groups = [str(x) for x in obj.get("failure_groups", []) if str(x).strip()]
        utt_ids = [str(x) for x in obj.get("failure_utt_ids", []) if str(x).strip()]
        return groups, utt_ids
    if isinstance(obj, list):
        return [str(x) for x in obj if str(x).strip()], []
    raise TypeError(f"Unrecognized failure target json format: {path}")


def _load_failure_groups(path: str) -> List[str]:
    groups, _ = _load_failure_targets(path)
    return groups


def _row_group(r: Dict[str, Any]) -> str:
    g = str(r.get("group", "") or "").strip()
    if g:
        return g
    scene = str(r.get("noise_scene", "") or "").strip()
    sb = str(r.get("snr_bin", "") or "").strip() or _snr_bin(r.get("snr"))
    return f"{scene}_{sb}" if scene and sb else ""


def _build_failure_aware_sampler(
    train_ds: DnsMagPhaDataset,
    metadata_csv: str,
    failure_groups_json: str,
    failure_ratio: float,
) -> WeightedRandomSampler:
    rows = _read_csv_rows(metadata_csv)
    fid_to_group: Dict[str, str] = {}
    for r in rows:
        fid = str(r.get("utt_id", "") or r.get("fileid", "") or "").strip()
        if not fid:
            continue
        fid_to_group[fid] = _row_group(r)

    failure_groups_raw, failure_utt_ids_raw = _load_failure_targets(failure_groups_json)
    failure_groups = set(failure_groups_raw)
    failure_utt_ids = set(failure_utt_ids_raw)
    failure_idx: List[int] = []
    normal_idx: List[int] = []

    for i, (fid, _, _) in enumerate(getattr(train_ds, "pairs", [])):
        g = fid_to_group.get(str(fid), "")
        if str(fid) in failure_utt_ids or (g and (g in failure_groups)):
            failure_idx.append(i)
        else:
            normal_idx.append(i)

    if not failure_idx or not normal_idx:
        weights = torch.ones(len(train_ds), dtype=torch.double)
        return WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    fr = float(failure_ratio)
    fr = max(0.0, min(1.0, fr))
    w_f = fr / float(len(failure_idx))
    w_n = (1.0 - fr) / float(len(normal_idx))

    weights = np.zeros(len(train_ds), dtype=np.float64)
    for i in failure_idx:
        weights[i] = w_f
    for i in normal_idx:
        weights[i] = w_n
    weights_t = torch.from_numpy(weights).to(dtype=torch.double)
    return WeightedRandomSampler(weights_t, num_samples=len(train_ds), replacement=True)


# ============================
# 默认训练参数（直接改这里即可）
# ============================

# 参数说明（中文）：
# - 数据路径：
#   - train/val/test 三套数据必须是固定目录结构：每个 root 下包含 clean/ 与 noisy/。
#   - 本脚本不再支持从 train 里按比例切分验证集（即无 val_ratio 逻辑）。
# - 训练吞吐/显存：
#   - batch_size、min_sec/max_sec 是最敏感的显存开关；显存不足优先减它们。
#   - grad_accum 用于在不显著增加显存的情况下获得更大的等效 batch。
# - 评估速度：
#   - PESQ 很慢，训练过程中建议关闭或设置 eval_pesq_every>0 降频。
#   - eval_max_utts 控制每次评估抽样数量，越大越稳定但越慢。
# - 上下文评估（OLA）：
#   - 用于验证长音频切块推理的边界伪影；建议低频运行（例如每 5~10 个 epoch）。
# - 与官方 ZipEnhancer 对齐：
#   - init_from_pretrained + pretrained_ckpt 用于 warm start。
#   - model_backbone=official_zipenhancer 需要安装 modelscope，且更吃显存。

# ----------------------------
# 命令行参数说明（逐项，中文）
# ----------------------------
# 数据路径：
# - --train-root：训练集根目录（必须有 clean/ noisy/）。
# - --val-root：验证集根目录（必须有 clean/ noisy/）。本脚本强制使用独立 validation_set。
# - --test-root：测试集根目录（必须有 clean/ noisy/）。
#
# 缓存：
# - --train-cache-dir / --val-cache-dir / --test-cache-dir：预处理 .npy cache 目录。
#   - 建议先用 preprocess_cache.py 并行预生成 cache（以及 noisy baseline 指标），训练会更稳更快。
#
# 输出/续训：
# - --out-dir：输出根目录。
# - --run-name：手动指定 run 名称；不指定则自动生成。
# - --no-resume：禁用自动续训（默认会自动从 last.pt 续训）。
# - --resume-start-epoch：覆盖 resume 推断出来的起始 epoch。
# - --resume-epoch-offset：在 resume 的 epoch 基础上加偏移（例如 -1 可重跑当前 epoch）。
# - --no-auto-extend-epochs-on-resume / --resume-extra-epochs：当 resume 已超过 epochs 时是否自动延长训练。
#
# 训练核心（最常调）：
# - --epochs：训练 epoch 数。
# - --batch-size：显存最敏感参数；显存不足优先减它。
# - --grad-accum：梯度累积；等效 batch = batch_size * grad_accum。
# - --min-sec / --max-sec：训练随机裁剪长度（秒）。越长越吃显存但训练更稳。
# - --lr：学习率；发散就减小（常见 1e-5~5e-5）。
# - --warmup-steps：warmup 步数；小 batch/不稳定时可适当增大。
# - --wav-l1-weight：波形 L1 辅助 loss 权重；增大通常能提升 SI-SDR，但过大可能牺牲频域细节。
#
# DataLoader/CPU：
# - --num-workers：Windows 默认 0 最稳；想提速可试 1~2（页面文件要足够大）。
# - --prefetch-factor：配合 num-workers 使用。
# - --threads：torch 内部 CPU 线程数（过大可能反而变慢）。
#
# 训练数值/加速：
# - --no-amp：关闭 AMP（默认开）。
# - --no-pin-memory：关闭 pin_memory（默认开）。
# - --no-tf32：关闭 TF32（默认开）。
# - --no-flash-sdp：关闭 Flash SDP（默认开）。
# - --no-compile：关闭 torch.compile（默认关）。
#
# 模型与初始化：
# - --model-backbone：auto / zipenhancer_like / official_zipenhancer。
#   - official_zipenhancer 更接近官方但更吃显存，且需要 modelscope。
# - --zipenhancer-like-config：ZipEnhancerLike 的结构 JSON。
#   - 建议默认使用 zipenhancer_like_config.json（来自官方 configuration.json 的同字段裁剪）。
# - --no-init-from-pretrained：不加载预训练权重初始化。
# - --pretrained-ckpt：预训练权重路径。
#
# 损失函数：
# - --lambda-phase：相位 loss 权重（通常保持 0 或很小）。
# - --lambda-sisdr：SI-SDR 辅助 loss 权重（建议 0.2~0.3；本脚本强制启用 SI-SDR，且要求 >0）。
# - --no-sisdr-zero-mean：关闭 SI-SDR 的 zero-mean 处理。
# - --spk-loss-weight：音色保持/说话人保持辅助 loss 权重（无 enrollment；训练用 clean 约束，推理不需要）。
# - --spk-loss-type：cosine 或 infonce（推荐 infonce，用 batch 内其他样本做负样本）。
# - --spk-loss-temp：InfoNCE 温度系数（默认 0.07）。
# - --max-grad-norm：梯度裁剪阈值。
#
# 评估：
# - --eval-every：每隔 N 个 epoch 验证一次。
# - --eval-max-utts：每次评估最多抽多少条；训练看趋势建议 100~300。
# - --eval-stoi / --no-eval-stoi：开关 STOI。
# - --eval-pesq / --no-eval-pesq：开关 PESQ（非常慢，训练期可关或降频）。
# - --eval-stoi-every / --eval-pesq-every：每隔 N 次评估才计算 STOI/PESQ。
#
# 上下文(OLA)评估：
# - --context-eval-every：每隔 N 个 epoch 跑一次整段 OLA 评估（0 禁用）。
# - --context-eval-max-utts：每次 OLA 评估抽样数。
# - --context-eval-core-sec / --context-eval-context-sec：OLA 的 core/context 秒数。
#
# 导出试听：
# - --no-export-samples：禁用每 epoch 导出试听样例。
# - --export-samples-every / --export-samples-num：导出频率与数量。

# ============================
# 评估频率与损失函数（最常调，建议优先看这里）
# ============================

# 评估频率控制（训练过程中可用于加速）
# - 每次 eval 都会计算 SI-SDR；STOI/PESQ 可按频率降采样（因为很慢，尤其 PESQ）。
# - 0 表示“每次评估都计算”；>0 表示“每隔 N 次评估才计算一次”。
DEFAULT_EVAL_STOI_EVERY = 0
DEFAULT_EVAL_PESQ_EVERY = 0

# 损失函数/训练细节（可调）
# DEFAULT_LAMBDA_PHASE:
# - 相位损失权重。一般保持 0（只靠幅度 + SI-SDR + wav_l1 即可）；如果你想更强调“听感细节/相位一致性”，可尝试很小的值。
DEFAULT_LAMBDA_PHASE = 0.0
# DEFAULT_LAMBDA_SISDR:
# - SI-SDR 辅助损失权重（本脚本强制启用且要求 >0）。
# - 你希望“人耳感知大、SI-SDR 适中”，建议 0.2~0.3 起步，再做消融。
# - 默认的DEFAULT_LAMBDA_SISDR = 0.25
DEFAULT_LAMBDA_SISDR = 0.25
# DEFAULT_ENABLE_SISDR:
# - 历史兼容开关（目前训练中强制启用 SI-SDR，不再通过命令行关闭）。保留该常量仅用于集中管理默认值的可读性。
DEFAULT_ENABLE_SISDR = True
# DEFAULT_SISDR_ZERO_MEAN:
# - SI-SDR 计算是否做 zero-mean（去直流分量）。一般建议保持 True，更稳定。
DEFAULT_SISDR_ZERO_MEAN = True

# DEFAULT_SPK_LOSS_WEIGHT:
# - 无 enrollment 的“音色/说话人保持”辅助损失权重（训练用 clean 做约束，推理只需 noisy）。
# - 该项用于减少“把短时干扰人声保留下来/或误伤目标音色”的情况；建议从 0.02~0.1 搜索。
DEFAULT_SPK_LOSS_WEIGHT = 0.2
# DEFAULT_SPK_LOSS_TYPE:
# - cosine：仅约束增强与 clean 的相似度；
# - infonce：推荐，利用 batch 内其他样本作为负样本（你数据说话人唯一时尤其合适）。
DEFAULT_SPK_LOSS_TYPE = "infonce"  # cosine | infonce
# DEFAULT_SPK_LOSS_TEMP:
# - InfoNCE 温度系数，batch 小/任务难时可适当调大（例如 0.07->0.1）。
DEFAULT_SPK_LOSS_TEMP = 0.07

# DEFAULT_MAX_GRAD_NORM:
# - 梯度裁剪阈值。发散/Nan 时可适当调小；过小会减慢收敛。
DEFAULT_MAX_GRAD_NORM = 1.0
# DEFAULT_PEAK_NORM:
# - 是否对输入做 peak normalization（峰值归一化）。
# - 一般为与官方/离线推理一致，默认关；如果你数据幅度分布差异大可尝试打开，但要确保训练/推理一致。
DEFAULT_PEAK_NORM = False

# 训练集根目录（必须包含 clean/ 和 noisy/）
DEFAULT_TRAIN_ROOT = r"d:\DNS\DNS_Dataset\training model\dataset\training_set"

# 验证集根目录（必须包含 clean/ 和 noisy/）
DEFAULT_VAL_ROOT = r"d:\DNS\DNS_Dataset\training model\dataset\validation_set"

# 测试集根目录（必须包含 clean/ 和 noisy/）
DEFAULT_TEST_ROOT = r"d:\DNS\DNS_Dataset\training model\dataset\testing_set"

# 输出根目录：会生成 output/<run>/epoch_xxx/ 与 checkpoints/
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "output")

# 用官方已训练模型作为初始化权重（强烈建议先用它做 warm start）
DEFAULT_PRETRAINED_CKPT = os.path.join(
    os.path.dirname(__file__),
    "model_online",
    "speech_zipenhancer_ans_multiloss_16k_base",
    "pytorch_model.bin",
)

# 是否自动加载预训练权重（若文件不存在会自动跳过）
DEFAULT_INIT_FROM_PRETRAINED = True

# waveform L1 loss 权重（用 ISTFT 重建波形再对齐 clean 计算；可显著拉动 SI-SDR）
DEFAULT_WAV_L1_WEIGHT = 0.1

# 预处理缓存目录：会生成 cache/.../clean/*.npy 和 cache/.../noisy/*.npy
DEFAULT_TRAIN_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "dataset", "training_set")
DEFAULT_VAL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "dataset", "validation_set")
DEFAULT_TEST_CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache", "dataset", "testing_set")

# 采样率（DNS 数据默认 16k）
DEFAULT_SR = 16000

# 随机裁剪时长：越长越吃显存（8GB 显存建议 max_sec<=4）
DEFAULT_MIN_SEC = 2.0
DEFAULT_MAX_SEC = 4.0

# 训练轮数
DEFAULT_EPOCHS = 2

# batch_size：显存敏感，8GB 显存建议 4~8；想要等效大 batch 请用 grad_accum
DEFAULT_BATCH_SIZE = 4

# 梯度累积：等效 batch = batch_size * grad_accum（不显著增加显存）
DEFAULT_GRAD_ACCUM = 8

# 学习率
DEFAULT_LR = 2e-5

# warmup 步数
DEFAULT_WARMUP_STEPS = 800

# 随机种子
DEFAULT_SEED = 0

# DataLoader 并行读取进程数。
# Windows 上多进程会导致每个 worker 重新加载 torch/cuDNN DLL，可能触发 WinError 1455（页面文件/虚拟内存不足）。
# 因此默认设为 0（最稳）；如果你确认系统页面文件很大，也可以改成 1~2。
DEFAULT_NUM_WORKERS = 0

# 训练期快速评估默认策略：
# - 评估阶段会计算 SI-SDR（始终计算），并可选计算 STOI/PESQ。
# - PESQ 很慢，且在某些样本上可能耗时很长，因此默认关闭。
# - 训练期间为了观察趋势而不是产出最终论文指标，通常只评估一小部分 utterances。
#   但如果样本数过小（例如 20），评估波动会很大（你看到过 noisy baseline 在不同 epoch 跳变）。
#   因此这里默认把评估样本数调大以获得更稳定的曲线，并把评估频率调低以控制总体耗时。
#
# DEFAULT_EVAL_STOI:
# - True: 在验证/测试评估中计算 STOI（可懂度，0~1）。
# - False: 不计算 STOI；评估更快。
DEFAULT_EVAL_STOI = True
# DEFAULT_EVAL_PESQ:
# - True: 在验证/测试评估中计算 PESQ（感知质量分数）。
# - False: 不计算 PESQ；评估更快（推荐训练过程中保持 False）。
DEFAULT_EVAL_PESQ = True
# DEFAULT_EVAL_MAX_BATCHES:
# - 0: 不限制 batch 数（但仍可能受 DEFAULT_EVAL_MAX_UTTS 限制）。
# - >0: 最多评估 N 个 batch（更快，但统计更不稳定）。
DEFAULT_EVAL_MAX_BATCHES = 0
# DEFAULT_EVAL_MAX_UTTS:
# - 0: 不限制 utterance 数（会评估完整验证集；非常慢）。
# - >0: 最多评估 N 条 utterances（推荐 100~300 用于训练趋势，最终报告可单独全量跑）。
DEFAULT_EVAL_MAX_UTTS = 0

DEFAULT_TEST_MAX_UTTS = DEFAULT_EVAL_MAX_UTTS

# 上下文推理能力验证（整段 + OLA）：默认每隔 N 个 epoch 对 VAL 子集跑一次
# 这个评估用于验证“长音频切块推理（Overlap-Add）”时是否会产生块边界伪影/一致性问题。
# 与训练时的随机裁剪（2~4s）不同，context-eval 会对“整段 utterance”做分块增强再计算指标。
#
# DEFAULT_CONTEXT_EVAL_EVERY:
# - 0: 禁用上下文 OLA 评估。
# - >0: 每隔 N 个 epoch 运行一次（建议 5~10）。
DEFAULT_CONTEXT_EVAL_EVERY = 1
# DEFAULT_CONTEXT_EVAL_MAX_UTTS:
# - 每次上下文评估抽取多少条验证集 utterances。
# - 0 表示全量（不推荐，会非常慢）。
DEFAULT_CONTEXT_EVAL_MAX_UTTS = 100
# DEFAULT_CONTEXT_EVAL_CORE_SEC:
# - OLA 推理时每个 chunk 的“核心输出”长度（秒）。最终拼接时只取核心部分。
# - core 越大，chunk 数越少、速度更快，但显存占用更高。
DEFAULT_CONTEXT_EVAL_CORE_SEC = 2.0
# DEFAULT_CONTEXT_EVAL_CONTEXT_SEC:
# - OLA 推理时每个 chunk 左右额外附加的上下文长度（秒）。
# - context 越大，块边界越平滑（更不容易断裂/爆音），但计算更慢。
DEFAULT_CONTEXT_EVAL_CONTEXT_SEC = 0.3

# 预取 batch 数（配合 num_workers 提升吞吐）
DEFAULT_PREFETCH_FACTOR = 4

# CPU 线程数（torch 内部算子线程；过大反而可能抢占导致变慢）
DEFAULT_THREADS = 8

# 是否开启 AMP 混合精度（强烈建议 True，可明显省显存/提速）
DEFAULT_AMP = True

# 是否开启 pin_memory（建议 True，提升 CPU->GPU 传输速度）
DEFAULT_PIN_MEMORY = True

# early stop 的耐心（多少个 epoch 没提升就停止；0 表示不早停）
DEFAULT_PATIENCE = 15

# 是否启用 TF32（一般能加速矩阵乘/卷积，可能带来极小数值差异）
DEFAULT_TF32 = True

# 是否启用 Flash SDP（注意力更快更省显存；若驱动/torch 不支持会自动回退）
DEFAULT_FLASH_SDP = True

# 是否启用 torch.compile（Windows 上若 triton 不可用会报错；因此默认关，想开再手动改 True）
DEFAULT_COMPILE = False

# 是否在每个 epoch 导出少量试听样例（noisy/clean/enhanced）
DEFAULT_EXPORT_SAMPLES = True

# 每隔多少个 epoch 导出一次试听样例
DEFAULT_EXPORT_SAMPLES_EVERY = 1

# 每次导出多少条样例（建议 1~5）
DEFAULT_EXPORT_SAMPLES_NUM = 1

# 如果启用了 resume，但 checkpoint 显示 next_epoch 已经超过 epochs：
# 是否自动把总 epochs 往后延长，保证能继续训练
DEFAULT_AUTO_EXTEND_EPOCHS_ON_RESUME = True

# 自动延长的 epoch 数（例如上次训练到 5，这里默认再跑 5 个：6~10）
DEFAULT_RESUME_EXTRA_EPOCHS = 3

# 验证频率：每隔多少个 epoch 才跑一次验证（>1 可明显减少总耗时）。
# 默认每个 epoch 都跑一次验证（SISDR 曲线更直观，便于写论文/画图）。
DEFAULT_EVAL_EVERY = 1

# 每个 epoch 最多训练多少个 step（None 表示跑完整个 epoch）。
# 用于快速产出可记录的 checkpoint（例如 100~500）。
DEFAULT_STEPS_PER_EPOCH = 3000

# 模型结构配置文件（ZipEnhancerLike 用）：
# - 默认会读取本项目根目录下的 zipenhancer_like_config.json。
# - 你可以复制/修改该文件来做结构 ablation，但会影响与预训练权重/官方模型的可比性。
DEFAULT_ZIPENHANCER_LIKE_CONFIG_JSON = os.path.join(os.path.dirname(__file__), "zipenhancer_like_config.json")

# 其它命令行参数默认值（集中管理）
DEFAULT_RUN_NAME = None
DEFAULT_RESUME = True
DEFAULT_RESUME_START_EPOCH = None
DEFAULT_RESUME_EPOCH_OFFSET = 0
DEFAULT_MODEL_BACKBONE = "auto"


def load_zipenhancer_like_cfg(path: str) -> ZipEnhancerConfig:
    p = str(path or "").strip()
    if p and os.path.exists(p):
        obj = json.load(open(p, "r", encoding="utf-8"))
    else:
        obj = {}

    # Support two formats:
    # 1) Our compact format: {dense_channel, num_tsconformers, num_encoder_layers, ...}
    # 2) Official configuration.json format: {model:{dense_channel,num_tsconformers,former_conf:{...}}}
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        model = obj.get("model") or {}
        former_conf = model.get("former_conf") or {}
        dense_channel = int(model.get("dense_channel", 64))
        num_tsconformers = int(model.get("num_tsconformers", 4))
        num_encoder_layers = former_conf.get("num_encoder_layers", [1, 1, 1, 1])
        downsampling_factor = former_conf.get("downsampling_factor", [1, 2, 2, 1])
        f_downsampling_factor = former_conf.get("f_downsampling_factor", [1, 2, 2, 1])
        num_heads = int(former_conf.get("num_heads", 4))
        ff = former_conf.get("feedforward_dim", 256)
        feedforward_dim = int(ff[0] if isinstance(ff, list) and ff else ff)
        cnn_module_kernel = int(former_conf.get("cnn_module_kernel", 15))
        return ZipEnhancerConfig(
            dense_channel=dense_channel,
            num_tsconformers=num_tsconformers,
            num_encoder_layers=list(num_encoder_layers),
            downsampling_factor=list(downsampling_factor),
            f_downsampling_factor=list(f_downsampling_factor),
            num_heads=num_heads,
            feedforward_dim=feedforward_dim,
            cnn_module_kernel=cnn_module_kernel,
        )

    if not isinstance(obj, dict):
        obj = {}

    def _get_list(key: str, default):
        v = obj.get(key, default)
        return list(v) if isinstance(v, (list, tuple)) else list(default)

    dense_channel = int(obj.get("dense_channel", 64))
    num_tsconformers = int(obj.get("num_tsconformers", 4))
    num_heads = int(obj.get("num_heads", 4))
    feedforward_dim = int(obj.get("feedforward_dim", 256))
    cnn_module_kernel = int(obj.get("cnn_module_kernel", 15))
    return ZipEnhancerConfig(
        dense_channel=dense_channel,
        num_tsconformers=num_tsconformers,
        num_encoder_layers=_get_list("num_encoder_layers", [1, 1, 1, 1]),
        downsampling_factor=_get_list("downsampling_factor", [1, 2, 2, 1]),
        f_downsampling_factor=_get_list("f_downsampling_factor", [1, 2, 2, 1]),
        num_heads=num_heads,
        feedforward_dim=feedforward_dim,
        cnn_module_kernel=cnn_module_kernel,
    )


def _fallback_preprocess_dataset(root: str, cache_dir: str, sr: int = 16000):
    os.makedirs(cache_dir, exist_ok=True)
    c_out = os.path.join(cache_dir, "clean")
    n_out = os.path.join(cache_dir, "noisy")
    os.makedirs(c_out, exist_ok=True)
    os.makedirs(n_out, exist_ok=True)

    clean_dir = os.path.join(root, "clean")
    noisy_dir = os.path.join(root, "noisy")
    pairs = resolve_pairs(clean_dir, noisy_dir)

    def _read_wav_1d(path: str) -> np.ndarray:
        wav, file_sr = sf.read(path, dtype="float32", always_2d=False)
        if wav is None:
            raise RuntimeError(f"Failed to read wav: {path}")
        if wav.ndim == 2:
            wav = np.mean(wav, axis=1)
        if int(file_sr) != int(sr):
            raise ValueError(f"Expected {sr}Hz, got {file_sr} for {path}")
        wav = np.asarray(wav, dtype=np.float32)
        wav = np.clip(wav, -1.0, 1.0)
        return wav

    for fileid, clean_path, noisy_path in tqdm(pairs, desc="preprocess_cache", leave=False):
        c_npy = os.path.join(c_out, f"fileid_{fileid}.npy")
        n_npy = os.path.join(n_out, f"fileid_{fileid}.npy")
        if os.path.exists(c_npy) and os.path.exists(n_npy):
            continue
        clean = _read_wav_1d(clean_path)
        noisy = _read_wav_1d(noisy_path)
        np.save(c_npy, clean)
        np.save(n_npy, noisy)


_OFFICIAL_N_FFT = 400
_OFFICIAL_HOP = 100
_OFFICIAL_WIN = 400
_OFFICIAL_COMPRESS = 0.3
_OFFICIAL_CENTER = True


def _stft(wav_bt: torch.Tensor):
    try:
        out = mag_pha_stft(
            wav_bt,
            _OFFICIAL_N_FFT,
            _OFFICIAL_HOP,
            _OFFICIAL_WIN,
            compress_factor=_OFFICIAL_COMPRESS,
            center=_OFFICIAL_CENTER,
        )
    except TypeError:
        out = mag_pha_stft(wav_bt)

    if isinstance(out, (tuple, list)):
        if len(out) < 2:
            raise RuntimeError(f"mag_pha_stft returned too few values: {len(out)}")
        return out[0], out[1]
    raise RuntimeError(f"Unexpected mag_pha_stft return type: {type(out)}")


def _istft(mag: torch.Tensor, pha: torch.Tensor, length: int):
    # Different implementations/signatures exist across ModelScope versions.
    # IMPORTANT: do NOT pass `length` positionally, it may be interpreted as `compress_factor`.
    # NOTE: torch.istft on CUDA in half precision requires power-of-two FFT sizes.
    # Our official setup uses n_fft=400, so ISTFT must run in float32.
    mag_f = mag.float()
    pha_f = pha.float()
    with torch.amp.autocast("cuda", enabled=False):
        # Always use local ISTFT implementation to avoid ModelScope half-precision cuFFT limitations.
        out = _local_mag_pha_istft(
            mag_f,
            pha_f,
            n_fft=_OFFICIAL_N_FFT,
            hop_size=_OFFICIAL_HOP,
            win_size=_OFFICIAL_WIN,
            compress_factor=_OFFICIAL_COMPRESS,
            center=_OFFICIAL_CENTER,
            length=length,
        )

    if isinstance(out, (tuple, list)):
        if len(out) < 1:
            raise RuntimeError("mag_pha_istft returned empty tuple/list")
        out = out[0]

    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"Unexpected mag_pha_istft output type: {type(out)}")

    # Ensure output length matches expectation.
    if out.dim() == 1:
        out = out.unsqueeze(0)
    if out.dim() == 2 and int(out.shape[1]) != int(length):
        t = int(out.shape[1])
        if t > int(length):
            out = out[:, : int(length)]
        else:
            pad = int(length) - t
            out = torch.nn.functional.pad(out, (0, pad))
    return out


def _masked_peak(wav_bt: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    t_max = int(wav_bt.shape[1])
    idx = torch.arange(t_max, device=wav_bt.device).unsqueeze(0)
    m = (idx < lengths.unsqueeze(1)).to(wav_bt.dtype)
    peak = torch.max(torch.abs(wav_bt) * m, dim=1).values
    return torch.clamp(peak, min=1e-6)


def _peak_norm_pair(
    noisy_bt: torch.Tensor, clean_bt: torch.Tensor, lengths: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    peak = _masked_peak(noisy_bt, lengths)
    s = peak.unsqueeze(1)
    return noisy_bt / s, clean_bt / s, peak


def _peak_norm_1d(wav_bt: torch.Tensor) -> torch.Tensor:
    peak = torch.max(torch.abs(wav_bt))
    peak = torch.clamp(peak, min=1e-6)
    return wav_bt / peak


def set_torch_threads(num_threads: int):
    if num_threads and num_threads > 0:
        torch.set_num_threads(num_threads)
        torch.set_num_interop_threads(num_threads)


def set_gpu_perf_flags():
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True


def set_gpu_math_flags(enable_tf32: bool, enable_flash_sdp: bool):
    if not torch.cuda.is_available():
        return
    if enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    try:
        torch.backends.cuda.enable_flash_sdp(bool(enable_flash_sdp))
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    except Exception:
        pass


def has_triton() -> bool:
    try:
        import triton  # type: ignore

        _ = triton
        return True
    except Exception:
        return False


@torch.no_grad()
def enhance_wav_overlap_add(
    model: torch.nn.Module,
    wav_1d: np.ndarray,
    device: torch.device,
    sr: int,
    core_sec: float = 2.0,
    context_sec: float = 0.3,
    use_model_phase: bool = True,
    peak_norm: bool = False,
):
    wav_1d = np.asarray(wav_1d, dtype=np.float32)
    wav_1d = np.clip(wav_1d, -1.0, 1.0)
    t_total = int(wav_1d.shape[0])
    if t_total <= 0:
        return wav_1d

    core_len = max(1, int(round(core_sec * sr)))
    ctx_len = max(0, int(round(context_sec * sr)))
    chunk_len = core_len + 2 * ctx_len
    hop = core_len

    out = np.zeros(t_total, dtype=np.float32)
    wsum = np.zeros(t_total, dtype=np.float32)

    if core_len <= 1:
        core_win = np.ones((core_len,), dtype=np.float32)
    else:
        core_win = np.hanning(core_len).astype(np.float32)
        core_win = np.maximum(core_win, 1e-3)

    n_chunks = int(np.ceil(t_total / float(hop)))
    for k in range(n_chunks):
        core_start = k * hop
        core_end = min(t_total, core_start + core_len)
        core_valid = core_end - core_start
        if core_valid <= 0:
            continue

        start = core_start - ctx_len
        end = start + chunk_len

        left_pad = max(0, -start)
        right_pad = max(0, end - t_total)

        seg = wav_1d[max(0, start) : min(t_total, end)]
        if left_pad > 0 or right_pad > 0:
            seg = np.pad(seg, (left_pad, right_pad), mode="reflect")
        seg = seg[:chunk_len]

        seg_t = torch.from_numpy(seg).to(device).unsqueeze(0)
        if bool(peak_norm):
            seg_t = _peak_norm_1d(seg_t)
        # Official pipeline uses energy normalization: x * norm_factor before STFT,
        # and divides by norm_factor after ISTFT.
        denom = torch.sum(seg_t**2.0)
        # If the segment is near-silent, energy normalization can explode and produce NaNs in the model.
        # Use a safe fallback and also cap the norm factor.
        denom = torch.clamp(denom, min=1e-8)
        norm_factor = torch.sqrt(torch.tensor(float(seg_t.shape[1]), device=device) / denom)
        norm_factor = torch.clamp(norm_factor, max=100.0)
        seg_in = seg_t * norm_factor

        mag, pha = _stft(seg_in)

        def _split_amp_pha(out_any, noisy_mag: torch.Tensor, noisy_pha: torch.Tensor):
            if isinstance(out_any, (tuple, list)):
                if len(out_any) >= 2:
                    return out_any[0], out_any[1]
                raise RuntimeError(f"Model output tuple/list too short: len={len(out_any)}")

            if isinstance(out_any, dict):
                for k1, k2 in [
                    ("amp_g", "pha_g"),
                    ("amp", "pha"),
                    ("mag", "pha"),
                    ("mag_g", "pha_g"),
                ]:
                    if (k1 in out_any) and (k2 in out_any):
                        return out_any[k1], out_any[k2]
                raise RuntimeError(f"Model output dict missing amp/pha keys: keys={list(out_any.keys())}")

            if torch.is_tensor(out_any):
                t = out_any
                # Common packing: [B,2,F,T]
                if t.dim() == 4 and t.shape[1] == 2:
                    return t[:, 0], t[:, 1]
                # Alternative packing: [2,B,F,T]
                if t.dim() == 4 and t.shape[0] == 2 and t.shape[1] == noisy_mag.shape[0]:
                    return t[0], t[1]
                # If only amplitude is returned, fall back to input phase.
                if t.shape == noisy_mag.shape:
                    return t, noisy_pha
                raise RuntimeError(f"Unexpected tensor output shape: {tuple(t.shape)}")

            raise RuntimeError(f"Unexpected model output type: {type(out_any)}")

        try:
            model_out = model(mag, pha, mask=None)
        except TypeError:
            model_out = model(mag, pha)

        amp_g, pha_g = _split_amp_pha(model_out, mag, pha)
        pha_use = pha_g if bool(use_model_phase) else pha
        enh_t = _istft(amp_g, pha_use, length=chunk_len) / norm_factor
        enh_t = enh_t.squeeze(0)
        enh = enh_t.detach().cpu().numpy().astype(np.float32, copy=False)
        if not np.all(np.isfinite(enh)):
            enh = np.nan_to_num(enh, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

        mid = enh[ctx_len : ctx_len + core_len]
        mid = mid[:core_valid]
        w = core_win[:core_valid]

        out[core_start:core_end] += mid * w
        wsum[core_start:core_end] += w

    out = out / np.maximum(wsum, 1e-6)
    out = np.clip(out, -1.0, 1.0)
    return out


class _TeeStd:
    def __init__(self, a, b):
        self._a = a
        self._b = b

    def write(self, s):
        try:
            self._a.write(s)
        except Exception:
            pass
        try:
            self._b.write(s)
        except Exception:
            pass

    def flush(self):
        try:
            self._a.flush()
        except Exception:
            pass
        try:
            self._b.flush()
        except Exception:
            pass


def _is_tensor_like(v: Any) -> bool:
    return hasattr(v, "shape") and hasattr(v, "dtype")


def _looks_like_state_dict(d: Dict[str, Any]) -> bool:
    if not d:
        return False
    if not all(isinstance(k, str) for k in d.keys()):
        return False
    vals = list(d.values())
    return any(_is_tensor_like(v) for v in vals)


def _find_state_dict(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        if _looks_like_state_dict(obj):
            return obj
        for key in ["state_dict", "model", "model_state_dict", "net", "network", "module"]:
            v = obj.get(key, None)
            if isinstance(v, dict) and _looks_like_state_dict(v):
                return v
        for v in obj.values():
            found = _find_state_dict(v)
            if found is not None:
                return found
    return None


def _try_load_state_dict(path: str) -> Optional[Dict[str, Any]]:
    if not path or (not os.path.exists(path)):
        return None
    try:
        obj = torch.load(path, map_location="cpu")
    except Exception:
        return None
    return _find_state_dict(obj)


def _strip_prefix_if_present(state_dict: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    if not state_dict:
        return state_dict
    keys = list(state_dict.keys())
    if not keys:
        return state_dict
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return state_dict


def _auto_map_pretrained_state_dict(
    pretrained: Dict[str, torch.Tensor],
    target: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if not pretrained or not target:
        return {}, {"matched_keys": 0, "matched_numel": 0, "target_numel": 0}

    # Normalize common wrapper prefixes.
    norm = dict(pretrained)
    for p in [
        "module.",
        "model.",
        "generator.",
        "net.",
        "network.",
        "backbone.",
        "speech_zipenhancer.",
    ]:
        norm = _strip_prefix_if_present(norm, p)

    mapped: Dict[str, torch.Tensor] = {}
    used_src = set()

    # 1) Direct key match.
    for k, v in target.items():
        pv = norm.get(k)
        if pv is not None and getattr(pv, "shape", None) == getattr(v, "shape", None):
            mapped[k] = pv
            used_src.add(k)

    # Prepare candidates for suffix/shape matching.
    remaining_src = [(sk, sv) for sk, sv in norm.items() if sk not in used_src]
    # Index by shape -> list of keys.
    shape_index: Dict[Tuple[int, ...], List[str]] = {}
    for sk, sv in remaining_src:
        shp = tuple(getattr(sv, "shape", ()))
        if not shp:
            continue
        shape_index.setdefault(shp, []).append(sk)

    # 2) Suffix match under same shape.
    def try_suffix_match(tk: str, shp: Tuple[int, ...]) -> Optional[str]:
        cands = shape_index.get(shp)
        if not cands:
            return None
        parts = tk.split(".")
        # try longer suffix first for uniqueness
        for n in [6, 5, 4, 3, 2]:
            if len(parts) < n:
                continue
            suf = ".".join(parts[-n:])
            hits = [sk for sk in cands if sk.endswith(suf)]
            if len(hits) == 1:
                return hits[0]
        return None

    for tk, tv in target.items():
        if tk in mapped:
            continue
        shp = tuple(getattr(tv, "shape", ()))
        if not shp:
            continue
        sk = try_suffix_match(tk, shp)
        if sk is None:
            continue
        mapped[tk] = norm[sk]
        # prevent reusing a source key
        shape_index[shp] = [x for x in shape_index.get(shp, []) if x != sk]

    matched_numel = 0
    target_numel = 0
    for k, tv in target.items():
        try:
            target_numel += int(tv.numel())
        except Exception:
            pass
        mv = mapped.get(k)
        if mv is None:
            continue
        try:
            matched_numel += int(mv.numel())
        except Exception:
            pass

    stats = {
        "matched_keys": int(len(mapped)),
        "target_keys": int(len(target)),
        "matched_numel": int(matched_numel),
        "target_numel": int(target_numel),
        "matched_numel_ratio": (float(matched_numel) / float(target_numel)) if target_numel > 0 else 0.0,
    }
    return mapped, stats


def load_pretrained_init(model: torch.nn.Module, ckpt_path: str) -> bool:
    sd_any = _try_load_state_dict(ckpt_path)
    sd = sd_any
    if sd is None:
        return False

    # Map checkpoint keys to current model keys for maximum reuse.
    target_sd = model.state_dict()
    mapped_sd, map_stats = _auto_map_pretrained_state_dict(sd, target_sd)
    missing, unexpected = model.load_state_dict(mapped_sd, strict=False)
    print(
        f"Loaded pretrained init: {ckpt_path} (missing_keys={len(missing)}, unexpected_keys={len(unexpected)}) "
        f"mapped_keys={map_stats.get('matched_keys')}/{map_stats.get('target_keys')} "
        f"mapped_numel_ratio={map_stats.get('matched_numel_ratio'):.3f}"
    )
    return True


class _OfficialZipEnhancerWrapper(nn.Module):
    def __init__(self, official_model: nn.Module):
        super().__init__()
        self.official_model = official_model

    def train(self, mode: bool = True):  # type: ignore[override]
        # Workaround: ModelScope ZipEnhancer (current version) crashes in train() forward
        # (NoneType.chunk inside scaling/out_whiten). Keep it in eval mode to ensure forward works.
        # Gradients still flow and parameters can still be updated.
        super().train(mode)
        self.official_model.eval()
        return self

    def state_dict(self, *args, **kwargs):  # type: ignore[override]
        # Delegate to keep keys identical to official checkpoint (no 'official_model.' prefix).
        return self.official_model.state_dict(*args, **kwargs)

    def load_state_dict(self, state_dict, strict: bool = True):  # type: ignore[override]
        # Delegate to keep keys identical to official checkpoint.
        return self.official_model.load_state_dict(state_dict, strict=strict)

    def forward(self, noisy_mag, noisy_pha, mask=None):
        # ModelScope ZipEnhancer does not take a mask argument.
        out = self.official_model(noisy_mag, noisy_pha)
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            return out[0], out[1]
        raise RuntimeError(f"Unexpected official ZipEnhancer output type={type(out)}")


def _try_build_official_zipenhancer_from_modelscope(ckpt_path: str) -> nn.Module:
    # Note: keep import inside function so training still runs without modelscope.
    import json
    from types import SimpleNamespace

    # The local official model folder contains configuration.json next to pytorch_model.bin
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "configuration.json")
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Official configuration.json not found: {cfg_path}")
    conf = json.load(open(cfg_path, "r", encoding="utf-8"))
    h = SimpleNamespace(**conf.get("model", {}))
    # Important: ZipEnhancer internally does **h.former_conf, so it must be a dict.
    if hasattr(h, "former_conf") and not isinstance(h.former_conf, dict):
        raise TypeError("Expected former_conf to be a dict for official ZipEnhancer")

    from modelscope.models.audio.ans.zipenhancer import ZipEnhancer

    return _OfficialZipEnhancerWrapper(ZipEnhancer(h))


@torch.no_grad()
def export_audio_samples(
    out_dir: str,
    model: torch.nn.Module,
    device: torch.device,
    train_root: str,
    cache_dir: str,
    val_idx,
    seed: int,
    sr: int,
    min_sec: float,
    max_sec: float,
    num_samples: int,
    use_model_phase: bool,
    peak_norm: bool,
):
    os.makedirs(out_dir, exist_ok=True)

    clean_dir = os.path.join(train_root, "clean")
    noisy_dir = os.path.join(train_root, "noisy")
    pairs = resolve_pairs(clean_dir, noisy_dir)

    v = list(val_idx)
    if not v:
        return
    rng = random.Random(int(seed))
    n_take = max(1, int(num_samples))
    # Each exported example is a concatenation of two randomly sampled utterances.
    # This makes the exported wavs change across epochs and also helps you listen to
    # longer contexts without switching files.
    take = [
        (rng.choice(v), rng.choice(v))
        for _ in range(n_take)
    ]

    model_was_training = model.training
    model.eval()
    try:
        def _load_pair(idx_i: int) -> Tuple[str, np.ndarray, np.ndarray]:
            fileid, clean_path, noisy_path = pairs[int(idx_i)]
            c_npy = os.path.join(cache_dir, "clean", f"fileid_{fileid}.npy")
            n_npy = os.path.join(cache_dir, "noisy", f"fileid_{fileid}.npy")
            if os.path.exists(c_npy) and os.path.exists(n_npy):
                clean = np.load(c_npy).astype(np.float32, copy=False)
                noisy = np.load(n_npy).astype(np.float32, copy=False)
            else:
                clean, _ = sf.read(clean_path, dtype="float32", always_2d=False)
                noisy, _ = sf.read(noisy_path, dtype="float32", always_2d=False)
                if clean.ndim == 2:
                    clean = np.mean(clean, axis=1)
                if noisy.ndim == 2:
                    noisy = np.mean(noisy, axis=1)
            n = int(min(clean.shape[0], noisy.shape[0]))
            clean = np.clip(clean[:n], -1.0, 1.0)
            noisy = np.clip(noisy[:n], -1.0, 1.0)
            return str(fileid), clean, noisy

        for i, (idx_a, idx_b) in enumerate(take):
            fileid_a, clean_a, noisy_a = _load_pair(int(idx_a))
            fileid_b, clean_b, noisy_b = _load_pair(int(idx_b))

            enh_a = enhance_wav_overlap_add(
                model,
                noisy_a,
                device=device,
                sr=sr,
                core_sec=2.0,
                context_sec=0.3,
                use_model_phase=bool(use_model_phase),
                peak_norm=bool(peak_norm),
            )[: int(noisy_a.shape[0])]
            enh_b = enhance_wav_overlap_add(
                model,
                noisy_b,
                device=device,
                sr=sr,
                core_sec=2.0,
                context_sec=0.3,
                use_model_phase=bool(use_model_phase),
                peak_norm=bool(peak_norm),
            )[: int(noisy_b.shape[0])]

            noisy = np.concatenate([noisy_a, noisy_b], axis=0)
            clean = np.concatenate([clean_a, clean_b], axis=0)
            enh = np.concatenate([enh_a, enh_b], axis=0)

            noisy = np.clip(noisy, -1.0, 1.0)
            clean = np.clip(clean, -1.0, 1.0)
            enh = np.clip(enh, -1.0, 1.0)

            tag = f"fileid_{fileid_a}_fileid_{fileid_b}"
            sf.write(os.path.join(out_dir, f"{i:02d}_{tag}_noisy_full.wav"), noisy, sr, subtype="PCM_16")
            sf.write(os.path.join(out_dir, f"{i:02d}_{tag}_clean_full.wav"), clean, sr, subtype="PCM_16")
            sf.write(os.path.join(out_dir, f"{i:02d}_{tag}_enhanced_full.wav"), enh, sr, subtype="PCM_16")
    finally:
        if model_was_training:
            model.train()


class WarmupLr:
    def __init__(self, optimizer: torch.optim.Optimizer, base_lr: float, warmup_steps: int):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_steps = max(1, warmup_steps)
        self.step_num = 0

    def step(self):
        self.step_num += 1
        scale = min(1.0, self.step_num / float(self.warmup_steps))
        lr = self.base_lr * scale
        for g in self.optimizer.param_groups:
            g["lr"] = lr


def _save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _to_jsonable(x: Any) -> Any:
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    return str(x)


def _dump_args_json(path: str, args: argparse.Namespace):
    d = {k: _to_jsonable(v) for k, v in vars(args).items()}
    _save_json(path, d)


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    warmup: WarmupLr,
    epoch: int,
    best_val: Optional[float],
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "warmup_step": warmup.step_num,
            "best_val": best_val,
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    warmup: WarmupLr,
    device: torch.device,
):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)

    bad = False
    try:
        for p in model.parameters():
            if not torch.isfinite(p).all():
                bad = True
                break
    except Exception:
        bad = False
    if bool(bad):
        raise RuntimeError(
            f"Checkpoint has NaN/Inf weights: {path}. "
            f"This run is corrupted; please delete the checkpoint or re-run with --no-resume."
        )

    optimizer.load_state_dict(ckpt["optimizer"])
    try:
        scaler.load_state_dict(ckpt.get("scaler", {}))
    except Exception:
        pass
    warmup.step_num = int(ckpt.get("warmup_step", 0))
    start_epoch = int(ckpt.get("epoch", 0)) + 1
    best_val = ckpt.get("best_val", None)
    return start_epoch, best_val


@torch.no_grad()
def evaluate_context_ola(
    model,
    dataset,
    indices: List[int],
    device,
    sr: int,
    max_utts: int,
    core_sec: float,
    context_sec: float,
    use_model_phase: bool,
    peak_norm: bool = False,
):
    model.eval()
    if not indices:
        return {"sisdr_noisy": None, "sisdr_enh": None, "sisdr_improve": None, "num_utts": 0}

    use_n = int(max(1, max_utts)) if int(max_utts) > 0 else len(indices)
    pick = indices[:use_n]

    sisdr_noisy_list = []
    sisdr_enh_list = []
    bad = 0

    pbar = tqdm(pick, desc="val_context", leave=False)
    for idx in pbar:
        item = dataset[int(idx)]
        if isinstance(item, dict):
            noisy_t = item["noisy_wav"]
            clean_t = item["clean_wav"]
            n = int(item["lengths"].item())
        else:
            noisy_t = getattr(item, "noisy_wav")
            clean_t = getattr(item, "clean_wav")
            n = int(getattr(item, "length", 0))

        noisy = noisy_t.detach().cpu().numpy()
        clean = clean_t.detach().cpu().numpy()
        if n <= 0:
            continue
        noisy = noisy[:n]
        clean = clean[:n]

        enh = enhance_wav_overlap_add(
            model=model,
            wav_1d=noisy,
            device=device,
            sr=sr,
            core_sec=float(core_sec),
            context_sec=float(context_sec),
            use_model_phase=bool(use_model_phase),
        )
        if enh.shape[0] != clean.shape[0]:
            m = min(int(enh.shape[0]), int(clean.shape[0]))
            enh = enh[:m]
            clean = clean[:m]
            noisy = noisy[:m]

        s_noisy = float(si_sdr_db(clean, noisy))
        s_enh = float(si_sdr_db(clean, enh))
        if (not np.isfinite(s_noisy)) or (not np.isfinite(s_enh)):
            bad += 1
            continue
        sisdr_noisy_list.append(s_noisy)
        sisdr_enh_list.append(s_enh)

        try:
            pbar.set_postfix({"utt": len(sisdr_enh_list)})
        except Exception:
            pass

    sisdr_noisy = float(np.mean(sisdr_noisy_list)) if sisdr_noisy_list else None
    sisdr_enh = float(np.mean(sisdr_enh_list)) if sisdr_enh_list else None
    return {
        "sisdr_noisy": sisdr_noisy,
        "sisdr_enh": sisdr_enh,
        "sisdr_improve": (sisdr_enh - sisdr_noisy) if (sisdr_enh is not None and sisdr_noisy is not None) else None,
        "num_utts": int(len(sisdr_enh_list)),
        "num_bad_utts": int(bad),
    }


@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    sr: int = 16000,
    compute_stoi: bool = True,
    compute_pesq: bool = True,
    max_batches: int = 0,
    max_utts: int = 0,
    max_sec: float = 0.0,
    use_model_phase: bool = True,
    peak_norm: bool = False,
    noisy_baseline: Optional[Dict[str, Dict[str, Any]]] = None,
):
    model.eval()
    sisdr_noisy_list = []
    sisdr_enh_list = []

    sisdr_bins = {
        "lt0": [],
        "0_5": [],
        "ge5": [],
    }

    stoi_noisy_list = []
    stoi_enh_list = []

    pesq_noisy_list = []
    pesq_enh_list = []

    utt_done = 0
    bad = 0

    pbar = tqdm(loader, desc="eval", leave=False)
    for b_idx, batch in enumerate(pbar, start=1):
        if int(max_batches) > 0 and b_idx > int(max_batches):
            break
        noisy_wav = batch["noisy_wav"].to(device)
        clean_wav = batch["clean_wav"].to(device)
        lengths = batch["lengths"].to(device)

        if float(max_sec) > 0.0:
            cap_len = int(round(float(max_sec) * int(sr)))
            if cap_len > 0:
                lengths = torch.clamp(lengths, max=int(cap_len))
                t_max = int(lengths.max().item()) if lengths.numel() > 0 else 0
                if t_max > 0:
                    noisy_wav = noisy_wav[:, :t_max]
                    clean_wav = clean_wav[:, :t_max]

        denom = torch.sum(noisy_wav**2.0, dim=1)
        denom = torch.clamp(denom, min=1e-8)
        nf = torch.sqrt(lengths.to(noisy_wav.dtype) / denom).unsqueeze(1)
        nf = torch.clamp(nf, max=100.0)
        noisy_in = noisy_wav * nf
        clean_in = clean_wav * nf
        noisy_mag, noisy_pha = _stft(noisy_in)
        clean_mag, clean_pha = _stft(clean_in)

        n_frames = noisy_mag.shape[-1]
        frame_lengths = torch.clamp((lengths // 100) + 1, min=1, max=n_frames)
        mask = torch.arange(n_frames, device=device).unsqueeze(0) < frame_lengths.unsqueeze(1)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            amp_g, pha_g = model(noisy_mag, noisy_pha, mask=mask)

        bsz = noisy_wav.shape[0]
        for i in range(bsz):
            n = int(lengths[i].item())
            if n <= 0:
                continue

            utt_done += 1
            if int(max_utts) > 0 and utt_done > int(max_utts):
                break

            clean = clean_wav[i, :n].detach().cpu().numpy()
            noisy = noisy_wav[i, :n].detach().cpu().numpy()
            fileid = None
            try:
                if isinstance(batch.get("fileid"), (list, tuple)):
                    fileid = str(batch.get("fileid")[i])
            except Exception:
                fileid = None

            pha_use = pha_g[i : i + 1] if bool(use_model_phase) else noisy_pha[i : i + 1]
            est_t = (_istft(amp_g[i : i + 1], pha_use, length=n) / nf[i : i + 1]).squeeze(0)
            est = est_t.detach().cpu().numpy()
            if not np.all(np.isfinite(est)):
                est = np.nan_to_num(est, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

            sisdr_enh = float(si_sdr_db(clean, est))
            if noisy_baseline is not None and fileid is not None:
                b = noisy_baseline.get(fileid)
            else:
                b = None
            if isinstance(b, dict) and b.get("sisdr_noisy") is not None:
                sisdr_noisy = float(b.get("sisdr_noisy"))
            else:
                sisdr_noisy = float(si_sdr_db(clean, noisy))
            if (not np.isfinite(sisdr_enh)) or (not np.isfinite(sisdr_noisy)):
                bad += 1
                continue
            sisdr_noisy_list.append(sisdr_noisy)
            sisdr_enh_list.append(sisdr_enh)

            imp = float(sisdr_enh - sisdr_noisy)
            if sisdr_noisy < 0.0:
                sisdr_bins["lt0"].append(imp)
            elif sisdr_noisy < 5.0:
                sisdr_bins["0_5"].append(imp)
            else:
                sisdr_bins["ge5"].append(imp)

            if bool(compute_stoi):
                if isinstance(b, dict) and b.get("stoi_noisy") is not None:
                    s_noisy = b.get("stoi_noisy")
                else:
                    s_noisy = try_stoi(clean, noisy, sr)
                if s_noisy is not None:
                    stoi_noisy_list.append(s_noisy)
                s_enh = try_stoi(clean, est, sr)
                if s_enh is not None:
                    stoi_enh_list.append(s_enh)

            if bool(compute_pesq):
                if isinstance(b, dict) and b.get("pesq_noisy") is not None:
                    p_noisy = b.get("pesq_noisy")
                else:
                    p_noisy = try_pesq(clean, noisy, sr)
                if p_noisy is not None:
                    pesq_noisy_list.append(p_noisy)
                p_enh = try_pesq(clean, est, sr)
                if p_enh is not None:
                    pesq_enh_list.append(p_enh)

            if (utt_done % 8) == 0:
                try:
                    pbar.set_postfix({"utt": int(utt_done)})
                except Exception:
                    pass

        if int(max_utts) > 0 and utt_done > int(max_utts):
            break

        try:
            pbar.set_postfix({"utt": int(utt_done)})
        except Exception:
            pass

    sisdr_noisy = float(np.mean(sisdr_noisy_list)) if sisdr_noisy_list else None
    sisdr_enh = float(np.mean(sisdr_enh_list)) if sisdr_enh_list else None

    stoi_noisy = float(np.mean(stoi_noisy_list)) if stoi_noisy_list else None
    stoi_enh = float(np.mean(stoi_enh_list)) if stoi_enh_list else None

    pesq_noisy = float(np.mean(pesq_noisy_list)) if pesq_noisy_list else None
    pesq_enh = float(np.mean(pesq_enh_list)) if pesq_enh_list else None

    def _bin_stats(v):
        if not v:
            return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "p25": None, "p50": None, "p75": None}
        a = np.asarray(v, dtype=np.float64)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {"n": 0, "mean": None, "std": None, "min": None, "max": None, "p25": None, "p50": None, "p75": None}
        return {
            "n": int(a.size),
            "mean": float(np.mean(a)),
            "std": float(np.std(a)),
            "min": float(np.min(a)),
            "max": float(np.max(a)),
            "p25": float(np.percentile(a, 25)),
            "p50": float(np.percentile(a, 50)),
            "p75": float(np.percentile(a, 75)),
        }

    out = {
        "sisdr_noisy": sisdr_noisy,
        "sisdr_enh": sisdr_enh,
        "sisdr_improve": (sisdr_enh - sisdr_noisy) if (sisdr_enh is not None and sisdr_noisy is not None) else None,
        "sisdr_improve_by_noisy_sisdr": {
            "lt0": _bin_stats(sisdr_bins["lt0"]),
            "0_5": _bin_stats(sisdr_bins["0_5"]),
            "ge5": _bin_stats(sisdr_bins["ge5"]),
        },
        "stoi_noisy": stoi_noisy,
        "stoi_enh": stoi_enh,
        "stoi_improve": (stoi_enh - stoi_noisy) if (stoi_enh is not None and stoi_noisy is not None) else None,
        "pesq_noisy": pesq_noisy,
        "pesq_enh": pesq_enh,
        "pesq_improve": (pesq_enh - pesq_noisy) if (pesq_enh is not None and pesq_noisy is not None) else None,
        "num_bad_utts": int(bad),
    }
    return out


@torch.no_grad()
def _cache_ready(cache_dir: str) -> bool:
    c = os.path.join(cache_dir, "clean")
    n = os.path.join(cache_dir, "noisy")
    if not os.path.isdir(c) or not os.path.isdir(n):
        return False
    try:
        c_files = [f for f in os.listdir(c) if f.lower().endswith(".npy")]
        n_files = [f for f in os.listdir(n) if f.lower().endswith(".npy")]
    except Exception:
        return False
    return len(c_files) > 0 and len(n_files) > 0


def ensure_cache(root: str, cache_dir: str, sr: int = 16000):
    if _cache_ready(cache_dir):
        return

    print(
        f"[WARN] Cache not found or incomplete: {cache_dir}. "
        "Falling back to reading wav files directly."
    )
    return


def _try_load_noisy_metrics(cache_dir: str) -> Optional[Dict[str, Dict[str, Any]]]:
    p = os.path.join(cache_dir, "noisy_metrics.json")
    if not os.path.exists(p):
        return None
    try:
        obj = json.load(open(p, "r", encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    m = obj.get("metrics")
    if not isinstance(m, dict):
        return None
    return m


def _effective_steps_per_epoch(steps_per_epoch: int) -> Optional[int]:
    if steps_per_epoch is None:
        return None
    try:
        v = int(steps_per_epoch)
    except Exception:
        return None
    return v if v > 0 else None


def _spk_embed_from_mag(mag_bft: torch.Tensor, mask_bt: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mag_bft.dim() != 3:
        raise ValueError(f"Expected mag as [B,F,T], got {tuple(mag_bft.shape)}")
    x = torch.log(torch.clamp(mag_bft, min=1e-6))
    if mask_bt is not None:
        m = mask_bt.unsqueeze(1).to(dtype=x.dtype, device=x.device)
        x = x * m
        denom = torch.clamp(m.sum(dim=2), min=1.0)
        emb = x.sum(dim=2) / denom
    else:
        emb = x.mean(dim=2)
    emb = emb - emb.mean(dim=1, keepdim=True)
    emb = F.normalize(emb, p=2.0, dim=1)
    return emb


def _spk_loss(enh_mag: torch.Tensor, clean_mag: torch.Tensor, mask_bt: Optional[torch.Tensor], loss_type: str, temp: float) -> torch.Tensor:
    e_enh = _spk_embed_from_mag(enh_mag, mask_bt)
    e_clean = _spk_embed_from_mag(clean_mag, mask_bt)
    lt = str(loss_type or "").strip().lower()
    if lt == "cosine":
        return (1.0 - torch.sum(e_enh * e_clean, dim=1)).mean()
    if lt == "infonce":
        t = float(temp) if float(temp) > 0 else 0.07
        logits = (e_enh @ e_clean.t()) / t
        labels = torch.arange(int(logits.shape[0]), device=logits.device)
        return F.cross_entropy(logits, labels)
    raise ValueError(f"Unknown spk_loss_type: {loss_type}")


def _fmt_float(v: Any, nd: int = 4) -> str:
    try:
        if v is None:
            return "-"
        fv = float(v)
        if not np.isfinite(fv):
            return "-"
        return f"{fv:.{int(nd)}f}"
    except Exception:
        return "-"


def _write_metrics_report_md(path: str, title: str, metrics: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")

    lines.append("## Overall")
    lines.append("")
    lines.append("| Metric | Noisy | Enhanced | Improve |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        "| SI-SDR | "
        + _fmt_float(metrics.get("sisdr_noisy"))
        + " | "
        + _fmt_float(metrics.get("sisdr_enh"))
        + " | "
        + _fmt_float(metrics.get("sisdr_improve"))
        + " |"
    )
    lines.append(
        "| STOI | "
        + _fmt_float(metrics.get("stoi_noisy"))
        + " | "
        + _fmt_float(metrics.get("stoi_enh"))
        + " | "
        + _fmt_float(metrics.get("stoi_improve"))
        + " |"
    )
    lines.append(
        "| PESQ | "
        + _fmt_float(metrics.get("pesq_noisy"))
        + " | "
        + _fmt_float(metrics.get("pesq_enh"))
        + " | "
        + _fmt_float(metrics.get("pesq_improve"))
        + " |"
    )
    lines.append("")

    bins = metrics.get("sisdr_improve_by_noisy_sisdr")
    if isinstance(bins, dict):
        lines.append("## SI-SDR Improve by Noisy SI-SDR Bins")
        lines.append("")
        lines.append("| Noisy SI-SDR bin | n | mean improve | std | min | p50 | max |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")

        def _row(bin_name: str, label: str) -> str:
            b = bins.get(bin_name)
            if not isinstance(b, dict):
                return f"| {label} | 0 | - | - | - | - | - |"
            return (
                f"| {label} | {int(b.get('n', 0) or 0)} | {_fmt_float(b.get('mean'))} | {_fmt_float(b.get('std'))} | "
                f"{_fmt_float(b.get('min'))} | {_fmt_float(b.get('p50'))} | {_fmt_float(b.get('max'))} |"
            )

        lines.append(_row("lt0", "< 0"))
        lines.append(_row("0_5", "[0, 5)"))
        lines.append(_row("ge5", ">= 5"))
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def _write_val_summary_md(run_dir: str):
    rows: List[Tuple[int, Dict[str, Any]]] = []
    try:
        for name in os.listdir(run_dir):
            if not (isinstance(name, str) and name.startswith("epoch_")):
                continue
            try:
                ep = int(name.split("_", 1)[1])
            except Exception:
                continue
            p = os.path.join(run_dir, name, "val_metrics.json")
            if not os.path.exists(p):
                continue
            try:
                m = json.load(open(p, "r", encoding="utf-8"))
            except Exception:
                continue
            if isinstance(m, dict):
                rows.append((ep, m))
    except Exception:
        rows = []

    rows.sort(key=lambda x: x[0])

    out_path = os.path.join(run_dir, "val_summary.md")
    lines: List[str] = []
    lines.append("# VAL Summary (Across Epochs)")
    lines.append("")
    lines.append("| epoch | sisdr_improve | <0 mean | [0,5) mean | >=5 mean |")
    lines.append("|---:|---:|---:|---:|---:|")

    for ep, m in rows:
        bins = m.get("sisdr_improve_by_noisy_sisdr") if isinstance(m, dict) else None
        lt0 = (bins.get("lt0") if isinstance(bins, dict) else None) or {}
        z05 = (bins.get("0_5") if isinstance(bins, dict) else None) or {}
        ge5 = (bins.get("ge5") if isinstance(bins, dict) else None) or {}
        lines.append(
            "| "
            + str(int(ep))
            + " | "
            + _fmt_float(m.get("sisdr_improve"))
            + " | "
            + _fmt_float(lt0.get("mean"))
            + " | "
            + _fmt_float(z05.get("mean"))
            + " | "
            + _fmt_float(ge5.get("mean"))
            + " |"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def build_argparser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", default=DEFAULT_TRAIN_ROOT)
    parser.add_argument("--val-root", default=DEFAULT_VAL_ROOT)
    parser.add_argument("--test-root", default=DEFAULT_TEST_ROOT)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME, help="Optional run folder name under out-dir")
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Disable resume (resume is on by default)",
    )
    parser.set_defaults(resume=DEFAULT_RESUME)

    parser.add_argument(
        "--resume-start-epoch",
        type=int,
        default=DEFAULT_RESUME_START_EPOCH,
        help="Override start epoch after resuming (useful if you want to rerun a specific epoch)",
    )
    parser.add_argument(
        "--resume-epoch-offset",
        type=int,
        default=DEFAULT_RESUME_EPOCH_OFFSET,
        help="Add an offset to start epoch after resuming (e.g., -1 to rerun the current epoch)",
    )

    parser.add_argument("--train-cache-dir", default=DEFAULT_TRAIN_CACHE_DIR, help="Optional cache dir for training_set")
    parser.add_argument("--val-cache-dir", default=DEFAULT_VAL_CACHE_DIR, help="Optional cache dir for validation_set")
    parser.add_argument("--test-cache-dir", default=DEFAULT_TEST_CACHE_DIR, help="Optional cache dir for testing_set")

    parser.add_argument(
        "--no-init-from-pretrained",
        dest="init_from_pretrained",
        action="store_false",
        help="Disable loading official pretrained weights as initialization",
    )
    parser.set_defaults(init_from_pretrained=DEFAULT_INIT_FROM_PRETRAINED)
    parser.add_argument(
        "--pretrained-ckpt",
        type=str,
        default=DEFAULT_PRETRAINED_CKPT,
        help="Path to pretrained checkpoint/state_dict for initialization",
    )

    parser.add_argument(
        "--model-backbone",
        type=str,
        default=DEFAULT_MODEL_BACKBONE,
        choices=["auto", "zipenhancer_like", "official_zipenhancer"],
        help="Model backbone. 'official_zipenhancer' uses ModelScope ZipEnhancer (fully compatible with official pytorch_model.bin).",
    )

    parser.add_argument(
        "--zipenhancer-like-config",
        type=str,
        default=DEFAULT_ZIPENHANCER_LIKE_CONFIG_JSON,
        help="JSON config for ZipEnhancerLike backbone (dense_channel/num_tsconformers/...)",
    )

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WARMUP_STEPS)
    parser.add_argument("--wav-l1-weight", type=float, default=DEFAULT_WAV_L1_WEIGHT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--prefetch-factor", type=int, default=DEFAULT_PREFETCH_FACTOR)

    parser.add_argument("--min-sec", type=float, default=DEFAULT_MIN_SEC, help="Random crop min seconds")
    parser.add_argument("--max-sec", type=float, default=DEFAULT_MAX_SEC, help="Random crop max seconds")

    parser.add_argument("--stage", type=str, default="standard", choices=["standard", "failure_aware"])
    parser.add_argument("--train-metadata-csv", type=str, default="")
    parser.add_argument("--failure-groups-json", type=str, default="")
    parser.add_argument("--failure-ratio", type=float, default=0.5)
    parser.add_argument("--init-ckpt", type=str, default="")

    parser.add_argument("--sr", type=int, default=DEFAULT_SR)

    parser.add_argument(
        "--no-pin-memory",
        dest="pin_memory",
        action="store_false",
        help="Disable pin_memory (pin_memory is on by default)",
    )
    parser.set_defaults(pin_memory=DEFAULT_PIN_MEMORY)

    parser.add_argument(
        "--no-amp",
        dest="amp",
        action="store_false",
        help="Disable AMP (AMP is on by default)",
    )
    parser.set_defaults(amp=DEFAULT_AMP)

    parser.add_argument("--lambda-phase", type=float, default=DEFAULT_LAMBDA_PHASE)
    parser.add_argument(
        "--lambda-sisdr",
        type=float,
        default=DEFAULT_LAMBDA_SISDR,
        help="SI-SDR auxiliary loss weight (set small e.g. 0.2~0.3 to keep frequency-domain losses dominant)",
    )

    parser.add_argument(
        "--spk-loss-weight",
        type=float,
        default=DEFAULT_SPK_LOSS_WEIGHT,
        help="Speaker-preserving auxiliary loss weight (no enrollment; uses long-term log-mag embedding)",
    )
    parser.add_argument(
        "--spk-loss-type",
        type=str,
        default=DEFAULT_SPK_LOSS_TYPE,
        choices=["cosine", "infonce"],
        help="Speaker loss type: cosine or InfoNCE (batch negatives)",
    )
    parser.add_argument(
        "--spk-loss-temp",
        type=float,
        default=DEFAULT_SPK_LOSS_TEMP,
        help="InfoNCE temperature for speaker loss (only used when spk-loss-type=infonce)",
    )
    parser.add_argument(
        "--no-sisdr-zero-mean",
        dest="sisdr_zero_mean",
        action="store_false",
        help="Disable zero-mean preprocessing for SI-SDR loss",
    )
    parser.set_defaults(sisdr_zero_mean=DEFAULT_SISDR_ZERO_MEAN)
    parser.add_argument("--max-grad-norm", type=float, default=DEFAULT_MAX_GRAD_NORM)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE, help="Early stopping patience (epochs)")

    parser.add_argument(
        "--peak-norm",
        dest="peak_norm",
        action="store_true",
        help="Apply peak normalization (audio_norm). Default off to match model_online/test pipeline.",
    )
    parser.set_defaults(peak_norm=DEFAULT_PEAK_NORM)

    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY, help="Run validation every N epochs")

    parser.add_argument(
        "--eval-stoi-every",
        type=int,
        default=DEFAULT_EVAL_STOI_EVERY,
        help="Compute STOI only every N epochs during validation (0 means: compute whenever evaluation runs and --eval-stoi is enabled)",
    )
    parser.add_argument(
        "--eval-pesq-every",
        type=int,
        default=DEFAULT_EVAL_PESQ_EVERY,
        help="Compute PESQ only every N epochs during validation (0 means: compute whenever evaluation runs and --eval-pesq is enabled)",
    )

    parser.add_argument(
        "--eval-stoi",
        dest="eval_stoi",
        action="store_true",
        help="Enable STOI computation in evaluation",
    )
    parser.add_argument(
        "--no-eval-stoi",
        dest="eval_stoi",
        action="store_false",
        help="Disable STOI computation in evaluation",
    )
    parser.set_defaults(eval_stoi=DEFAULT_EVAL_STOI)
    parser.add_argument(
        "--eval-pesq",
        dest="eval_pesq",
        action="store_true",
        help="Enable PESQ computation in evaluation",
    )
    parser.add_argument(
        "--no-eval-pesq",
        dest="eval_pesq",
        action="store_false",
        help="Disable PESQ computation in evaluation",
    )
    parser.set_defaults(eval_pesq=DEFAULT_EVAL_PESQ)
    parser.add_argument(
        "--eval-max-batches",
        type=int,
        default=DEFAULT_EVAL_MAX_BATCHES,
        help="Evaluate at most N batches (0 means full validation set)",
    )
    parser.add_argument(
        "--eval-max-utts",
        type=int,
        default=DEFAULT_EVAL_MAX_UTTS,
        help="Evaluate at most N utterances (0 means full validation set)",
    )

    parser.add_argument(
        "--test-max-utts",
        type=int,
        default=DEFAULT_TEST_MAX_UTTS,
        help="Evaluate at most N utterances for TEST (0 means full test set)",
    )

    parser.add_argument(
        "--context-eval-every",
        dest="context_eval_every",
        type=int,
        default=DEFAULT_CONTEXT_EVAL_EVERY,
        help="Run full-utterance OLA context evaluation on a small VAL subset every N epochs (0 disables)",
    )
    parser.add_argument(
        "--context-eval-max-utts",
        dest="context_eval_max_utts",
        type=int,
        default=DEFAULT_CONTEXT_EVAL_MAX_UTTS,
        help="How many VAL utterances to use for context eval (0 means all, not recommended)",
    )
    parser.add_argument(
        "--context-eval-core-sec",
        dest="context_eval_core_sec",
        type=float,
        default=DEFAULT_CONTEXT_EVAL_CORE_SEC,
    )
    parser.add_argument(
        "--context-eval-context-sec",
        dest="context_eval_context_sec",
        type=float,
        default=DEFAULT_CONTEXT_EVAL_CONTEXT_SEC,
    )
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=DEFAULT_STEPS_PER_EPOCH,
        help="Max training steps per epoch (0 means full epoch)",
    )

    parser.add_argument(
        "--no-tf32",
        dest="tf32",
        action="store_false",
        help="Disable TF32 (TF32 is on by default)",
    )
    parser.set_defaults(tf32=DEFAULT_TF32)

    parser.add_argument(
        "--no-flash-sdp",
        dest="flash_sdp",
        action="store_false",
        help="Disable Flash SDP (Flash SDP is on by default)",
    )
    parser.set_defaults(flash_sdp=DEFAULT_FLASH_SDP)

    parser.add_argument(
        "--no-compile",
        dest="compile",
        action="store_false",
        help="Disable torch.compile (compile is on by default)",
    )
    parser.set_defaults(compile=DEFAULT_COMPILE)

    parser.add_argument(
        "--no-export-samples",
        dest="export_samples",
        action="store_false",
        help="Disable per-epoch audio sample export",
    )
    parser.set_defaults(export_samples=DEFAULT_EXPORT_SAMPLES)
    parser.add_argument("--export-samples-every", type=int, default=DEFAULT_EXPORT_SAMPLES_EVERY)
    parser.add_argument("--export-samples-num", type=int, default=DEFAULT_EXPORT_SAMPLES_NUM)

    parser.add_argument(
        "--no-auto-extend-epochs-on-resume",
        dest="auto_extend_epochs_on_resume",
        action="store_false",
        help="Disable auto extension of total epochs when resuming past configured epochs",
    )
    parser.set_defaults(auto_extend_epochs_on_resume=DEFAULT_AUTO_EXTEND_EPOCHS_ON_RESUME)
    parser.add_argument("--resume-extra-epochs", type=int, default=DEFAULT_RESUME_EXTRA_EPOCHS)

    args = parser.parse_args()

    # Reduce CUDA memory fragmentation on Windows; helps avoid large contiguous alloc failures.
    # Only set if user has not set it explicitly.
    if torch.cuda.is_available():
        if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    use_model_phase = float(getattr(args, "lambda_phase", 0.0)) > 0.0
    peak_norm = bool(getattr(args, "peak_norm", False))

    def _batch_norm_factor(wav_bt: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # wav_bt: [B,T], lengths: [B]
        t_max = int(wav_bt.shape[1])
        idx = torch.arange(t_max, device=wav_bt.device).unsqueeze(0)
        m = (idx < lengths.unsqueeze(1)).to(wav_bt.dtype)
        denom = torch.sum((wav_bt**2.0) * m, dim=1)
        denom = torch.clamp(denom, min=1e-12)
        # match official norm_factor = sqrt(T / sum(x^2)) for each utterance
        nf = torch.sqrt(lengths.to(wav_bt.dtype) / denom)
        return nf

    ensure_cache(args.train_root, args.train_cache_dir, sr=args.sr)
    if getattr(args, "val_root", None):
        ensure_cache(args.val_root, args.val_cache_dir, sr=args.sr)
    ensure_cache(args.test_root, args.test_cache_dir, sr=args.sr)

    set_torch_threads(args.threads)
    set_gpu_perf_flags()
    set_gpu_math_flags(args.tf32, args.flash_sdp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Using CUDA: {name} (VRAM≈{mem_gb:.1f} GB)")

        # Auto safe defaults for the official ModelScope ZipEnhancer on 8GB GPUs.
        # It is much more memory-hungry than ZipEnhancerLike (attention costs scale fast with T).
        wants_official = str(getattr(args, "model_backbone", "auto") or "auto") in [
            "auto",
            "official_zipenhancer",
        ] and bool(getattr(args, "init_from_pretrained", True)) and bool(getattr(args, "pretrained_ckpt", "")) and os.path.exists(
            str(getattr(args, "pretrained_ckpt", ""))
        )

        if bool(wants_official) and float(mem_gb) <= 8.6:
            old_bs = int(getattr(args, "batch_size", 1) or 1)
            old_min = float(getattr(args, "min_sec", 0.0) or 0.0)
            old_max = float(getattr(args, "max_sec", 0.0) or 0.0)

            new_bs = min(old_bs, 1)
            new_max = min(old_max, 2.0) if old_max > 0 else old_max
            new_min = min(old_min, new_max) if new_max > 0 else old_min

            if new_bs != old_bs:
                # Keep effective batch roughly the same by increasing grad_accum.
                ga = int(getattr(args, "grad_accum", 1) or 1)
                ga = max(1, ga * old_bs)
                args.grad_accum = ga
                args.batch_size = new_bs

            if (new_min != old_min) or (new_max != old_max):
                args.min_sec = new_min
                args.max_sec = new_max

            if (new_bs != old_bs) or (new_min != old_min) or (new_max != old_max):
                print(
                    f"Auto-tune for 8GB GPU + official ZipEnhancer: batch_size {old_bs}->{args.batch_size}, "
                    f"min_sec {old_min}->{args.min_sec}, max_sec {old_max}->{args.max_sec}, grad_accum={args.grad_accum}"
                )
    else:
        print("Using CPU")

    cfg_path = str(getattr(args, "zipenhancer_like_config", "") or "").strip()
    if not cfg_path:
        raise ValueError("Missing --zipenhancer-like-config")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"ZipEnhancerLike config file not found: {cfg_path}")
    cfg = load_zipenhancer_like_cfg(cfg_path)

    os.makedirs(args.out_dir, exist_ok=True)

    last_run_txt = os.path.join(args.out_dir, "last_run.txt")
    run_name = args.run_name
    if run_name is None:
        if args.resume and os.path.exists(last_run_txt):
            try:
                with open(last_run_txt, "r", encoding="utf-8") as f:
                    run_name = f.read().strip()
            except Exception:
                run_name = None

    if run_name is None:
        run_name = f"e{args.epochs}_{time.strftime('%Y%m%d_%H%M%S')}"

    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    args.run_name = run_name
    _dump_args_json(os.path.join(run_dir, "args.json"), args)

    log_path = os.path.join(run_dir, "train.log")
    _log_f = open(log_path, "a", encoding="utf-8", buffering=1)
    sys.stdout = _TeeStd(sys.stdout, _log_f)
    sys.stderr = _TeeStd(sys.stderr, _log_f)
    with open(last_run_txt, "w", encoding="utf-8") as f:
        f.write(run_name)

    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_last = os.path.join(ckpt_dir, "last.pt")
    ckpt_best = os.path.join(ckpt_dir, "best.pt")

    _save_json(
        os.path.join(run_dir, "configuration.json"),
        {
            "framework": "pytorch",
            "task": "acoustic-noise-suppression",
            "model": {
                "dense_channel": cfg.dense_channel,
                "num_tsconformers": cfg.num_tsconformers,
                "former_conf": {
                    "num_encoder_layers": cfg.num_encoder_layers,
                    "downsampling_factor": cfg.downsampling_factor,
                    "f_downsampling_factor": cfg.f_downsampling_factor,
                    "num_heads": cfg.num_heads,
                    "feedforward_dim": [cfg.feedforward_dim] * cfg.num_tsconformers,
                    "cnn_module_kernel": cfg.cnn_module_kernel,
                    "causal": False,
                    "batch_first": True,
                    "warmup_batches": float(args.warmup_steps),
                },
            },
        },
    )

    val_root = str(getattr(args, "val_root", "") or "").strip()
    if not bool(val_root):
        raise ValueError("Validation set is required: please provide --val-root pointing to dataset/validation_set (val_ratio split is disabled).")

    train_ds = DnsMagPhaDataset(
        args.train_root,
        split="train",
        seed=args.seed,
        cache_dir=args.train_cache_dir,
        min_sec=args.min_sec,
        max_sec=args.max_sec,
    )
    val_ds = DnsMagPhaDataset(
        val_root,
        split="val",
        seed=args.seed + 1,
        cache_dir=args.val_cache_dir,
        min_sec=0.0,
        max_sec=0.0,
    )
    val_ds_full = DnsMagPhaDataset(
        val_root,
        split="val_full",
        seed=args.seed + 111,
        cache_dir=args.val_cache_dir,
        min_sec=0.0,
        max_sec=0.0,
    )
    val_idx = list(range(len(val_ds_full)))
    try:
        random.Random(int(args.seed)).shuffle(val_idx)
    except Exception:
        pass

    test_ds = DnsMagPhaDataset(
        args.test_root,
        split="test",
        seed=args.seed + 2,
        cache_dir=args.test_cache_dir,
        min_sec=0.0,
        max_sec=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_dns,
        drop_last=True,
        pin_memory=args.pin_memory and (device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    if str(getattr(args, "stage", "standard") or "standard") == "failure_aware":
        meta_csv = str(getattr(args, "train_metadata_csv", "") or "").strip()
        fg_json = str(getattr(args, "failure_groups_json", "") or "").strip()
        if not meta_csv:
            raise ValueError("--train-metadata-csv is required for --stage failure_aware")
        if not fg_json:
            raise ValueError("--failure-groups-json is required for --stage failure_aware")
        sampler = _build_failure_aware_sampler(train_ds, meta_csv, fg_json, float(getattr(args, "failure_ratio", 0.5)))
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=sampler,
            num_workers=args.num_workers,
            collate_fn=collate_dns,
            drop_last=True,
            pin_memory=args.pin_memory and (device.type == "cuda"),
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_dns,
        pin_memory=args.pin_memory and (device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_dns,
        pin_memory=args.pin_memory and (device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    model_backbone = str(getattr(args, "model_backbone", "auto") or "auto")
    if model_backbone == "auto":
        # If official pretrained ckpt exists and modelscope is available, use official backbone.
        if bool(args.init_from_pretrained) and args.pretrained_ckpt and os.path.exists(args.pretrained_ckpt):
            try:
                model = _try_build_official_zipenhancer_from_modelscope(args.pretrained_ckpt).to(device)
                model_backbone = "official_zipenhancer"
                print("Using official ModelScope ZipEnhancer backbone (auto)")
            except Exception as e:
                model = ZipEnhancerLike(cfg).to(device)
                model_backbone = "zipenhancer_like"
                print(f"Official ZipEnhancer backbone unavailable, fallback to ZipEnhancerLike. Error: {e}")
        else:
            model = ZipEnhancerLike(cfg).to(device)
            model_backbone = "zipenhancer_like"
    elif model_backbone == "official_zipenhancer":
        model = _try_build_official_zipenhancer_from_modelscope(args.pretrained_ckpt).to(device)
        print("Using official ModelScope ZipEnhancer backbone")
    else:
        model = ZipEnhancerLike(cfg).to(device)
        print("Using ZipEnhancerLike backbone")

    if bool(args.init_from_pretrained):
        try:
            ok = load_pretrained_init(model, args.pretrained_ckpt)
            if not ok:
                print(f"Pretrained init failed (checkpoint not found or unreadable): {args.pretrained_ckpt}")
        except Exception as e:
            print(f"Pretrained init failed: {e}")

    init_ckpt = str(getattr(args, "init_ckpt", "") or "").strip()
    if str(getattr(args, "stage", "standard") or "standard") == "failure_aware" and not init_ckpt:
        raise ValueError("--init-ckpt is required for --stage failure_aware")
    if init_ckpt:
        try:
            ok = load_pretrained_init(model, init_ckpt)
            if not ok:
                raise FileNotFoundError(init_ckpt)
            print(f"Initialized model weights from: {init_ckpt}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize from --init-ckpt={init_ckpt}: {e}")

    if float(getattr(args, "lambda_sisdr", 0.0) or 0.0) <= 0.0:
        raise ValueError("SI-SDR loss is mandatory: please set --lambda-sisdr > 0")

    if device.type == "cuda" and args.compile:
        try:
            if has_triton():
                model = torch.compile(model, mode="max-autotune")
                print("torch.compile enabled (inductor)")
            else:
                model = torch.compile(model, backend="aot_eager")
                print("torch.compile enabled (aot_eager fallback, triton missing)")
        except Exception as e:
            print(f"torch.compile not available, fallback. Error: {e}")
    loss_fn = MultiLoss(
        lambda_phase=args.lambda_phase,
        lambda_sisdr=float(getattr(args, "lambda_sisdr", 0.0) or 0.0),
        enable_sisdr=True,
        sisdr_zero_mean=bool(getattr(args, "sisdr_zero_mean", True)),
    )

    infer_use_model_phase = bool(use_model_phase)
    if model_backbone == "official_zipenhancer":
        infer_use_model_phase = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    warmup = WarmupLr(optimizer, base_lr=args.lr, warmup_steps=args.warmup_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    best_val = None
    no_improve_epochs = 0

    start_epoch = 1
    resume_ckpt = str(getattr(args, "resume_ckpt", "") or "").strip()
    if resume_ckpt:
        if not os.path.isabs(resume_ckpt):
            resume_ckpt = os.path.abspath(resume_ckpt)
        ckpt_obj = torch.load(resume_ckpt, map_location=device)
        state_dict = ckpt_obj.get("model", ckpt_obj) if isinstance(ckpt_obj, dict) else ckpt_obj
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded model weights for second-stage training: {resume_ckpt}")
        args.resume = False

    if args.resume and os.path.exists(ckpt_last):
        try:
            start_epoch, best_val = load_checkpoint(ckpt_last, model, optimizer, scaler, warmup, device)
            print(f"Resumed from checkpoint: {ckpt_last} (next_epoch={start_epoch}, best_val={best_val})")
        except Exception as e:
            print(f"Resume failed, starting fresh. Error: {e}")

    if args.resume:
        if args.resume_start_epoch is not None:
            start_epoch = int(args.resume_start_epoch)
            print(f"Resume override: start_epoch={start_epoch} (--resume-start-epoch)")
        else:
            off = int(getattr(args, "resume_epoch_offset", 0) or 0)
            if off != 0:
                start_epoch = max(1, int(start_epoch) + off)
                print(f"Resume override: start_epoch={start_epoch} (offset={off})")

    if args.resume and start_epoch > args.epochs:
        if bool(args.auto_extend_epochs_on_resume):
            extra = max(1, int(getattr(args, "resume_extra_epochs", DEFAULT_RESUME_EXTRA_EPOCHS)))
            new_epochs = (start_epoch - 1) + extra
            print(
                f"Checkpoint indicates training already reached epoch {start_epoch - 1}. "
                f"Auto-extend epochs: {args.epochs} -> {new_epochs} (resume_extra_epochs={extra})"
            )
            args.epochs = new_epochs
        else:
            print(
                f"Checkpoint next_epoch={start_epoch} is greater than configured epochs={args.epochs}. "
                f"Increase --epochs (or enable auto extension) to continue training."
            )
            return

    steps_per_epoch = _effective_steps_per_epoch(args.steps_per_epoch)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        pbar = tqdm(
            train_loader,
            desc=f"epoch {epoch}/{args.epochs}",
            total=steps_per_epoch if steps_per_epoch is not None else None,
        )

        tr_total = 0.0
        tr_amp = 0.0
        tr_pha = 0.0
        tr_n = 0
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(args.grad_accum))

        interrupted = False
        last_step = 0

        try:
            for step, batch in enumerate(pbar, start=1):
                last_step = step
                if steps_per_epoch is not None and step > steps_per_epoch:
                    break

                noisy_wav = batch["noisy_wav"].to(device)
                clean_wav = batch["clean_wav"].to(device)
                lengths = batch["lengths"].to(device)

                if bool(peak_norm):
                    noisy_wav, clean_wav, _ = _peak_norm_pair(noisy_wav, clean_wav, lengths)

                with torch.no_grad():
                    nf = _batch_norm_factor(noisy_wav, lengths).unsqueeze(1)
                    noisy_in = noisy_wav * nf
                    clean_in = clean_wav * nf
                    noisy_mag, noisy_pha = _stft(noisy_in)
                    clean_mag, clean_pha = _stft(clean_in)

                n_frames = noisy_mag.shape[-1]
                frame_lengths = torch.clamp((lengths // 100) + 1, min=1, max=n_frames)
                mask = torch.arange(n_frames, device=device).unsqueeze(0) < frame_lengths.unsqueeze(1)

                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    amp_g, pha_g = model(noisy_mag, noisy_pha, mask=mask)

                    # Prevent NaN/Inf from propagating into gradients and corrupting weights.
                    if (not torch.isfinite(amp_g).all()) or (not torch.isfinite(pha_g).all()):
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    losses = loss_fn(
                        amp_g,
                        pha_g,
                        clean_mag,
                        clean_pha,
                        mask=mask,
                        clean_wav=clean_in,
                        lengths=lengths,
                    )

                    spk_w = float(getattr(args, "spk_loss_weight", 0.0) or 0.0)
                    if spk_w > 0.0:
                        sl = _spk_loss(
                            enh_mag=amp_g,
                            clean_mag=clean_mag,
                            mask_bt=mask,
                            loss_type=str(getattr(args, "spk_loss_type", DEFAULT_SPK_LOSS_TYPE) or DEFAULT_SPK_LOSS_TYPE),
                            temp=float(getattr(args, "spk_loss_temp", DEFAULT_SPK_LOSS_TEMP) or DEFAULT_SPK_LOSS_TEMP),
                        )
                        losses["spk_loss"] = sl
                        losses["total"] = losses["total"] + spk_w * sl

                    wav_l1 = None
                    if float(args.wav_l1_weight) > 0.0:
                        t_max = int(clean_wav.shape[1])
                        pha_use = pha_g if bool(use_model_phase) else noisy_pha
                        enh_wav = _istft(amp_g, pha_use, length=t_max)
                        # Undo official energy normalization.
                        enh_wav = enh_wav / nf
                        t_idx = torch.arange(t_max, device=device).unsqueeze(0)
                        t_mask = (t_idx < lengths.unsqueeze(1)).to(enh_wav.dtype)
                        wav_l1 = (torch.abs(enh_wav - clean_wav) * t_mask).sum() / torch.clamp(
                            t_mask.sum(), min=1.0
                        )
                        losses["wav_l1"] = wav_l1
                        losses["total"] = losses["total"] + float(args.wav_l1_weight) * wav_l1

                    loss = losses["total"] / float(accum)
                    if not torch.isfinite(loss):
                        optimizer.zero_grad(set_to_none=True)
                        continue

                scaler.scale(loss).backward()

                if (step % accum) == 0:
                    scaler.unscale_(optimizer)
                    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    if (not torch.isfinite(gnorm)):
                        optimizer.zero_grad(set_to_none=True)
                        scaler.update()
                        continue
                    scaler.step(optimizer)
                    scaler.update()
                    warmup.step()
                    optimizer.zero_grad(set_to_none=True)

                tr_total += float(losses["total"].detach().cpu())
                tr_amp += float(losses["amp_loss"].cpu())
                tr_pha += float(losses["phase_loss"].cpu())
                tr_n += 1

                if step % 10 == 0:
                    wav_l1_v = None
                    if "wav_l1" in losses:
                        try:
                            wav_l1_v = float(losses["wav_l1"].detach().cpu())
                        except Exception:
                            wav_l1_v = None
                    pbar.set_postfix(
                        {
                            "loss": float(losses["total"].detach().cpu()),
                            "amp": float(losses["amp_loss"].cpu()),
                            "pha": float(losses["phase_loss"].cpu()),
                            "wav": wav_l1_v,
                            "lr": optimizer.param_groups[0]["lr"],
                        }
                    )
        except KeyboardInterrupt:
            interrupted = True

        if (tr_n % accum) != 0:
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            if (not torch.isfinite(gnorm)):
                optimizer.zero_grad(set_to_none=True)
                scaler.update()
            else:
                scaler.step(optimizer)
                scaler.update()
                warmup.step()
                optimizer.zero_grad(set_to_none=True)

        epoch_dir = os.path.join(run_dir, f"epoch_{epoch:03d}")
        os.makedirs(epoch_dir, exist_ok=True)

        train_metrics = {
            "epoch": epoch,
            "steps_ran": int(tr_n),
            "steps_target": int(steps_per_epoch) if steps_per_epoch is not None else None,
            "interrupted": bool(interrupted),
            "last_step": int(last_step),
            "loss": (tr_total / max(1, tr_n)),
            "amp": (tr_amp / max(1, tr_n)),
            "pha": (tr_pha / max(1, tr_n)),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        _save_json(os.path.join(epoch_dir, "train_metrics.json"), train_metrics)

        save_checkpoint(ckpt_last, model, optimizer, scaler, warmup, epoch=epoch, best_val=best_val)

        if interrupted:
            print("Training interrupted by user (Ctrl+C). Saved last checkpoint and exiting.")
            return

        if bool(args.export_samples) and int(args.export_samples_every) > 0 and (epoch % int(args.export_samples_every)) == 0:
            print("Export samples...")
            export_root = args.val_root
            export_cache = args.val_cache_dir
            export_audio_samples(
                out_dir=os.path.join(epoch_dir, "samples"),
                model=model,
                device=device,
                train_root=export_root,
                cache_dir=export_cache,
                val_idx=val_idx,
                seed=args.seed + epoch,
                sr=int(args.sr),
                min_sec=float(args.min_sec),
                max_sec=float(args.max_sec),
                num_samples=args.export_samples_num,
                use_model_phase=bool(infer_use_model_phase),
                peak_norm=bool(peak_norm),
            )
            print("Export done")

        val_metrics = None
        if args.eval_every <= 1 or (epoch % args.eval_every) == 0:
            stoi_every = int(getattr(args, "eval_stoi_every", 0) or 0)
            pesq_every = int(getattr(args, "eval_pesq_every", 0) or 0)
            do_stoi = bool(args.eval_stoi) and (stoi_every <= 1 or (epoch % stoi_every) == 0)
            do_pesq = bool(args.eval_pesq) and (pesq_every <= 1 or (epoch % pesq_every) == 0)
            val_noisy_baseline = _try_load_noisy_metrics(args.val_cache_dir)
            val_metrics = evaluate(
                model,
                val_loader,
                device,
                sr=args.sr,
                compute_stoi=bool(do_stoi),
                compute_pesq=bool(do_pesq),
                max_batches=int(args.eval_max_batches),
                max_utts=int(args.eval_max_utts),
                max_sec=float(args.max_sec),
                use_model_phase=bool(infer_use_model_phase),
                noisy_baseline=val_noisy_baseline,
            )
            _save_json(os.path.join(epoch_dir, "val_metrics.json"), val_metrics)
            _write_metrics_report_md(
                os.path.join(epoch_dir, "val_report.md"),
                title=f"VAL epoch={epoch}",
                metrics=val_metrics,
            )
            _write_val_summary_md(run_dir)

            score = val_metrics.get("sisdr_improve")
            if score is not None and (best_val is None or score > best_val):
                best_val = score
                save_checkpoint(ckpt_best, model, optimizer, scaler, warmup, epoch=epoch, best_val=best_val)
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

        save_checkpoint(ckpt_last, model, optimizer, scaler, warmup, epoch=epoch, best_val=best_val)

        if val_metrics is not None:
            print(f"VAL epoch={epoch} metrics={val_metrics} best_sisdr_improve={best_val}")
        else:
            print(f"VAL epoch={epoch} skipped (eval_every={args.eval_every}) best_sisdr_improve={best_val}")

        ctx_every = int(getattr(args, "context_eval_every", DEFAULT_CONTEXT_EVAL_EVERY) or 0)
        if ctx_every > 0 and (epoch % ctx_every) == 0:
            ctx_metrics = evaluate_context_ola(
                model=model,
                dataset=val_ds_full,
                indices=val_idx,
                device=device,
                sr=int(args.sr),
                max_utts=int(getattr(args, "context_eval_max_utts", DEFAULT_CONTEXT_EVAL_MAX_UTTS) or 0),
                core_sec=float(getattr(args, "context_eval_core_sec", DEFAULT_CONTEXT_EVAL_CORE_SEC) or 0.0),
                context_sec=float(getattr(args, "context_eval_context_sec", DEFAULT_CONTEXT_EVAL_CONTEXT_SEC) or 0.0),
                use_model_phase=bool(infer_use_model_phase),
            )
            _save_json(os.path.join(epoch_dir, "val_context_metrics.json"), ctx_metrics)
            print(f"VAL_CONTEXT epoch={epoch} metrics={ctx_metrics}")

        if args.patience > 0 and no_improve_epochs >= args.patience:
            print(f"Early stopping: no improvement for {no_improve_epochs} epoch(s)")
            break

    if os.path.exists(ckpt_best):
        load_checkpoint(ckpt_best, model, optimizer, scaler, warmup, device)

    test_noisy_baseline = _try_load_noisy_metrics(args.test_cache_dir)
    test_metrics = evaluate(
        model,
        test_loader,
        device,
        sr=args.sr,
        compute_stoi=bool(args.eval_stoi),
        compute_pesq=bool(args.eval_pesq),
        max_batches=0,
        max_utts=int(args.test_max_utts),
        max_sec=float(args.max_sec),
        use_model_phase=bool(infer_use_model_phase),
        noisy_baseline=test_noisy_baseline,
    )
    _save_json(os.path.join(run_dir, "test_metrics.json"), test_metrics)
    _write_metrics_report_md(
        os.path.join(run_dir, "test_report.md"),
        title="TEST",
        metrics=test_metrics,
    )

    print(f"TEST metrics={test_metrics}")


def main():
    # build_argparser() currently also parses args and runs the full training pipeline.
    build_argparser()


if __name__ == "__main__":
    main()
