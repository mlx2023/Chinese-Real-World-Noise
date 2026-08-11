"""

@author: bin.xue
Based on works of chkarada.
Add step to generate the file list and modify the noisy file name.

"""

# Note: This single process audio synthesizer will attempt to use each clean
# speech sourcefile once, as it does not randomly sample from these files

import os
import sys
import glob
import argparse
import configparser as CP
from random import shuffle
import random
import multiprocessing as mp

import numpy as np
import pandas as pd
from pathlib import Path
from scipy import signal
from scipy.io import wavfile
import re
import math
import soundfile as sf

try:
    from tqdm import tqdm  # type: ignore
except Exception:
    tqdm = None

from audiolib import audioread, audiowrite, segmental_snr_mixer, activitydetector, is_clipped
import utils

MAXTRIES = 50
MAXFILELEN = 100

np.random.seed(5)
random.seed(5)


def _parse_keywords(v):
    if v is None:
        return []
    if not isinstance(v, str):
        try:
            v = str(v)
        except Exception:
            return []
    v = v.strip()
    if (not v) or v.lower() == 'none':
        return []
    return [p.strip().lower() for p in v.split(',') if p.strip()]


def _parse_csv_strings(v):
    if v is None:
        return []
    if not isinstance(v, str):
        try:
            v = str(v)
        except Exception:
            return []
    v = v.strip()
    if (not v) or v.lower() == 'none':
        return []
    return [p.strip() for p in v.split(',') if p.strip()]


def _parse_csv_floats(v):
    parts = _parse_csv_strings(v)
    out = []
    for p in parts:
        try:
            out.append(float(p))
        except Exception:
            pass
    return out


def _match_any_keyword(text: str, keywords):
    if not keywords:
        return False
    t = (text or '').lower()
    return any((k in t) for k in keywords)


def prefer_noise_candidates(candidates, include_keywords, exclude_keywords):
    """Non-forced preference:
    - If include_keywords match any candidates, prefer those.
    - Avoid exclude_keywords if possible (but if that removes everything, fall back).
    """
    candidates = list(candidates)
    if not candidates:
        return candidates

    inc = list(include_keywords or [])
    exc = list(exclude_keywords or [])

    preferred = candidates
    if inc:
        inc_matched = [c for c in candidates if _match_any_keyword(c, inc)]
        if len(inc_matched) > 0:
            preferred = inc_matched

    if exc:
        filtered = [c for c in preferred if not _match_any_keyword(c, exc)]
        if len(filtered) > 0:
            preferred = filtered

    return preferred


def add_pyreverb(clean_speech, rir):
    reverb_speech = signal.fftconvolve(clean_speech, rir, mode="full")

    # make reverb_speech same length as clean_speech
    reverb_speech = reverb_speech[0: clean_speech.shape[0]]

    return reverb_speech


def _infer_speaker_id_from_path(p: str):
    bn = os.path.basename(p)
    stem = os.path.splitext(bn)[0]

    # THCHS00 / SLR18 style: A8_200.wav -> speaker A8
    m = re.match(r'^([A-Za-z]\d+)_\d+$', stem)
    if m:
        return m.group(1)

    # AISHELL style: .../S0060/xxx.wav -> speaker S0060
    parent = os.path.basename(os.path.dirname(p))
    if re.match(r'^S\d{4}$', parent):
        return parent

    # Fallback: use prefix before '_' or parent folder
    if '_' in stem:
        return stem.split('_', 1)[0]
    return parent or stem


def _crossfade_append(a: np.ndarray, b: np.ndarray, crossfade: int):
    if a is None or len(a) == 0:
        return b
    if b is None or len(b) == 0:
        return a
    k = int(max(0, crossfade))
    if k == 0:
        return np.append(a, b)
    k = min(k, len(a), len(b))
    if k <= 0:
        return np.append(a, b)
    fade_out = np.linspace(1.0, 0.0, k, dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, k, dtype=np.float32)
    mid = a[-k:] * fade_out + b[:k] * fade_in
    return np.concatenate([a[:-k], mid, b[k:]])


def _apply_noise_envelope(noise: np.ndarray, fs: int, seg_sec: float, min_db: float, max_db: float):
    if noise is None or len(noise) == 0:
        return noise
    if fs <= 0:
        return noise
    seg_len = int(round(float(seg_sec) * float(fs)))
    if seg_len <= 0:
        return noise
    if max_db <= min_db:
        return noise

    out = noise.astype(np.float32, copy=True)
    n = len(out)
    pos = 0
    prev_g = None
    while pos < n:
        end = min(n, pos + seg_len)
        g_db = float(np.random.uniform(min_db, max_db))
        g = float(10.0 ** (g_db / 20.0))
        if prev_g is None:
            out[pos:end] *= g
        else:
            ramp = np.linspace(prev_g, g, end - pos, dtype=np.float32)
            out[pos:end] *= ramp
        prev_g = g
        pos = end
    return out


def _collect_wavs_recursive(root_dir: str):
    if (root_dir is None) or (str(root_dir) == 'None'):
        return []
    if not os.path.exists(root_dir):
        return []
    out = []
    for p in Path(root_dir).rglob('*.wav'):
        out.append(str(p))
    return out


def _collect_wavs_from_keep_lists(root_dir: str, keep_name: str = 'KEEP.txt'):
    if (root_dir is None) or (str(root_dir) == 'None'):
        return []
    if not os.path.exists(root_dir):
        return []

    out = []
    seen = set()
    for keep_path in Path(root_dir).rglob(keep_name):
        try:
            base = keep_path.parent
            lines = keep_path.read_text(encoding='utf-8', errors='ignore').splitlines()
        except Exception:
            continue
        for ln in lines:
            s = (ln or '').strip()
            if (not s) or s.startswith('#'):
                continue
            try:
                p = Path(s)
                if not p.is_absolute():
                    p = (base / s)
                if p.exists() and p.is_file() and p.suffix.lower() == '.wav':
                    rp = str(p)
                    if rp not in seen:
                        seen.add(rp)
                        out.append(rp)
            except Exception:
                continue
    return out


def _choose_weighted(names, weights):
    if not names:
        return None
    if not weights or len(weights) != len(names):
        return random.choice(list(names))
    w = np.array(weights, dtype=np.float64)
    s = float(np.sum(w))
    if s <= 0:
        return random.choice(list(names))
    p = (w / s).tolist()
    return str(np.random.choice(np.array(list(names)), p=p))


def _resample_audio(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if x is None:
        return x
    if fs_in == fs_out:
        return x
    try:
        fs_in_i = int(fs_in)
        fs_out_i = int(fs_out)
    except Exception:
        return x
    if fs_in_i <= 0 or fs_out_i <= 0:
        return x
    g = math.gcd(fs_in_i, fs_out_i)
    up = fs_out_i // g
    down = fs_in_i // g
    # Use polyphase filtering resampler (better and faster than FFT resample for long signals)
    return signal.resample_poly(x, up=up, down=down).astype(np.float32)


def build_noise_multi_source(params, index, audio_samples_length, allow_overlay=True):
    fs_output = int(params['fs'])
    crossfade_ms = float(params.get('noise_crossfade_ms', 0.0) or 0.0)
    crossfade = int(round(crossfade_ms * fs_output / 1000.0))

    source_names = params.get('noise_source_names', [])
    source_weights = params.get('noise_source_weights', [])
    sources = params.get('noise_sources', {})

    clipped_files = []
    files_used = []
    tries_left = MAXTRIES
    out_buf = np.zeros(int(audio_samples_length), dtype=np.float32)
    pos = 0

    cursor_map = params.setdefault('noise_source_cursors', {})

    while pos < int(audio_samples_length) and tries_left > 0:
        src_name = _choose_weighted(source_names, source_weights)
        if src_name is None:
            break

        file_list = sources.get(src_name, [])
        if not file_list:
            tries_left -= 1
            continue

        c = int(cursor_map.get(src_name, 0))
        c = (c + 1) % len(file_list)
        cursor_map[src_name] = int(c)
        p = file_list[c]

        # Read only a short random segment to avoid loading extremely long noise files.
        # This is critical on Windows where full-file reads of large wavs can appear to "hang".
        try:
            info = sf.info(p)
            fs_input = int(info.samplerate)
            n_frames = int(getattr(info, 'frames', 0) or 0)

            if fs_input <= 0 or n_frames <= 0:
                raise RuntimeError("invalid audio info")

            remaining_out = int(audio_samples_length) - int(pos)
            need_out = int(remaining_out) if int(pos) == 0 else int(remaining_out + crossfade)
            if fs_input != fs_output:
                try:
                    seg_in = int(math.ceil(float(need_out) * float(fs_input) / float(fs_output)))
                except Exception:
                    seg_in = 0
            else:
                seg_in = int(need_out)

            if seg_in <= 0:
                raise RuntimeError("invalid segment length")

            if seg_in >= n_frames:
                start = 0
                stop = None
            else:
                start = int(np.random.randint(0, max(1, n_frames - seg_in)))
                stop = int(start + seg_in)

            input_audio, _sr = sf.read(p, start=start, stop=stop, dtype='float32', always_2d=False)
            if input_audio is None:
                raise RuntimeError("read returned None")
            if isinstance(input_audio, np.ndarray) and input_audio.ndim == 2:
                input_audio = np.mean(input_audio, axis=1)
            input_audio = np.asarray(input_audio, dtype=np.float32)
        except Exception:
            input_audio, fs_input = audioread(p)

        if input_audio is None:
            sys.stderr.write("WARNING: Cannot read file: %s\n" % p)
            tries_left -= 1
            continue

        if fs_input != fs_output:
            # IMPORTANT: crop BEFORE resampling to avoid resampling very long files.
            if (not params['is_test_set']) and (int(audio_samples_length) - int(pos)) > 0:
                try:
                    seg_in = int(math.ceil(float(int(audio_samples_length) - int(pos)) * float(fs_input) / float(fs_output)))
                except Exception:
                    seg_in = 0
                if seg_in > 0 and len(input_audio) > seg_in:
                    idx_seg = np.random.randint(0, len(input_audio) - seg_in)
                    input_audio = input_audio[idx_seg:idx_seg + seg_in]

            input_audio = _resample_audio(input_audio, fs_input, fs_output)
            if len(input_audio) > remaining_out:
                input_audio = input_audio[:remaining_out]
        else:
            remaining_out = int(audio_samples_length) - int(pos)
            need_out = int(remaining_out) if int(pos) == 0 else int(remaining_out + crossfade)
            if len(input_audio) > need_out and (not params['is_test_set']):
                idx_seg = np.random.randint(0, len(input_audio) - need_out)
                input_audio = input_audio[idx_seg:idx_seg + need_out]

        if (not bool(params.get('disable_clipping_check', False))) and is_clipped(input_audio):
            clipped_files.append(p)
            tries_left -= 1
            continue

        chunk = input_audio.astype(np.float32, copy=False)
        remaining_out = int(audio_samples_length) - int(pos)
        if remaining_out <= 0:
            break
        need_out = int(remaining_out) if int(pos) == 0 else int(remaining_out + crossfade)
        if len(chunk) > need_out:
            chunk = chunk[:need_out]

        if int(pos) == 0:
            n_copy = min(int(len(chunk)), int(audio_samples_length))
            out_buf[:n_copy] = chunk[:n_copy]
            pos = int(n_copy)
        else:
            k = int(min(int(crossfade), int(pos), int(len(chunk))))
            if k > 0:
                fade_out = np.linspace(1.0, 0.0, k, dtype=np.float32)
                fade_in = np.linspace(0.0, 1.0, k, dtype=np.float32)
                out_buf[int(pos) - k:int(pos)] = out_buf[int(pos) - k:int(pos)] * fade_out + chunk[:k] * fade_in
            tail = chunk[k:]
            n_tail = int(min(int(len(tail)), int(audio_samples_length) - int(pos)))
            if n_tail > 0:
                out_buf[int(pos):int(pos) + n_tail] = tail[:n_tail]
                pos = int(pos) + int(n_tail)

        files_used.append(p)

    if int(pos) < int(audio_samples_length):
        return [], [], clipped_files, index

    out = out_buf

    overlay_prob = float(params.get('noise_overlay_prob', 0.0) or 0.0)
    if allow_overlay and overlay_prob > 0 and random.random() < overlay_prob:
        noise2, files2, clipped2, index = build_noise_multi_source(
            params, index, int(audio_samples_length), allow_overlay=False
        )
        clipped_files += clipped2
        files_used += files2
        if isinstance(noise2, np.ndarray) and len(noise2) == len(out):
            gain_db = float(params.get('noise_overlay_gain_db', -6.0) or -6.0)
            g = float(10.0 ** (gain_db / 20.0))
            out = out + noise2.astype(np.float32) * g

    env_enable = utils.str2bool(str(params.get('noise_gain_env_enable', 'False')))
    if env_enable:
        seg_sec = float(params.get('noise_gain_env_seg_sec', 1.0) or 1.0)
        min_db = float(params.get('noise_gain_env_min_db', -6.0) or -6.0)
        max_db = float(params.get('noise_gain_env_max_db', 6.0) or 6.0)
        out = _apply_noise_envelope(out, fs_output, seg_sec, min_db, max_db)

    if len(out) > int(audio_samples_length):
        out = out[:int(audio_samples_length)]
    return out, files_used, clipped_files, index


def build_clean_single_speaker_segment(params, speaker_id: str, speaker_cursor: int):
    fs_output = params['fs']
    min_sec = float(params.get('clean_min_length_sec', 20.0))
    max_sec = float(params.get('clean_max_length_sec', 35.0))
    min_len = int(round(min_sec * fs_output))
    max_len = int(round(max_sec * fs_output))
    silence_length = float(params.get('silence_length', 0.0) or 0.0)
    silence = np.zeros(int(round(fs_output * silence_length)))

    spk_files = params.get('cleanfiles_by_speaker', {}).get(speaker_id, [])
    if not spk_files:
        return [], [], [], speaker_cursor

    tries_left = MAXTRIES
    out = np.zeros(0, dtype=np.float32)
    files_used = []
    clipped_files = []
    cursor = int(speaker_cursor)

    while tries_left > 0:
        if len(out) >= min_len:
            break

        cursor = (cursor + 1) % len(spk_files)
        p = spk_files[cursor]

        input_audio, fs_input = audioread(p)
        if input_audio is None:
            sys.stderr.write("WARNING: Cannot read file: %s\n" % p)
            tries_left -= 1
            continue
        if fs_input != fs_output:
            input_audio = _resample_audio(input_audio, fs_input, fs_output)

        if len(input_audio) > max_len:
            tries_left -= 1
            continue

        if len(out) > 0 and len(silence) > 0:
            if len(out) + len(silence) > max_len:
                break
            out = np.append(out, silence)

        if len(out) + len(input_audio) > max_len:
            if len(out) >= min_len:
                break
            tries_left -= 1
            continue

        if (not bool(params.get('disable_clipping_check', False))) and is_clipped(input_audio):
            clipped_files.append(p)
            tries_left -= 1
            continue

        out = np.append(out, input_audio)
        files_used.append(p)

    if len(out) < min_len:
        return [], [], clipped_files, cursor
    return out, files_used, clipped_files, cursor


def build_clean_single_utterance(params, index):
    """Read exactly ONE clean utterance (no concatenation).
    Returns (audio, files_used, clipped_files, new_index).
    """
    fs_output = params['fs']
    source_files = params['cleanfilenames']
    clipped_files = []

    if np.size(source_files) == 0:
        return [], [], clipped_files, index

    tries_left = MAXTRIES
    while tries_left > 0:
        idx = int(index) % int(np.size(source_files))
        p = source_files[idx]
        input_audio, fs_input = audioread(p)
        if input_audio is None:
            sys.stderr.write("WARNING: Cannot read file: %s\n" % p)
            index = (idx + 1) % int(np.size(source_files))
            tries_left -= 1
            continue
        if fs_input != fs_output:
            input_audio = _resample_audio(input_audio, fs_input, fs_output)

        # Optional hard cap to avoid extremely long utterances.
        max_sec = float(params.get('max_clean_length_sec', 0.0) or 0.0)
        if max_sec > 0:
            max_len = int(round(max_sec * fs_output))
            if max_len > 0 and len(input_audio) > max_len:
                input_audio = input_audio[:max_len]

        if (not bool(params.get('disable_clipping_check', False))) and is_clipped(input_audio):
            clipped_files.append(p)
            index = (idx + 1) % int(np.size(source_files))
            tries_left -= 1
            continue

        return input_audio, [p], clipped_files, (idx + 1) % int(np.size(source_files))

    return [], [], clipped_files, index


def build_audio(is_clean, params, index, audio_samples_length=-1):
    '''Construct an audio signal from source files'''

    fs_output = params['fs']
    silence_length = params['silence_length']
    if audio_samples_length == -1:
        audio_samples_length = int(params['audio_length'] * params['fs'])

    output_audio = np.zeros(0)
    remaining_length = audio_samples_length
    files_used = []
    clipped_files = []

    if is_clean:
        source_files = params['cleanfilenames']
        idx = index
    else:
        if 'noisefilenames' in params.keys():
            source_files = prefer_noise_candidates(
                params['noisefilenames'],
                params.get('noise_include_keywords', []),
                params.get('noise_exclude_keywords', []),
            )
            idx = index
        # if noise files are organized into individual subdirectories, pick a directory randomly
        else:
            noisedirs = prefer_noise_candidates(
                params['noisedirs'],
                params.get('noise_include_keywords', []),
                params.get('noise_exclude_keywords', []),
            )
            # pick a noise category randomly
            idx_n_dir = np.random.randint(0, np.size(noisedirs))
            source_files = glob.glob(os.path.join(noisedirs[idx_n_dir],
                                                  params['audioformat']))
            source_files = prefer_noise_candidates(
                source_files,
                params.get('noise_include_keywords', []),
                params.get('noise_exclude_keywords', []),
            )
            shuffle(source_files)
            # pick a noise source file index randomly
            idx = np.random.randint(0, np.size(source_files))

    # initialize silence
    silence = np.zeros(int(fs_output * silence_length))

    # iterate through multiple clips until we have a long enough signal
    tries_left = MAXTRIES
    while remaining_length > 0 and tries_left > 0:

        # read next audio file and resample if necessary

        idx = (idx + 1) % np.size(source_files)
        input_audio, fs_input = audioread(source_files[idx])
        if input_audio is None:
            sys.stderr.write("WARNING: Cannot read file: %s\n" % source_files[idx])
            continue
        if fs_input != fs_output:
            input_audio = _resample_audio(input_audio, fs_input, fs_output)

        # if current file is longer than remaining desired length, and this is
        # noise generation or this is training set, subsample it randomly
        if len(input_audio) > remaining_length and (not is_clean or not params['is_test_set']):
            idx_seg = np.random.randint(0, len(input_audio) - remaining_length)
            input_audio = input_audio[idx_seg:idx_seg + remaining_length]

        # check for clipping, and if found move onto next file
        if (not bool(params.get('disable_clipping_check', False))) and is_clipped(input_audio):
            clipped_files.append(source_files[idx])
            tries_left -= 1
            continue

        # concatenate current input audio to output audio stream
        files_used.append(source_files[idx])
        output_audio = np.append(output_audio, input_audio)
        remaining_length -= len(input_audio)

        # add some silence if we have not reached desired audio length
        if remaining_length > 0:
            silence_len = min(remaining_length, len(silence))
            output_audio = np.append(output_audio, silence[:silence_len])
            remaining_length -= silence_len

    if tries_left == 0 and not is_clean and 'noisedirs' in params.keys():
        print("There are not enough non-clipped files in the " + noisedirs[idx_n_dir] + \
              " directory to complete the audio build")
        return [], [], clipped_files, idx

    return output_audio, files_used, clipped_files, idx


def gen_audio(is_clean, params, index, audio_samples_length=-1):
    '''Calls build_audio() to get an audio signal, and verify that it meets the
       requirements'''

    clipped_files = []
    low_activity_files = []
    single_speaker = bool(params.get('single_speaker_clean', True))
    single_clean = bool(params.get('single_utterance_clean', True))
    if audio_samples_length == -1 and not (is_clean and (single_clean or single_speaker)):
        audio_samples_length = int(params['audio_length'] * params['fs'])

    if is_clean:
        activity_threshold = params['clean_activity_threshold']
    else:
        activity_threshold = params['noise_activity_threshold']

    while True:
        if is_clean and single_speaker:
            speaker_ids = params.get('clean_speaker_ids', [])
            if not speaker_ids:
                audio, source_files, new_clipped_files, index = [], [], [], index
            else:
                spk_idx = int(index) % len(speaker_ids)
                spk_id = speaker_ids[spk_idx]
                cursor_map = params.setdefault('clean_speaker_cursors', {})
                spk_cursor = int(cursor_map.get(spk_id, 0))
                audio, source_files, new_clipped_files, spk_cursor = build_clean_single_speaker_segment(
                    params, spk_id, spk_cursor
                )
                cursor_map[spk_id] = int(spk_cursor)
                index = (index + 1) % len(speaker_ids)
        elif is_clean and single_clean:
            audio, source_files, new_clipped_files, index = build_clean_single_utterance(params, index)
        else:
            if (not is_clean) and bool(params.get('use_multi_noise', False)):
                audio, source_files, new_clipped_files, index = build_noise_multi_source(
                    params, index, int(audio_samples_length)
                )
            else:
                audio, source_files, new_clipped_files, index = \
                    build_audio(is_clean, params, index, audio_samples_length)

        clipped_files += new_clipped_files
        if (audio_samples_length != -1) and (len(audio) < audio_samples_length):
            continue

        if bool(params.get('disable_activity_check', False)):
            break
        if activity_threshold == 0.0:
            break
        percactive = activitydetector(audio=audio)
        if percactive > activity_threshold:
            break
        else:
            low_activity_files += source_files

    return audio, source_files, clipped_files, low_activity_files, index


def sample_snr(params):
    if not params['randomize_snr']:
        return float(params['snr'])

    lo = float(params['snr_lower'])
    hi = float(params['snr_upper'])
    if hi <= lo:
        return lo

    mode = params.get('snr_mode', None)
    if mode is None:
        mode = lo + 0.4 * (hi - lo)
    mode = float(np.clip(mode, lo, hi))
    return float(np.random.triangular(lo, mode, hi))


def _framewise_active_mask(x: np.ndarray, fs: int, frame_ms: float, hop_ms: float, rel_db: float) -> np.ndarray:
    if x is None:
        return np.zeros((0,), dtype=bool)
    x = np.asarray(x, dtype=np.float32)
    n = int(x.shape[0])
    if n <= 0 or fs <= 0:
        return np.zeros((0,), dtype=bool)

    frame_len = int(max(1, round(float(frame_ms) * float(fs) / 1000.0)))
    hop_len = int(max(1, round(float(hop_ms) * float(fs) / 1000.0)))

    if n < frame_len:
        rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))
        max_db = 20.0 * math.log10(rms + float(np.finfo(np.float32).eps))
        thr = max_db + float(rel_db)
        return np.ones((n,), dtype=bool) if max_db >= thr else np.zeros((n,), dtype=bool)

    rms_db_frames = []
    for start in range(0, n - frame_len + 1, hop_len):
        seg = x[start : start + frame_len]
        rms = float(np.sqrt(np.mean(np.square(seg), dtype=np.float64)))
        rms_db_frames.append(20.0 * math.log10(rms + float(np.finfo(np.float32).eps)))

    if not rms_db_frames:
        return np.zeros((n,), dtype=bool)

    max_db = float(np.max(np.asarray(rms_db_frames, dtype=np.float32)))
    thr = max_db + float(rel_db)

    mask = np.zeros((n,), dtype=bool)
    i = 0
    for start in range(0, n - frame_len + 1, hop_len):
        if i < len(rms_db_frames) and float(rms_db_frames[i]) >= thr:
            mask[start : start + frame_len] = True
        i += 1
    return mask


def _masked_rms(x: np.ndarray, mask: np.ndarray) -> float:
    if x is None:
        return float(np.finfo(np.float32).eps)
    x = np.asarray(x, dtype=np.float32)
    if mask is None:
        return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))
    mask = np.asarray(mask, dtype=bool)
    if x.shape[0] == 0 or mask.shape[0] == 0:
        return float(np.finfo(np.float32).eps)
    m = mask
    if m.shape[0] != x.shape[0]:
        m = m[: x.shape[0]] if m.shape[0] > x.shape[0] else np.pad(m, (0, x.shape[0] - m.shape[0]), constant_values=False)
    sel = x[m]
    if sel.size == 0:
        return float(np.finfo(np.float32).eps)
    return float(np.sqrt(np.mean(np.square(sel), dtype=np.float64)))


def _smooth_gain_vec(g: np.ndarray, fs: int, smooth_ms: float) -> np.ndarray:
    g = np.asarray(g, dtype=np.float32)
    if fs <= 0:
        return g
    sm = float(smooth_ms or 0.0)
    if sm <= 0:
        return g
    win = int(round(sm * float(fs) / 1000.0))
    if win <= 1:
        return g
    w = np.ones((win,), dtype=np.float32) / float(win)
    return np.convolve(g, w, mode='same').astype(np.float32)


def apply_isr_speech_aware(params, clean: np.ndarray, noise: np.ndarray):
    if clean is None or noise is None:
        return noise, False, 0.0
    enable = utils.str2bool(str(params.get('isr_enable', 'False')))
    if not enable:
        return noise, False, 0.0

    fs = int(params.get('fs', 0))
    if fs <= 0:
        return noise, False, 0.0

    frame_ms = float(params.get('isr_frame_ms', 50.0) or 50.0)
    hop_ms = float(params.get('isr_hop_ms', 25.0) or 25.0)
    rel_db_clean = float(params.get('isr_rel_db_clean', -35.0) or -35.0)
    rel_db_noise = float(params.get('isr_rel_db_noise', -35.0) or -35.0)
    isr_min_db = float(params.get('isr_min_db', 3.0) or 3.0)
    min_overlap_ratio = float(params.get('isr_min_overlap_ratio', 0.05) or 0.05)
    debug = utils.str2bool(str(params.get('isr_debug', 'False')))
    mode = str(params.get('isr_mode', 'ducking') or 'ducking').strip().lower()
    smooth_ms = float(params.get('isr_smooth_ms', 80.0) or 0.0)

    clean = np.asarray(clean, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    n = min(len(clean), len(noise))
    if n <= 0:
        return noise, False, 0.0
    clean = clean[:n]
    noise = noise[:n]

    m_clean = _framewise_active_mask(clean, fs=fs, frame_ms=frame_ms, hop_ms=hop_ms, rel_db=rel_db_clean)
    m_noise = _framewise_active_mask(noise, fs=fs, frame_ms=frame_ms, hop_ms=hop_ms, rel_db=rel_db_noise)
    if m_clean.size == 0 or m_noise.size == 0:
        return noise, False, 0.0
    overlap = m_clean & m_noise
    overlap_ratio = float(np.mean(overlap.astype(np.float32))) if overlap.size else 0.0
    if overlap_ratio < min_overlap_ratio:
        return noise, False, 0.0

    rms_clean = _masked_rms(clean, overlap)
    rms_noise = _masked_rms(noise, overlap)
    if (not np.isfinite(rms_clean)) or (not np.isfinite(rms_noise)):
        return noise, False, 0.0

    current_isr = 20.0 * math.log10((rms_clean + float(np.finfo(np.float32).eps)) / (rms_noise + float(np.finfo(np.float32).eps)))
    if current_isr >= isr_min_db:
        return noise, False, 0.0

    desired_noise_rms = (rms_clean + float(np.finfo(np.float32).eps)) / float(10.0 ** (isr_min_db / 20.0))
    g = desired_noise_rms / (rms_noise + float(np.finfo(np.float32).eps))
    g = float(min(1.0, max(0.0, g)))
    if g >= 1.0:
        return noise, False, 0.0

    if mode == 'global':
        noise2 = noise * g
    else:
        gv = np.ones((n,), dtype=np.float32)
        gv[overlap] = float(g)
        gv = _smooth_gain_vec(gv, fs=fs, smooth_ms=smooth_ms)
        gv = np.clip(gv, float(g), 1.0).astype(np.float32)
        noise2 = noise * gv

    gain_db = 20.0 * math.log10(g + float(np.finfo(np.float32).eps))
    if debug:
        print(f"ISR adjust: mode={mode} overlap_ratio={overlap_ratio:.3f} current_isr={current_isr:.2f}dB target={isr_min_db:.2f}dB gain_db={gain_db:.2f}")
    return noise2, True, float(gain_db)


def apply_noise_peak_cap(params, clean: np.ndarray, noise: np.ndarray):
    if clean is None or noise is None:
        return noise, False, 0.0

    enable = utils.str2bool(str(params.get('noise_peak_cap_enable', 'False')))
    if not enable:
        return noise, False, 0.0

    ratio = float(params.get('noise_peak_cap_ratio', 1.0) or 1.0)
    debug = utils.str2bool(str(params.get('noise_peak_cap_debug', 'False')))

    clean = np.asarray(clean, dtype=np.float32)
    noise = np.asarray(noise, dtype=np.float32)
    n = min(len(clean), len(noise))
    if n <= 0:
        return noise, False, 0.0
    clean = clean[:n]
    noise = noise[:n]

    clean_peak = float(np.max(np.abs(clean))) if n > 0 else 0.0
    noise_peak = float(np.max(np.abs(noise))) if n > 0 else 0.0
    if clean_peak <= 0.0 or noise_peak <= 0.0:
        return noise, False, 0.0

    cap = float(clean_peak) * float(ratio)
    if noise_peak <= cap:
        return noise, False, 0.0

    g = float(cap / (noise_peak + float(np.finfo(np.float32).eps)))
    g = float(min(1.0, max(0.0, g)))
    if g >= 1.0:
        return noise, False, 0.0

    out = noise * g
    gain_db = 20.0 * math.log10(g + float(np.finfo(np.float32).eps))
    if debug:
        print(f"Noise peak cap: clean_peak={clean_peak:.3f} noise_peak={noise_peak:.3f} cap={cap:.3f} gain_db={gain_db:.2f}")
    return out, True, float(gain_db)


def _sanitize_source_name(s: str) -> str:
    s = (s or '').strip().lower()
    s = re.sub(r'[^a-z0-9]+', '_', s)
    s = re.sub(r'_+', '_', s)
    return s.strip('_')


def _collect_noise_sources_from_keep_lists(root_dir: str, prefix: str, keep_name: str = 'KEEP.txt'):
    """Collect noise wavs from KEEP lists and group them into higher-level sources.

    Grouping rules are designed to keep cfg manageable while still being more
    fine-grained than a single giant pool.
    """
    if (root_dir is None) or (str(root_dir) == 'None'):
        return {}
    if not os.path.exists(root_dir):
        return {}

    sources = {}
    seen_global = set()

    for keep_path in Path(root_dir).rglob(keep_name):
        try:
            rel_dir = keep_path.parent.relative_to(root_dir).as_posix()
        except Exception:
            rel_dir = str(keep_path.parent)
        parts = [p for p in (rel_dir.split('/') if rel_dir else []) if p]

        # Decide group name
        group = None
        if prefix == 'online':
            if len(parts) >= 3 and parts[0].lower() == 'musan' and parts[1].lower() == 'noise':
                group = f"{prefix}_musan_noise_{parts[2]}"
            elif len(parts) >= 2 and parts[0].lower() == 'wham_noise':
                group = f"{prefix}_wham_noise_{parts[1]}"
            elif len(parts) >= 1 and parts[0].lower().startswith('esc'):
                group = f"{prefix}_esc50_{parts[1] if len(parts) >= 2 else 'audio'}"
            else:
                group = f"{prefix}_{parts[0] if parts else 'misc'}"
        else:
            # self: group by top-level environment folder; musan is grouped by type.
            if len(parts) >= 2 and parts[0].lower() == 'musan':
                t = parts[1].lower()
                if t in ('music', 'noise', 'speech'):
                    group = f"{prefix}_musan_{t}"
                else:
                    group = f"{prefix}_musan_{t}"
            else:
                group = f"{prefix}_{parts[0] if parts else 'misc'}"

        group = _sanitize_source_name(group)

        # Read KEEP list and collect files
        try:
            base = keep_path.parent
            lines = keep_path.read_text(encoding='utf-8', errors='ignore').splitlines()
        except Exception:
            continue

        lst = sources.setdefault(group, [])
        for ln in lines:
            s = (ln or '').strip()
            if (not s) or s.startswith('#'):
                continue
            try:
                p = Path(s)
                if not p.is_absolute():
                    p = (base / s)
                if p.exists() and p.is_file() and p.suffix.lower() == '.wav':
                    rp = str(p)
                    if rp not in seen_global:
                        seen_global.add(rp)
                        lst.append(rp)
            except Exception:
                continue

    return sources


def _safe_int_or_none(v):
    if v is None:
        return None
    try:
        s = str(v).strip()
    except Exception:
        return None
    if (not s) or s.lower() == 'none':
        return None
    try:
        return int(s)
    except Exception:
        return None


def _find_max_fileid_in_dir(d: str) -> int:
    if (not d) or (str(d) == 'None'):
        return -1
    if not os.path.exists(d):
        return -1

    mx = -1
    # clean_fileid_123.wav / noise_fileid_123.wav / noisy_fileid_123_snr...
    patterns = [
        re.compile(r'^clean_fileid_(\d+)\.wav$', re.IGNORECASE),
        re.compile(r'^noise_fileid_(\d+)\.wav$', re.IGNORECASE),
        re.compile(r'^noisy_fileid_(\d+)_snr', re.IGNORECASE),
    ]
    try:
        for fn in os.listdir(d):
            for pat in patterns:
                m = pat.match(fn)
                if m:
                    try:
                        mx = max(mx, int(m.group(1)))
                    except Exception:
                        pass
                    break
    except Exception:
        return mx
    return mx


def _compute_resume_start(params) -> int:
    mx = -1
    mx = max(mx, _find_max_fileid_in_dir(params.get('noisyspeech_dir', '')))
    mx = max(mx, _find_max_fileid_in_dir(params.get('clean_proc_dir', '')))
    mx = max(mx, _find_max_fileid_in_dir(params.get('noise_proc_dir', '')))
    return int(mx + 1)


def _progress_iter(total: int, initial: int = 0, desc: str = 'Synthesize'):
    if tqdm is None:
        return None
    try:
        return tqdm(total=int(total), initial=int(initial), desc=str(desc), unit='it', dynamic_ncols=True)
    except Exception:
        return None


_WORKER_PARAMS = None


def _mp_init_worker(params: dict):
    global _WORKER_PARAMS
    _WORKER_PARAMS = params


def _synthesize_one_fileid(file_num: int):
    """Worker: synthesize one (noisy, clean, noise) triplet for a given fileid."""
    global _WORKER_PARAMS
    params = _WORKER_PARAMS
    if not params:
        return None

    fs_out = int(params.get('fs', 0) or 0)
    cleanfiles = params.get('cleanfilenames', [])
    if fs_out <= 0 or (not cleanfiles):
        return None

    idx = int(file_num)
    if idx < 0 or idx >= len(cleanfiles):
        return None

    p_clean = cleanfiles[idx]
    clean, fs_in = audioread(p_clean)
    if clean is None:
        return None
    if int(fs_in) != int(fs_out):
        clean = _resample_audio(clean, int(fs_in), int(fs_out))

    # Optional hard cap
    max_sec = float(params.get('max_clean_length_sec', 0.0) or 0.0)
    if max_sec > 0:
        max_len = int(round(max_sec * fs_out))
        if max_len > 0 and len(clean) > max_len:
            clean = clean[:max_len]

    # Generate noise to match clean length
    noise_index = int(file_num)
    noise, noise_sf, noise_cf, noise_laf, _ = gen_audio(False, params, noise_index, len(clean))
    if noise is None or len(noise) != len(clean):
        return None

    snr = sample_snr(params)
    clean_snr, noise_snr, noisy_snr, target_level = segmental_snr_mixer(params=params, clean=clean, noise=noise, snr=snr)

    noise_snr_adj, isr_applied, _isr_gain_db = apply_isr_speech_aware(params, clean_snr, noise_snr)
    if isr_applied:
        noise_snr = noise_snr_adj
        noisy_snr = clean_snr + noise_snr

    noise_snr_adj2, cap_applied, _cap_gain_db = apply_noise_peak_cap(params, clean_snr, noise_snr)
    if cap_applied:
        noise_snr = noise_snr_adj2
        noisy_snr = clean_snr + noise_snr

    if (not bool(params.get('disable_unexpected_clipping_check', False))):
        if is_clipped(clean_snr) or is_clipped(noise_snr) or is_clipped(noisy_snr):
            return None

    cleanfilename = 'clean_fileid_' + str(file_num) + '.wav'
    noisefilename = 'noise_fileid_' + str(file_num) + '.wav'
    noisyfilename = 'noisy_fileid_' + str(file_num) + '_snr' + str(snr) + '_tl' + str(target_level) + '.wav'

    noisypath = os.path.join(params['noisyspeech_dir'], noisyfilename)
    cleanpath = os.path.join(params['clean_proc_dir'], cleanfilename)
    noisepath = os.path.join(params['noise_proc_dir'], noisefilename)

    audiowrite(noisypath, noisy_snr, fs_out)
    audiowrite(cleanpath, clean_snr, fs_out)
    audiowrite(noisepath, noise_snr, fs_out)

    dur_sec = float(len(clean_snr)) / float(fs_out) if fs_out > 0 else 0.0
    # Return minimal info for train.lst
    return (int(file_num), str(noisypath), str(cleanpath), float(dur_sec))


def main_gen(params):
    '''Calls gen_audio() to generate the audio signals, verifies that they meet the
       requirements, and writes the files to storage'''

    clean_source_files = []
    clean_clipped_files = []
    clean_low_activity_files = []
    noise_source_files = []
    noise_clipped_files = []
    noise_low_activity_files = []

    clean_index = int(params.get('clean_index_start', 0) or 0)
    noise_index = 0
    file_num = params['fileindex_start']

    train_list_file = os.path.join(os.path.dirname(__file__), 'train.lst')

    open_mode = 'a' if bool(params.get('append_train_lst', False)) else 'w'
    total_target = int(params['fileindex_end']) - int(params['fileindex_start']) + 1
    initial_done = int(file_num) - int(params['fileindex_start'])

    show_progress = bool(params.get('show_progress', True))
    if (not show_progress) or (int(total_target) <= 0):
        pbar = None
    else:
        pbar = _progress_iter(total=total_target, initial=initial_done, desc='Synthesize')

    last_print = -1
    print_every = int(max(1, int(params.get('progress_print_every', 50) or 50)))

    with open(train_list_file, open_mode) as lst:
        while file_num <= params['fileindex_end']:
            # generate clean speech
            clean, clean_sf, clean_cf, clean_laf, clean_index = \
                gen_audio(True, params, clean_index)

            apply_rir_clean = utils.str2bool(str(params.get('clean_apply_rir', 'True')))
            apply_rir_noise = utils.str2bool(str(params.get('noise_apply_rir', 'False')))
            have_rir = False
            samples_rir_ch = None
            if (apply_rir_clean or apply_rir_noise) and params.get('myrir', []):
                # add reverb with selected RIR
                rir_index = random.randint(0, len(params['myrir']) - 1)

                my_rir = os.path.normpath(os.path.join('datasets', 'impulse_responses', params['myrir'][rir_index]))
                (fs_rir, samples_rir) = wavfile.read(my_rir)

                my_channel = int(params['mychannel'][rir_index])

                if samples_rir.ndim == 1:
                    samples_rir_ch = np.array(samples_rir)

                elif my_channel > 1:
                    samples_rir_ch = samples_rir[:, my_channel - 1]
                else:
                    samples_rir_ch = samples_rir[:, my_channel - 1]

                have_rir = True

                if apply_rir_clean:
                    clean = add_pyreverb(clean, samples_rir_ch)

            # generate noise
            noise, noise_sf, noise_cf, noise_laf, noise_index = \
                gen_audio(False, params, noise_index, len(clean))

            if apply_rir_noise and have_rir and (samples_rir_ch is not None):
                noise = add_pyreverb(noise, samples_rir_ch)

            clean_clipped_files += clean_cf
            clean_low_activity_files += clean_laf
            noise_clipped_files += noise_cf
            noise_low_activity_files += noise_laf

            # mix clean speech and noise
            # if specified, use specified SNR value
            snr = sample_snr(params)

            # clean_snr, noise_snr, noisy_snr, target_level = snr_mixer(params=params,
            #                                                           clean=clean,
            #                                                           noise=noise,
            #                                                           snr=snr)
            # Uncomment the below lines if you need segmental SNR and comment the above lines using snr_mixer
            clean_snr, noise_snr, noisy_snr, target_level = segmental_snr_mixer(params=params,
                                                                                clean=clean,
                                                                                noise=noise,
                                                                                snr=snr)

            noise_snr_adj, isr_applied, isr_gain_db = apply_isr_speech_aware(params, clean_snr, noise_snr)
            if isr_applied:
                noise_snr = noise_snr_adj
                noisy_snr = clean_snr + noise_snr

            noise_snr_adj2, cap_applied, cap_gain_db = apply_noise_peak_cap(params, clean_snr, noise_snr)
            if cap_applied:
                noise_snr = noise_snr_adj2
                noisy_snr = clean_snr + noise_snr
            # unexpected clipping
            if (not bool(params.get('disable_unexpected_clipping_check', False))):
                if is_clipped(clean_snr) or is_clipped(noise_snr) or is_clipped(noisy_snr):
                    print("Warning: File #" + str(file_num) + " has unexpected clipping, " + \
                          "returning without writing audio to disk")
                    continue

            clean_source_files += clean_sf
            noise_source_files += noise_sf

            # write resultant audio streams to files
            hyphen = '-'
            clean_source_filenamesonly = [i[:-4].split(os.path.sep)[-1] for i in clean_sf]
            clean_files_joined = hyphen.join(clean_source_filenamesonly)[:MAXFILELEN]
            noise_source_filenamesonly = [i[:-4].split(os.path.sep)[-1] for i in noise_sf]
            noise_files_joined = hyphen.join(noise_source_filenamesonly)[:MAXFILELEN]

            cleanfilename = 'clean_fileid_' + str(file_num) + '.wav'
            noisefilename = 'noise_fileid_' + str(file_num) + '.wav'
            noisyfilename = 'noisy_fileid_' + str(file_num) + '_snr' + str(snr) + '_tl' + str(target_level) + '.wav'

            noisypath = os.path.join(params['noisyspeech_dir'], noisyfilename)
            cleanpath = os.path.join(params['clean_proc_dir'], cleanfilename)
            noisepath = os.path.join(params['noise_proc_dir'], noisefilename)
            # duration in seconds (actual, not fixed config audio_length)
            dur_sec = float(len(clean_snr)) / float(params['fs']) if params['fs'] > 0 else 0.0
            lst.write(' '.join((noisypath, cleanpath, f'{dur_sec:.6f}')) + '\n')

            audio_signals = [noisy_snr, clean_snr, noise_snr]
            file_paths = [noisypath, cleanpath, noisepath]

            file_num += 1
            if pbar is not None:
                try:
                    pbar.update(1)
                except Exception:
                    pass
            elif show_progress and int(total_target) > 0:
                done = int(file_num) - int(params['fileindex_start'])
                if done != last_print and (done % print_every == 0 or done == int(total_target)):
                    last_print = int(done)
                    try:
                        sys.stdout.write(f"\rProgress: {done}/{int(total_target)}")
                        sys.stdout.flush()
                    except Exception:
                        pass
            for i in range(len(audio_signals)):
                try:
                    audiowrite(file_paths[i], audio_signals[i], params['fs'])
                except Exception as e:
                    print(str(e))

    if pbar is not None:
        try:
            pbar.close()
        except Exception:
            pass
    elif show_progress and int(total_target) > 0:
        try:
            sys.stdout.write("\n")
            sys.stdout.flush()
        except Exception:
            pass

    return clean_source_files, clean_clipped_files, clean_low_activity_files, \
           noise_source_files, noise_clipped_files, noise_low_activity_files


def main_body():
    '''Main body of this file'''

    parser = argparse.ArgumentParser()

    # Configurations: read noisyspeech_synthesizer.cfg and gather inputs
    parser.add_argument('--cfg', default='noisyspeech_synthesizer.cfg',
                        help='Read noisyspeech_synthesizer.cfg for all the details')
    parser.add_argument('--cfg_str', type=str, default='noisy_speech')
    args = parser.parse_args()

    params = dict()
    params['args'] = args

    cfgpath = os.path.join(os.path.dirname(__file__), args.cfg)
    assert os.path.exists(cfgpath), f'No configuration file as [{cfgpath}]'

    cfg = CP.ConfigParser()
    cfg._interpolation = CP.ExtendedInterpolation()

    # Windows default encoding can be GBK, while our cfg may contain UTF-8 Chinese comments.
    # Prefer UTF-8 and fall back gracefully.
    try:
        cfg.read(cfgpath, encoding='utf-8')
    except UnicodeDecodeError:
        try:
            cfg.read(cfgpath, encoding='utf-8-sig')
        except Exception:
            cfg.read(cfgpath)
    params['cfg'] = cfg._sections[args.cfg_str]
    cfg = params['cfg']

    clean_dir = os.path.join(os.path.dirname(__file__), 'datasets/clean')
    if cfg.get('speech_dir', 'None') != 'None':
        clean_dir = cfg.get('speech_dir')
    if not os.path.exists(clean_dir):
        assert False, ('Clean speech data is required')

    noise_dir = os.path.join(os.path.dirname(__file__), 'datasets/noise')
    if cfg.get('noise_dir', 'None') != 'None':
        noise_dir = cfg.get('noise_dir')
    use_multi_noise_cfg = utils.str2bool(cfg.get('use_multi_noise', 'False'))
    if (not os.path.exists(noise_dir)) and (not bool(use_multi_noise_cfg)):
        assert False, ('Noise data is required')

    params['fs'] = int(cfg['sampling_rate'])

    params['audioformat'] = cfg['audioformat']
    params['audio_length'] = float(cfg['audio_length'])
    params['silence_length'] = float(cfg['silence_length'])
    params['total_hours'] = float(cfg['total_hours'])

    # Console verbosity / UI
    params['verbose'] = utils.str2bool(cfg.get('verbose', 'False'))
    params['show_progress'] = utils.str2bool(cfg.get('show_progress', 'True'))
    params['resume_enable'] = utils.str2bool(cfg.get('resume_enable', 'True'))
    params['shuffle_clean_files'] = utils.str2bool(cfg.get('shuffle_clean_files', 'False'))
    try:
        params['num_workers'] = int(str(cfg.get('num_workers', '1')).strip() or '1')
    except Exception:
        params['num_workers'] = 1
    try:
        params['worker_chunk_size'] = int(str(cfg.get('worker_chunk_size', '4')).strip() or '4')
    except Exception:
        params['worker_chunk_size'] = 4
    params['write_logs'] = utils.str2bool(cfg.get('write_logs', 'False'))

    # clean singing speech
    params['use_singing_data'] = int(cfg['use_singing_data'])
    params['clean_singing'] = str(cfg['clean_singing'])
    params['singing_choice'] = int(cfg['singing_choice'])

    # clean emotional speech
    params['use_emotion_data'] = int(cfg['use_emotion_data'])
    params['clean_emotion'] = str(cfg['clean_emotion'])

    # clean mandarin speech
    params['use_mandarin_data'] = int(cfg['use_mandarin_data'])
    params['clean_mandarin'] = str(cfg['clean_mandarin'])

    # rir
    params['rir_choice'] = int(cfg['rir_choice'])
    params['lower_t60'] = float(cfg['lower_t60'])
    params['upper_t60'] = float(cfg['upper_t60'])
    params['rir_table_csv'] = str(cfg['rir_table_csv'])
    params['clean_speech_t60_csv'] = str(cfg['clean_speech_t60_csv'])

    # Defer deciding num_files until after we know how many clean files we have.
    cfg_fi_start = _safe_int_or_none(cfg.get('fileindex_start', 'None'))
    cfg_fi_end = _safe_int_or_none(cfg.get('fileindex_end', 'None'))
    params['_cfg_fileindex_start'] = cfg_fi_start
    params['_cfg_fileindex_end'] = cfg_fi_end

    params['is_test_set'] = utils.str2bool(cfg['is_test_set'])
    params['clean_activity_threshold'] = float(cfg['clean_activity_threshold'])
    params['noise_activity_threshold'] = float(cfg['noise_activity_threshold'])
    params['snr_lower'] = int(cfg['snr_lower'])
    params['snr_upper'] = int(cfg['snr_upper'])

    params['randomize_snr'] = utils.str2bool(cfg['randomize_snr'])
    params['target_level_lower'] = int(cfg['target_level_lower'])
    params['target_level_upper'] = int(cfg['target_level_upper'])

    # Optional fixed SNR (used only when randomize_snr=False)
    if 'snr' in cfg.keys():
        snr_v = cfg.get('snr', 'None')
        try:
            snr_v_s = str(snr_v).strip()
        except Exception:
            snr_v_s = 'None'
        if (not snr_v_s) or (snr_v_s.lower() == 'none'):
            params['snr'] = float((params['snr_lower'] + params['snr_upper']) / 2.0)
        else:
            try:
                params['snr'] = float(snr_v_s)
            except Exception:
                params['snr'] = float((params['snr_lower'] + params['snr_upper']) / 2.0)
    else:
        params['snr'] = float((params['snr_lower'] + params['snr_upper']) / 2.0)

    if 'snr_mode' in cfg.keys() and cfg['snr_mode'] != 'None':
        try:
            params['snr_mode'] = float(cfg['snr_mode'])
        except Exception:
            pass

    params['noisyspeech_dir'] = utils.get_dir(cfg, 'noisy_destination', 'noisy')
    params['clean_proc_dir'] = utils.get_dir(cfg, 'clean_destination', 'clean')
    params['noise_proc_dir'] = utils.get_dir(cfg, 'noise_destination', 'noise')

    params['noise_type_preference'] = str(cfg.get('noise_type_preference', 'None'))
    params['noise_include_keywords'] = _parse_keywords(cfg.get('noise_include_keywords', 'None'))
    params['noise_exclude_keywords'] = _parse_keywords(cfg.get('noise_exclude_keywords', 'None'))

    params['use_multi_noise'] = utils.str2bool(cfg.get('use_multi_noise', 'True'))
    params['noise_crossfade_ms'] = float(cfg.get('noise_crossfade_ms', '20'))
    params['noise_overlay_prob'] = float(cfg.get('noise_overlay_prob', '0.35'))
    params['noise_overlay_gain_db'] = float(cfg.get('noise_overlay_gain_db', '-6'))
    params['noise_gain_env_enable'] = utils.str2bool(cfg.get('noise_gain_env_enable', 'True'))
    params['noise_gain_env_seg_sec'] = float(cfg.get('noise_gain_env_seg_sec', '1.0'))
    params['noise_gain_env_min_db'] = float(cfg.get('noise_gain_env_min_db', '-6'))
    params['noise_gain_env_max_db'] = float(cfg.get('noise_gain_env_max_db', '6'))
    params['noise_apply_rir'] = utils.str2bool(cfg.get('noise_apply_rir', 'False'))
    params['clean_apply_rir'] = utils.str2bool(cfg.get('clean_apply_rir', 'True'))

    params['isr_enable'] = utils.str2bool(cfg.get('isr_enable', 'False'))
    params['isr_min_db'] = float(cfg.get('isr_min_db', '3.0'))
    params['isr_frame_ms'] = float(cfg.get('isr_frame_ms', '50'))
    params['isr_hop_ms'] = float(cfg.get('isr_hop_ms', '25'))
    params['isr_rel_db_clean'] = float(cfg.get('isr_rel_db_clean', '-35'))
    params['isr_rel_db_noise'] = float(cfg.get('isr_rel_db_noise', '-35'))
    params['isr_min_overlap_ratio'] = float(cfg.get('isr_min_overlap_ratio', '0.05'))
    params['isr_debug'] = utils.str2bool(cfg.get('isr_debug', 'False'))

    params['isr_mode'] = str(cfg.get('isr_mode', 'ducking'))
    params['isr_smooth_ms'] = float(cfg.get('isr_smooth_ms', '80'))

    params['noise_peak_cap_enable'] = utils.str2bool(cfg.get('noise_peak_cap_enable', 'False'))
    params['noise_peak_cap_ratio'] = float(cfg.get('noise_peak_cap_ratio', '1.0'))
    params['noise_peak_cap_debug'] = utils.str2bool(cfg.get('noise_peak_cap_debug', 'False'))

    params['disable_clipping_check'] = utils.str2bool(cfg.get('disable_clipping_check', 'False'))
    params['disable_activity_check'] = utils.str2bool(cfg.get('disable_activity_check', 'False'))
    params['disable_unexpected_clipping_check'] = utils.str2bool(cfg.get('disable_unexpected_clipping_check', 'False'))

    params['single_speaker_clean'] = utils.str2bool(cfg.get('single_speaker_clean', 'True'))
    params['single_utterance_clean'] = utils.str2bool(cfg.get('single_utterance_clean', 'False'))
    try:
        params['clean_min_length_sec'] = float(cfg.get('clean_min_length_sec', '20'))
    except Exception:
        params['clean_min_length_sec'] = 20.0
    try:
        params['clean_max_length_sec'] = float(cfg.get('clean_max_length_sec', '35'))
    except Exception:
        params['clean_max_length_sec'] = 35.0
    try:
        params['max_clean_length_sec'] = float(cfg.get('max_clean_length_sec', '0'))
    except Exception:
        params['max_clean_length_sec'] = 0.0

    if 'speech_csv' in cfg.keys() and cfg['speech_csv'] != 'None':
        cleanfilenames = pd.read_csv(cfg['speech_csv'])
        cleanfilenames = cleanfilenames['filename']
    else:
        cleanfilenames = []
        for path in Path(clean_dir).rglob('*.wav'):
            cleanfilenames.append(str(path))

    if bool(params.get('shuffle_clean_files', False)):
        shuffle(cleanfilenames)
    # add singing voice to clean speech
    if params['use_singing_data'] == 1:
        all_singing = []
        for path in Path(params['clean_singing']).rglob('*.wav'):
            all_singing.append(str(path))

        if params['singing_choice'] == 1:  # male speakers
            mysinging = [s for s in all_singing if ("male" in s and "female" not in s)]

        elif params['singing_choice'] == 2:  # female speakers
            mysinging = [s for s in all_singing if "female" in s]

        elif params['singing_choice'] == 3:  # both male and female
            mysinging = all_singing
        else:  # default both male and female
            mysinging = all_singing

        shuffle(mysinging)
        if mysinging is not None:
            all_cleanfiles = cleanfilenames + mysinging
    else:
        all_cleanfiles = cleanfilenames

    # add emotion data to clean speech
    if params['use_emotion_data'] == 1:
        all_emotion = []
        for path in Path(params['clean_emotion']).rglob('*.wav'):
            all_emotion.append(str(path))

        shuffle(all_emotion)
        if all_emotion is not None:
            all_cleanfiles = all_cleanfiles + all_emotion
    else:
        if bool(params.get('verbose', False)):
            print('NOT using emotion data for training!')

    # add mandarin data to clean speech
    if params['use_mandarin_data'] == 1:
        all_mandarin = []
        for path in Path(params['clean_mandarin']).rglob('*.wav'):
            all_mandarin.append(str(path))

        shuffle(all_mandarin)
        if all_mandarin is not None:
            all_cleanfiles = all_cleanfiles + all_mandarin
    else:
        if bool(params.get('verbose', False)):
            print('NOT using non-english (Mandarin) data for training!')

    params['cleanfilenames'] = all_cleanfiles
    params['num_cleanfiles'] = len(params['cleanfilenames'])

    # Decide how many pairs to synthesize.
    # Default behavior: synthesize ONE noisy pair per clean file in train_clean.
    fi_start = params.get('_cfg_fileindex_start', None)
    fi_end = params.get('_cfg_fileindex_end', None)
    n_clean = int(params.get('num_cleanfiles', 0) or 0)

    if fi_start is None and fi_end is None:
        # Default: all clean files
        params['fileindex_start'] = 0
        params['fileindex_end'] = max(-1, n_clean - 1)
        params['num_files'] = max(0, n_clean)
    else:
        # Partial ranges are allowed: missing end -> till last clean; missing start -> from 0
        if fi_start is None:
            fi_start = 0
        if fi_end is None:
            fi_end = max(-1, n_clean - 1)
        fi_start = int(max(0, fi_start))
        fi_end = int(min(fi_end, max(-1, n_clean - 1)))
        params['fileindex_start'] = int(fi_start)
        params['fileindex_end'] = int(fi_end)
        params['num_files'] = int(max(0, fi_end - fi_start + 1))

    # Resume: continue after existing outputs instead of restarting.
    params['append_train_lst'] = False
    params['clean_index_start'] = int(params['fileindex_start'])
    if bool(params.get('resume_enable', True)):
        resume_at = _compute_resume_start(params)
        if resume_at > int(params['fileindex_start']):
            params['fileindex_start'] = int(resume_at)
            params['clean_index_start'] = int(resume_at)
            params['append_train_lst'] = True

    # Final, user-facing summary
    print('Number of files to be synthesized:', int(max(0, int(params['fileindex_end']) - int(params['fileindex_start']) + 1)))

    if bool(params.get('single_speaker_clean', True)):
        by_spk = {}
        for p in params['cleanfilenames']:
            spk = _infer_speaker_id_from_path(p)
            by_spk.setdefault(spk, []).append(p)
        for spk in by_spk.keys():
            shuffle(by_spk[spk])
        params['cleanfiles_by_speaker'] = by_spk
        params['clean_speaker_ids'] = list(by_spk.keys())
        shuffle(params['clean_speaker_ids'])
        params['clean_speaker_cursors'] = {}

    # Legacy noise_dir listing (only used when NOT using multi-source noise)
    if not bool(params.get('use_multi_noise', False)):
        # If there are .wav files in noise_dir directory, use those
        # If not, that implies that the noise files are organized into subdirectories by type,
        # so get the names of the non-excluded subdirectories
        if 'noise_csv' in cfg.keys() and cfg['noise_csv'] != 'None':
            noisefilenames = pd.read_csv(cfg['noise_csv'])
            noisefilenames = noisefilenames['filename']
        else:
            noisefilenames = glob.glob(os.path.join(noise_dir, params['audioformat']))

        if len(noisefilenames) != 0:
            shuffle(noisefilenames)
            params['noisefilenames'] = noisefilenames
        else:
            noisedirs = glob.glob(os.path.join(noise_dir, '*'))
            if cfg['noise_types_excluded'] != 'None':
                dirstoexclude = cfg['noise_types_excluded'].split(',')
                for dirs in dirstoexclude:
                    noisedirs.remove(dirs)
            shuffle(noisedirs)
            params['noisedirs'] = noisedirs

    sources = {}
    names = []
    weights = []

    noise_sources_cfg = _parse_csv_strings(cfg.get('noise_sources', 'online_wham_noise_tr,online_musan_noise_free_sound,online_esc50_audio,self_market'))
    noise_weights_cfg = _parse_csv_floats(cfg.get('noise_source_weights', '0.25,0.15,0.10,0.50'))
    if noise_sources_cfg and (len(noise_weights_cfg) == len(noise_sources_cfg)):
        names = noise_sources_cfg
        weights = noise_weights_cfg
    else:
        names = noise_sources_cfg

    base_dir = os.path.dirname(__file__)
    noisy_online_root = cfg.get('noisy_online_dir', 'datasets/noisy_online')
    noisy_self_root = cfg.get('noisy_self_dir', 'datasets/noisy_self')
    keep_name = cfg.get('noise_keep_name', 'KEEP.txt')

    noisy_online_root = os.path.normpath(os.path.join(base_dir, noisy_online_root))
    noisy_self_root = os.path.normpath(os.path.join(base_dir, noisy_self_root))

    sources.update(_collect_noise_sources_from_keep_lists(noisy_online_root, prefix='online', keep_name=str(keep_name)))
    sources.update(_collect_noise_sources_from_keep_lists(noisy_self_root, prefix='self', keep_name=str(keep_name)))

    for k in list(sources.keys()):
        if sources[k]:
            shuffle(sources[k])

    params['noise_sources'] = sources
    params['noise_source_names'] = [n for n in names if sources.get(n, [])]
    if weights and len(weights) == len(names):
        kept_w = []
        for i, n in enumerate(names):
            if sources.get(n, []):
                kept_w.append(float(weights[i]))
        params['noise_source_weights'] = kept_w
    else:
        params['noise_source_weights'] = []

    # rir
    myrir = []
    mychannel = []
    myt60 = []
    if bool(params.get('clean_apply_rir', True)) or bool(params.get('noise_apply_rir', False)):
        temp = pd.read_csv(params['rir_table_csv'], skiprows=[1], sep=',', header=None,
                           names=['wavfile', 'channel', 'T60_WB', 'C50_WB', 'isRealRIR'])
        temp.keys()

        rir_wav = temp['wavfile'][1:]  # 115413
        rir_channel = temp['channel'][1:]
        rir_t60 = temp['T60_WB'][1:]
        rir_isreal = temp['isRealRIR'][1:]

        rir_wav2 = [w.replace('\\', '/') for w in rir_wav]
        rir_channel2 = [w for w in rir_channel]
        rir_t60_2 = [w for w in rir_t60]
        rir_isreal2 = [w for w in rir_isreal]

        lower_t60 = params['lower_t60']
        upper_t60 = params['upper_t60']

        if params['rir_choice'] == 1:  # real 3076 IRs
            real_indices = [i for i, x in enumerate(rir_isreal2) if x == "1"]

            chosen_i = []
            for i in real_indices:
                if (float(rir_t60_2[i]) >= lower_t60) and (float(rir_t60_2[i]) <= upper_t60):
                    chosen_i.append(i)

            myrir = [rir_wav2[i] for i in chosen_i]
            mychannel = [rir_channel2[i] for i in chosen_i]
            myt60 = [rir_t60_2[i] for i in chosen_i]

        elif params['rir_choice'] == 2:  # synthetic 112337 IRs
            synthetic_indices = [i for i, x in enumerate(rir_isreal2) if x == "0"]

            chosen_i = []
            for i in synthetic_indices:
                if (float(rir_t60_2[i]) >= lower_t60) and (float(rir_t60_2[i]) <= upper_t60):
                    chosen_i.append(i)

            myrir = [rir_wav2[i] for i in chosen_i]
            mychannel = [rir_channel2[i] for i in chosen_i]
            myt60 = [rir_t60_2[i] for i in chosen_i]

        elif params['rir_choice'] == 3:  # both real and synthetic
            all_indices = [i for i, x in enumerate(rir_isreal2)]

            chosen_i = []
            for i in all_indices:
                if (float(rir_t60_2[i]) >= lower_t60) and (float(rir_t60_2[i]) <= upper_t60):
                    chosen_i.append(i)

            myrir = [rir_wav2[i] for i in chosen_i]
            mychannel = [rir_channel2[i] for i in chosen_i]
            myt60 = [rir_t60_2[i] for i in chosen_i]

        else:  # default both real and synthetic
            all_indices = [i for i, x in enumerate(rir_isreal2)]

            chosen_i = []
            for i in all_indices:
                if (float(rir_t60_2[i]) >= lower_t60) and (float(rir_t60_2[i]) <= upper_t60):
                    chosen_i.append(i)

            myrir = [rir_wav2[i] for i in chosen_i]
            mychannel = [rir_channel2[i] for i in chosen_i]
            myt60 = [rir_t60_2[i] for i in chosen_i]

    params['myrir'] = myrir
    params['mychannel'] = mychannel
    params['myt60'] = myt60

    # Synthesize (single process or multi-process)
    n_start = int(params.get('fileindex_start', 0) or 0)
    n_end = int(params.get('fileindex_end', -1) or -1)
    total_target = int(max(0, n_end - n_start + 1))

    workers = int(params.get('num_workers', 1) or 1)
    if workers <= 0:
        try:
            workers = int(os.cpu_count() or 1)
        except Exception:
            workers = 1

    # One-line runtime info (helps verify whether multiprocessing is active)
    try:
        print(f"Worker mode: workers={workers} chunk={int(params.get('worker_chunk_size', 4) or 4)}")
    except Exception:
        pass

    train_list_file = os.path.join(os.path.dirname(__file__), 'train.lst')
    open_mode = 'a' if bool(params.get('append_train_lst', False)) else 'w'

    if total_target <= 0:
        results = []
    elif workers <= 1:
        # Fall back to original single-process generator
        clean_source_files, clean_clipped_files, clean_low_activity_files, \
        noise_source_files, noise_clipped_files, noise_low_activity_files = main_gen(params)
        results = None
    else:
        # Multi-process synthesis
        show_progress = bool(params.get('show_progress', True))
        pbar = _progress_iter(total=total_target, initial=0, desc=f'Synthesize({workers}w)') if show_progress else None

        # Minimize what is sent to workers.
        # NOTE: keep params['cfg'] because audiolib.segmental_snr_mixer expects it.
        worker_params = dict(params)
        worker_params.pop('args', None)

        ctx = mp.get_context('spawn')
        chunksz = int(max(1, int(params.get('worker_chunk_size', 4) or 4)))
        results = []
        with ctx.Pool(processes=int(workers), initializer=_mp_init_worker, initargs=(worker_params,)) as pool:
            with open(train_list_file, open_mode) as lst:
                for out in pool.imap_unordered(_synthesize_one_fileid, range(n_start, n_end + 1), chunksize=chunksz):
                    if out is None:
                        continue
                    fid, noisypath, cleanpath, dur_sec = out
                    lst.write(' '.join((noisypath, cleanpath, f'{dur_sec:.6f}')) + '\n')
                    results.append(out)
                    if pbar is not None:
                        try:
                            pbar.update(1)
                        except Exception:
                            pass

        if pbar is not None:
            try:
                pbar.close()
            except Exception:
                pass

    # Optional logging (can be expensive for very large runs)
    if bool(params.get('write_logs', False)):
        if results is None:
            # Only available in single-process mode
            log_dir = utils.get_dir(cfg, 'log_dir', 'Logs')

            utils.write_log_file(log_dir, 'source_files.csv', clean_source_files + noise_source_files)
            utils.write_log_file(log_dir, 'clipped_files.csv', clean_clipped_files + noise_clipped_files)
            utils.write_log_file(log_dir, 'low_activity_files.csv', \
                                 clean_low_activity_files + noise_low_activity_files)

            total_clean = len(clean_source_files) + len(clean_clipped_files) + len(clean_low_activity_files)
            total_noise = len(noise_source_files) + len(noise_clipped_files) + len(noise_low_activity_files)
            pct_clean_clipped = round(len(clean_clipped_files) / total_clean * 100, 1)
            pct_noise_clipped = round(len(noise_clipped_files) / total_noise * 100, 1)
            pct_clean_low_activity = round(len(clean_low_activity_files) / total_clean * 100, 1)
            pct_noise_low_activity = round(len(noise_low_activity_files) / total_noise * 100, 1)

            print("Of the " + str(total_clean) + " clean speech files analyzed, " + \
                  str(pct_clean_clipped) + "% had clipping, and " + str(pct_clean_low_activity) + \
                  "% had low activity " + "(below " + str(params['clean_activity_threshold'] * 100) + \
                  "% active percentage)")
            print("Of the " + str(total_noise) + " noise files analyzed, " + str(pct_noise_clipped) + \
                  "% had clipping, and " + str(pct_noise_low_activity) + "% had low activity " + \
                  "(below " + str(params['noise_activity_threshold'] * 100) + "% active percentage)")


if __name__ == '__main__':
    main_body()