"""All-in-One music structure analysis with ONNX Runtime."""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

SR = 44100
FPS = 100
FRAME = 2048
HOP = 441
STEMS = ("bass", "drums", "other", "vocals")
OUTPUTS = ("beat", "downbeat", "boundary", "function")
LABELS = ("start", "end", "intro", "outro", "break", "bridge",
          "inst", "solo", "verse", "chorus")


@lru_cache(maxsize=1)
def _filterbank():
    frequencies = 440 * 2 ** (np.arange(-48, 65) / 12.)
    frequencies = frequencies[(30 <= frequencies) & (frequencies <= 17000)]
    centers = np.unique(np.floor(frequencies * FRAME / SR + 0.5).astype(int))
    bank = np.zeros((FRAME // 2, len(centers) - 2), dtype=np.float32)
    for i, (start, center, end) in enumerate(zip(centers, centers[1:], centers[2:])):
        weights = np.r_[np.linspace(0, 1, center - start, endpoint=False),
                        np.linspace(1, 0, end - center, endpoint=False)].astype(np.float32)
        bank[start:end, i] = weights / weights.sum()
    return bank


def spectrogram(mono):
    """44.1 kHz mono PCM -> [ceil(samples/441), 81] log-magnitude features."""
    mono = np.asarray(mono, dtype=np.float32)
    if mono.ndim != 1 or not mono.size or not np.isfinite(mono).all():
        raise ValueError("expected non-empty, finite mono PCM")
    padded = np.pad(mono, (FRAME // 2, FRAME // 2))
    count = (mono.size + HOP - 1) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP][:count]
    window = np.hanning(FRAME).astype(np.float32)
    bank = _filterbank()
    out = np.empty((count, 81), dtype=np.float32)
    for start in range(0, count, 1024):
        batch = frames[start:start + 1024] * window
        magnitude = np.abs(np.fft.rfft(batch).astype(np.complex64))[:, :-1]
        out[start:start + len(batch)] = np.log10(1 + magnitude @ bank)
    return out


def make_features(stems):
    """Four aligned mono stems [4, samples], ordered bass/drums/other/vocals."""
    stems = np.asarray(stems, dtype=np.float32)
    if stems.ndim != 2 or stems.shape[0] != 4 or stems.shape[1] == 0:
        raise ValueError("expected four aligned mono stems with shape [4, samples]")
    return np.stack([spectrogram(stem) for stem in stems])[None]


def _sigmoid(x):
    return np.exp(-np.logaddexp(0, -np.asarray(x, dtype=np.float32)))


@lru_cache(maxsize=1)
def _intervals():
    count = 60
    while True:
        intervals = np.unique(np.rint(np.geomspace(60 * FPS / 215,
                                                   60 * FPS / 55, count)).astype(int))
        if len(intervals) >= 60:
            return intervals
        count += 1


def _meter_path(meter, obs):
    """Viterbi search for 3/4 and 4/4 meter."""
    lengths = _intervals()
    count = len(lengths)
    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    period = int(lengths.sum())
    starts = (np.arange(meter)[:, None] * period + offsets).ravel()
    ends = starts + np.tile(lengths, meter) - 1
    observed = (np.tile(lengths, meter) + 15) // 16
    lane_of = np.repeat(np.arange(meter * count), np.tile(lengths, meter))
    states = np.arange(meter * period)
    in_window = states - starts[lane_of] < observed[lane_of]
    beat_number = lane_of // count + 1
    categories = np.where(in_window, np.where(beat_number == 1, 2, 1), 0)
    weights = np.exp(-100 * np.abs(lengths[None, :] / lengths[:, None] - 1))
    weights[weights <= np.finfo(float).eps] = 0
    with np.errstate(divide="ignore"):
        transition = np.log(weights / weights.sum(axis=1, keepdims=True))
    previous = np.full(states.size, -math.log(states.size))
    back = np.empty((len(obs), len(starts)), dtype=np.int32)
    end_grid = ends.reshape(meter, count)
    for i, frame in enumerate(obs):
        scores = np.roll(previous[ends].reshape(meter, count), 1, axis=0)
        candidates = scores[:, :, None] + transition[None, :, :]
        best = candidates.argmax(axis=1)
        best_scores = np.take_along_axis(candidates, best[:, None, :], axis=1)[:, 0, :]
        back[i] = np.take_along_axis(np.roll(end_grid, 1, axis=0), best, axis=1).ravel()
        current = np.roll(previous, 1) + frame[categories]
        current[starts] = best_scores.ravel() + frame[categories[starts]]
        previous = current
    state = int(previous.argmax())
    score = float(previous[state])
    path = np.zeros(len(obs), dtype=np.int8)
    for i in range(len(obs) - 1, -1, -1):
        lane = lane_of[state]
        if in_window[state]:
            path[i] = beat_number[state]
        state = int(back[i, lane]) if state == starts[lane] else state - 1
    return score, path


def metrical(beat, downbeat, threshold):
    beat, downbeat = _sigmoid(beat), _sigmoid(downbeat)
    other = np.maximum(beat - downbeat, 1e-8)
    neither = ((1 - beat) + (1 - downbeat)) / 2
    total = other + downbeat + neither
    activations = np.stack((other / total, downbeat / total), axis=1)
    strength = activations.max(axis=1)
    active = np.flatnonzero(strength >= threshold)
    if not active.size:
        return []
    first, last = int(active[0]), int(active[-1]) + 1
    a = activations[first:last]
    obs = np.column_stack(((1 - a.sum(axis=1)) / 15, a))
    obs = np.log(np.maximum(obs, np.finfo(np.float32).tiny).astype(np.float64))
    three, four = _meter_path(3, obs), _meter_path(4, obs)
    path = three[1] if three[0] >= four[0] else four[1]
    result = []
    i = 0
    while i < len(path):
        if not path[i]:
            i += 1
            continue
        start = i
        while i < len(path) and path[i]:
            i += 1
        peak = start + int(strength[first + start:first + i].argmax())
        result.append((first + peak, int(path[peak])))
    return result


def sections(boundary, function):
    boundary = _sigmoid(boundary)
    n = len(boundary)
    peaks = np.zeros(n, dtype=np.float32)
    for i, value in enumerate(boundary):
        if value >= boundary[max(0, i - 48):i + 49].max():
            peaks[i] = value
    bounds = [0]
    radius = 12 * FPS
    i = 0
    while i < n:
        peak = peaks[i]
        if peak <= 0:
            i += 1
            continue
        end = i + 1
        while end < n and peaks[end] == peak:
            end += 1
        center = (i + end - 1) // 2
        window = peaks[max(0, center - radius):center + radius + 1]
        if (center > 0 and peak >= window.max()
                and window.sum(dtype=np.float64) < len(window) * float(peak)):
            bounds.append(center)
        i = end
    bounds.append(n)
    probabilities = np.exp(function - function.max(axis=0, keepdims=True))
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    result = []
    for start, end in zip(bounds, bounds[1:]):
        if end == start:
            continue
        totals = probabilities[:, start:end].sum(axis=1, dtype=np.float64)
        best = int(totals.argmax())
        if best >= 2:
            result.append(dict(start=start / FPS, end=end / FPS, label=LABELS[best],
                               confidence=float(totals[best] / (end - start))))
    return result


class AllInOne:
    """Run the All-in-One ONNX model on CPU."""

    def __init__(self, model, threads=2):
        import onnxruntime as ort

        if threads < 1:
            raise ValueError("threads must be positive")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(model), options,
                                            providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        try:
            self.threshold = float(metadata["threshold_downbeat"])
        except (KeyError, ValueError) as exc:
            raise ValueError("invalid threshold_downbeat model metadata") from exc
        if not 0 < self.threshold < 1:
            raise ValueError("invalid threshold_downbeat model metadata")

    def logits(self, features):
        """Return four named float32 logit arrays for [1, 4, T, 81] features."""
        x = np.ascontiguousarray(features, dtype=np.float32)
        if (x.ndim != 4 or x.shape[:2] != (1, 4) or x.shape[2] == 0
                or x.shape[3] != 81 or not np.isfinite(x).all()):
            raise ValueError("expected finite features with shape [1, 4, T, 81], T > 0")
        time = x.shape[2]
        outputs = dict(zip(OUTPUTS, self.session.run(list(OUTPUTS), {"spectrogram": x})))
        for name, value in outputs.items():
            shape = (1, len(LABELS), time) if name == "function" else (1, time)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("invalid ONNX output: " + name)
        return outputs

    def analyze_features(self, features):
        out = self.logits(features)
        tracks = metrical(out["beat"][0], out["downbeat"][0], self.threshold)
        return dict(beats=[frame / FPS for frame, _ in tracks],
                    downbeats=[frame / FPS for frame, number in tracks if number == 1],
                    beat_positions=[number for _, number in tracks],
                    sections=sections(out["boundary"][0], out["function"][0]))

    def analyze_stems(self, stems):
        return self.analyze_features(make_features(stems))

    def analyze_audio(self, path, device="cpu"):
        return self.analyze_stems(separate_audio(path, device))


def separate_audio(path, device="cpu"):
    """Separate a mono or stereo audio file into four mono stems."""
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    wave, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if not len(wave) or not np.isfinite(wave).all() or wave.shape[1] not in (1, 2):
        raise ValueError("expected non-empty, finite mono or stereo audio")
    if wave.shape[1] == 1:
        wave = np.repeat(wave, 2, axis=1)
    if rate != SR:
        divisor = math.gcd(rate, SR)
        wave = resample_poly(wave, SR // divisor, rate // divisor, axis=0)
    model = get_model("htdemucs").to(device).eval()
    if model.samplerate != SR:
        raise ValueError("unexpected Demucs sample rate")
    mix = torch.from_numpy(np.ascontiguousarray(wave.T)).to(device)
    ref = mix.mean(0)
    mean = ref.mean()
    std = ref.std(unbiased=False if ref.numel() == 1 else True).clamp_min(1e-8)
    with torch.inference_mode():
        sources = apply_model(model, ((mix - mean) / std)[None],
                              shifts=0, split=True, overlap=0.25, device=device)[0]
        sources = sources * std + mean
    return sources[[model.sources.index(name) for name in STEMS]].mean(dim=1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--features", type=Path, help="float NPY [1, 4, T, 81]")
    inputs.add_argument("--stems", type=Path, help="44.1 kHz mono NPY [4, samples]")
    inputs.add_argument("--audio", type=Path, help="mono/stereo audio file (optional Demucs)")
    parser.add_argument("--device", default="cpu", help="Demucs device only")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, help="JSON output; defaults to stdout")
    args = parser.parse_args()
    model = AllInOne(args.model, args.threads)
    if args.features is not None:
        result = model.analyze_features(np.load(args.features, allow_pickle=False))
    elif args.stems is not None:
        result = model.analyze_stems(np.load(args.stems, allow_pickle=False))
    else:
        result = model.analyze_audio(args.audio, args.device)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()
