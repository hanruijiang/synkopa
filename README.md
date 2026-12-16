# Synkopa

Lightweight music structure analysis with the eight-fold Harmonix All-in-One
model. Synkopa returns beats, downbeats, beat positions, and functional
sections with confidence scores.

## Inference

Use Python 3.11 and run commands from the repository root. Inference requires
a local ONNX model (see [Export](#export)) and runs on CPU.

```sh
python -m pip install -r requirements.txt
python -m synkopa_allin1 --model models/allin1.onnx --stems stems.npy --output result.json
python -m synkopa_allin1 --model models/allin1.onnx --features features.npy
```

Stems are aligned mono float PCM at 44,100 Hz, shape `[4, samples]`, ordered
bass, drums, other, vocals. Features have shape `[1, 4, T, 81]` at 100 frames
per second.

Python API:

```python
import numpy as np
from synkopa_allin1 import AllInOne, make_features

model = AllInOne("models/allin1.onnx", threads=2)
stems = np.load("stems.npy", allow_pickle=False)
result = model.analyze_stems(stems)
logits = model.logits(make_features(stems))
```

Logits: beat, downbeat, boundary `[1, T]`; function `[1, 10, T]`.

Results contain `beats`, `downbeats`, `beat_positions` (one-based within each
bar), and `sections`. Timestamps are in seconds. Sections contain `start`,
`end`, `label`, and `confidence` (mean predicted probability of the selected
label). Segments labeled `start` or `end` are omitted, so sections may not
cover the entire timeline.

## Audio files

```sh
python -m pip install -r requirements-audio.txt
python -m synkopa_allin1 --model models/allin1.onnx --audio song.wav --output result.json
```

Mono and stereo formats supported by libsndfile are accepted. HTDemucs
downloads its checkpoint on first use. Use `--device cuda` for GPU source
separation; ONNX inference remains on CPU.

## Export

In a separate Python 3.11 environment:

```sh
python -m pip install -r requirements-export.txt
git clone https://github.com/mir-aidj/all-in-one.git ../all-in-one
git -C ../all-in-one checkout 18e78903c0365147a2c5d4e5e57ebf88cb7d800e
python scripts/export_allin1_onnx.py --upstream ../all-in-one --cache cache --output models/allin1.onnx
```

The exporter downloads eight Harmonix checkpoints from Hugging Face
(revision `379e5fd`). Neighborhood attention uses standard ONNX operators.
NATTEN 0.14.x is optional for native parity checking. The destination model
is written after validation against PyTorch. Export requires network access
and substantial CPU time and memory. Inference memory grows with audio duration.

## Tests

```sh
python -m unittest discover -s tests -v
ALLIN1_MODEL=models/allin1.onnx python -m unittest discover -s tests -v
```

## License

AGPL-3.0-only. See [LICENSE](LICENSE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
