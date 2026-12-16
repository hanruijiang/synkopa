import os
from pathlib import Path
import unittest

import numpy as np

from synkopa_allin1 import AllInOne, make_features, metrical, sections, spectrogram


class InferenceTests(unittest.TestCase):
    def test_spectrogram_reference(self):
        mono = ((np.arange(2205) * 73 % 193) - 96).astype(np.float32) / 128
        expected = np.loadtxt(Path(__file__).with_name("spectrogram-reference.txt"))
        np.testing.assert_allclose(spectrogram(mono), expected.reshape(5, 81),
                                   atol=3e-6, rtol=0)
        self.assertEqual(spectrogram(mono[:-1]).shape, (5, 81))
        self.assertEqual(spectrogram(mono[:1]).shape, (1, 81))
        self.assertEqual(make_features(np.stack([mono] * 4)).shape, (1, 4, 5, 81))

    def test_beat_tracking(self):
        beat = np.full(820, -10., dtype=np.float32)
        downbeat = beat.copy()
        expected = []
        for i, frame in enumerate(range(13, 820, 50)):
            indices = np.arange(frame - 3, frame + 4)
            falloff = 0.7 * np.abs(indices - frame)
            beat[indices] = 5 - falloff
            if i % 4 == 0:
                downbeat[indices] = 7 - falloff
            expected.append((frame, i % 4 + 1))
        self.assertEqual(metrical(beat, downbeat, .19), expected)
        self.assertEqual(metrical(np.full(20, -9.), np.full(20, -9.), .19), [])

    def test_sections(self):
        boundary = np.full(3000, -1000., dtype=np.float32)
        boundary[[0, 900, 1600]] = [3, 1, 3]
        function = np.full((10, 3000), -4., dtype=np.float32)
        function[0, :1600] = 4
        function[9, 1600:] = 4
        result = sections(boundary, function)
        self.assertEqual(len(result), 1)
        self.assertEqual((result[0]["start"], result[0]["end"], result[0]["label"]),
                         (16., 30., "chorus"))
        self.assertGreater(result[0]["confidence"], .99)

    @unittest.skipUnless(os.getenv("ALLIN1_MODEL"), "set ALLIN1_MODEL to an exported ONNX file")
    def test_model(self):
        model = AllInOne(os.environ["ALLIN1_MODEL"])
        for frames in (7, 91):
            x = np.zeros((1, 4, frames, 81), dtype=np.float32)
            outputs = model.logits(x)
            self.assertEqual(outputs["function"].shape, (1, 10, frames))
            self.assertIn("sections", model.analyze_features(x))


if __name__ == "__main__":
    unittest.main()
