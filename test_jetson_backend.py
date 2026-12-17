import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np

import jetson_backend as backend


class PreviewTest(TestCase):
    def test_processing_fps_follows_completed_frames(self):
        from predict import ProcessingFPS

        with patch('predict.perf_counter', side_effect=[0., .25, .5, .75, 1., 1.5, 2., 4.]):
            rate = ProcessingFPS()
            self.assertEqual([rate.tick() for _ in range(7)], [4., 4., 4., 4., 3., 2., .5])

    def test_fps_is_optional_and_top_right(self):
        from predict import annotate

        frame = np.zeros((720, 1280, 3), np.uint8)
        result = {'nacelle': None, 'detection': None}
        self.assertFalse(annotate(frame, result).any())
        marked = annotate(frame, result, fps=12.5)
        self.assertEqual(marked[:100, -240:, 1].max(), 255)
        self.assertFalse(marked[:, :-240].any() or marked[100:].any() or frame.any())
        self.assertIs(annotate(frame, result, fps=12.5, inplace=True), frame)
        np.testing.assert_array_equal(frame, marked)


class JetsonLoaderTest(TestCase):
    def test_raw_and_wrapped_plan(self):
        raw = b'ftrt' + bytes(32)
        self.assertEqual(backend.plan_bytes(raw), raw)
        meta = json.dumps(dict(task='obb', names={0: 'nacelle_roof'}, imgsz=[960, 960])).encode()
        prefix = len(meta).to_bytes(4, 'little')
        self.assertEqual(backend.plan_bytes(prefix + meta + raw), raw)
        with self.assertRaises(ValueError):
            backend.plan_bytes(prefix + meta.replace(b'obb', b'seg') + raw)

    @patch('builtins.print')
    def test_build_and_cache_by_graph_and_device(self, _print):
        def build(command, **kwargs):
            output = next(arg.split('=', 1)[1] for arg in command if arg.startswith('--saveEngine='))
            Path(output).write_bytes(b'plan')
            return backend.subprocess.CompletedProcess(command, 0)

        with TemporaryDirectory() as root, patch.object(backend, 'CACHE', Path(root)), \
                patch.object(backend.subprocess, 'run', side_effect=build) as run:
            graph = Path(root) / 'roof.onnx'
            graph.write_bytes(b'graph')
            first = backend.local_engine(graph, '10.3', 'sm87', '0')
            self.assertEqual(first, backend.local_engine(graph, '10.3', 'sm87', '0'))
            self.assertEqual(run.call_count, 1)
            self.assertNotEqual(first, backend.local_engine(graph, '10.3', 'sm89', '0'))
            self.assertNotEqual(first, backend.local_engine(graph, '10.4', 'sm87', '0'))
            graph.write_bytes(b'updated')
            self.assertNotEqual(first, backend.local_engine(graph, '10.3', 'sm87', '0'))


@skipUnless(os.environ.get('FC100_BACKEND') == 'jetson', '使用 Jetson 的 ./run.sh 执行')
class JetsonInferenceTest(TestCase):
    def test_obb_and_window_on_reference_image(self):
        from predict import FrameDetector, read_image

        detector = FrameDetector(backend.ROOT / 'models/nacelle_roof_fp16.engine')
        image = read_image(backend.ROOT / 'examples/test2.png')
        result = detector.detect(image)
        self.assertGreater(result['nacelle']['confidence'], .8)
        np.testing.assert_allclose(result['detection']['center_xy'], [293.37, 160.01], atol=2)
        self.assertEqual(detector.locate.cuda_resizes, 1)
        self.assertGreater(detector.last_timing_ms['inference'], 0)
        self.assertIsNone(detector.locate(np.zeros((960, 960, 3), np.uint8)))
        self.assertEqual(detector.locate.cuda_resizes, 1)
