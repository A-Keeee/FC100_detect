"""Deterministic tests for the accelerated window search and latest-frame handoff."""
from contextlib import closing
import os
from threading import Event
from unittest import TestCase, skipUnless
from unittest.mock import patch

import cv2
import numpy as np

import layout
import video_input


class LatestTests(TestCase):
    def test_completed_result_keeps_its_input_and_timing(self):
        def read(*args, **kwargs):
            yield 8, 'img', 12.5

        def finish(image, roof):
            return (image, roof), {'total': 7.5}

        with patch.object(video_input, 'latest_frames', read):
            for async_display in (False, True):
                frames = video_input.latest_detections('sample', False, str.upper, finish,
                                                       async_display=async_display)
                self.assertEqual([f for f in frames if f is not None],
                                 [(8, 'img', 12.5, (('img', 'IMG'), {'total': 7.5}))])

    def test_replaces_pending_without_mixing_frames(self):
        resume, delivered = Event(), Event()

        def read(*args, **kwargs):
            yield 0, 'frame0', .1
            resume.wait(2)
            for i in (1, 2, 3):
                yield i, f'frame{i}', .1 + i
            delivered.set()

        with patch.object(video_input, 'latest_frames', read):
            with closing(video_input.latest_predictions('sample', False, str.upper)) as frames:
                self.assertEqual(next(f for f in frames if f is not None), (0, 'frame0', .1, 'FRAME0'))
                resume.set()
                self.assertTrue(delivered.wait(2))
                self.assertEqual(list(frames), [(3, 'frame3', 3.1, 'FRAME3')])

    def test_inference_error_propagates_and_releases_reader(self):
        released = Event()

        def read(*args, **kwargs):
            try:
                yield 3, 'frame', .1
            finally:
                released.set()

        def predict(frame):
            raise RuntimeError('inference failed')

        with patch.object(video_input, 'latest_frames', read):
            with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                list(video_input.latest_predictions('sample', False, predict))
        self.assertTrue(released.is_set())

    def test_early_close_stops_producer(self):
        stopped = Event()

        def reader(stop):
            yield (0, 'frame')
            stop.wait(2)
            if stop.is_set():
                stopped.set()

        with closing(video_input._latest(reader, join_timeout=None)) as events:
            self.assertEqual(next(f for f in events if f is not None), (0, 'frame'))
        self.assertTrue(stopped.is_set())


@skipUnless(os.environ.get('FC100_BACKEND') == 'jetson' and os.getenv('FC100_FAST_LAYOUT', '1') == '1',
            '需要 Jetson 窗口扩展')
class SearchTests(TestCase):
    def test_ellipse_stats_and_contours_on_nonrectangular_patches(self):
        from _jetson_layout import Search

        image = np.random.default_rng(12).integers(160, 255, (360, 520, 3), np.uint8)
        for x, y, radius in [(120, 150, 45), (351, 87, 16), (420, 265, 60)]:
            cv2.circle(image, (x, y), radius, (12, 12, 12), -1)
        expected = layout.extract_candidates(image, .45)
        actual, _ = Search(image, .45, 8, False).extract(layout.THRESHOLDS)
        self.assertGreaterEqual(len(expected), 3)
        self.assertEqual(len(actual), len(expected))
        for item, row in zip(expected, actual):
            for value, other in zip(vars(item).values(), row):
                np.testing.assert_array_equal(value, other)

    def test_parallel_matches_sequential_and_low_contrast_retry(self):
        from _jetson_layout import Search

        rng = np.random.default_rng(516)
        src = rng.integers(245, 256, (180, 270, 3), np.uint8)
        image = src[:, 3:245]
        for i, value in enumerate([20, 40, 96, 130, 190, 210]):
            cv2.rectangle(image, (10 + 38*i, 50), (25 + 38*i, 65), (value,) * 3, -1)
        # A truncated rectangle must be rejected even when it passes the area test.
        cv2.rectangle(image, (0, 120), (20, 135), (0, 0, 0), -1)
        for threads in (1, 4, 8):
            native = Search(image, .015, threads, True)
            for thresholds in (layout.THRESHOLDS, layout.LOW_CONTRAST_THRESHOLDS):
                extra = []
                reference = layout.extract_candidates(image, alternate_contours=extra, gray_thresholds=thresholds)
                found, alternates = native.extract(thresholds)
                self.assertEqual(len(reference), 4 if thresholds == layout.THRESHOLDS else 6)
                self.assertEqual(len(found), len(reference))
                self.assertEqual(len(alternates), len(extra))
                for expected, actual in zip(reference + extra, found + alternates):
                    for value, other in zip(vars(expected).values(), actual):
                        np.testing.assert_array_equal(value, other)

    def test_cache_is_scoped_to_one_frame(self):
        from predict import load_hatch, read_image, PROJECT

        detect = load_hatch()
        image = read_image(PROJECT / 'examples/test2.png')
        before = detect(image, frame_shape=(1080, 1920))
        blank = detect(np.zeros_like(image), frame_shape=(1080, 1920))
        self.assertIsNone(blank['detection'])
        self.assertIsNotNone(before['detection'])
        self.assertEqual(before, detect(image, frame_shape=(1080, 1920)))
