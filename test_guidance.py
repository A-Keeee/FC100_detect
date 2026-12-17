from pathlib import Path
from unittest import TestCase, main

import numpy as np

from guidance import Guidance
from window_pnp import TargetPnP


class GuidanceTest(TestCase):
    def setUp(self):
        self.calibration = TargetPnP(Path(__file__).with_name('camera_pnp.yaml'))
        self.guidance = Guidance(self.calibration)

    def frame(self, seq, *, offset=(100, 0), xyz=None, window_detected=False, rmse=1., age=0.):
        center = self.calibration.K[:2, 2] + offset if offset is not None else None
        roof = None if center is None else {
            'corners_xy': (center + [[-120, -50], [120, -50], [120, 50], [-120, 50]]).tolist(),
            'confidence': .8,
        }
        pnp = {
            'status': 'ok' if xyz else 'unavailable', 'reason': 'ok' if xyz else 'window_not_detected',
            'target_center_source': 'windows', 'xyz_body_frd_m': xyz, 'xyz_camera_m': xyz,
            'window_reprojection_rmse_px': rmse,
        }
        timestamp = seq / 30
        window = {} if window_detected or xyz else None
        return self.guidance.update(seq, timestamp, timestamp + age,
                                    {'nacelle': roof, 'detection': window, 'pnp': pnp},
                                    self.calibration.image_size_wh)

    def test_center_and_direction_axes(self):
        for seq, (offset, expected) in enumerate([
            ((3, 4), [0, 0]), ((30, 40), [0, 0]), ((0, 51), [-1, 0]),
            ((0, -100), [1, 0]), ((0, 100), [-1, 0]),
            ((100, 0), [0, 1]), ((-100, 0), [0, -1]),
        ]):
            packet = self.frame(seq, offset=offset)
            self.assertEqual(packet['guidance_mode'], 'direction_only')
            np.testing.assert_allclose(packet['motion_hint_fr'], expected, atol=1e-12)
            self.assertIsNone(packet['xyz_body_frd_m'])

    def test_single_valid_pnp_is_published_immediately(self):
        first = self.frame(1, xyz=[1, 0, 9])
        self.assertTrue(first['pnp_ok'])
        self.assertEqual(first['guidance_mode'], 'pnp')
        self.assertEqual(first['xyz_body_frd_m'], [1, 0, 9])
        self.assertIsNone(first['motion_hint_fr'])
        self.assertEqual(self.frame(3)['guidance_mode'], 'direction_only')
        self.assertEqual(self.frame(5, xyz=[5, 0, 9])['xyz_body_frd_m'], [5, 0, 9])
        missing = self.frame(6, offset=None)
        self.assertEqual(missing['guidance_mode'], 'unavailable')
        self.assertIsNone(missing['motion_hint_fr'])
        self.assertIsNone(missing['xyz_body_frd_m'])

    def test_three_window_hits_suppress_direction_until_a_hit_ages_out(self):
        self.assertEqual(self.frame(0, window_detected=True)['guidance_mode'], 'direction_only')
        invalid_pose = self.frame(3, xyz=[3, 0, 9], rmse=9)
        self.assertEqual(invalid_pose['guidance_mode'], 'direction_only')
        self.assertTrue(invalid_pose['window_detected'])
        self.assertIsNone(self.frame(3, window_detected=True))
        self.assertIsNone(self.frame(2, window_detected=True))
        self.assertEqual(self.frame(6)['guidance_mode'], 'direction_only')
        third_hit = self.frame(9, window_detected=True)
        self.assertEqual(third_hit['guidance_mode'], 'unavailable')
        self.assertEqual(third_hit['pnp_reason'], 'awaiting_current_window_pnp')
        self.assertIsNone(third_hit['motion_hint_fr'])
        self.assertIsNone(third_hit['xyz_body_frd_m'])
        self.assertEqual(self.frame(10)['guidance_mode'], 'direction_only')
        self.assertEqual(self.frame(11, xyz=[11, 0, 9])['xyz_body_frd_m'], [11, 0, 9])
        self.assertEqual(self.frame(12)['guidance_mode'], 'unavailable')
        self.assertEqual(self.frame(13)['guidance_mode'], 'direction_only')

    def test_stale_frames_and_timeout_clear_window_history(self):
        for seq in (0, 1, 3):
            self.frame(seq, window_detected=True)
        self.assertEqual(self.frame(4)['guidance_mode'], 'unavailable')
        self.assertEqual(self.frame(5, xyz=[1, 0, 9], age=.501)['pnp_reason'], 'frame_stale')
        self.assertEqual(self.frame(6)['guidance_mode'], 'direction_only')
        for seq in (7, 8, 9):
            self.frame(seq, window_detected=True)
        expired = self.guidance.expire(.81)
        self.assertFalse(expired['stream_ok'])
        self.assertIsNone(expired['xyz_body_frd_m'])
        self.assertIsNone(self.guidance.expire(.9))
        self.assertEqual(self.frame(10)['guidance_mode'], 'direction_only')


if __name__ == '__main__':
    main()
