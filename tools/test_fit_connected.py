"""Checks for the offline connected speech fit. No encoder download required."""

import importlib.util
import unittest

import fit_connected as fit
import fit_harmonics
from fit_tract_overlay import CHANNELS, HOP, ROOT
from pack_tract import V5_SIZE, V6_SIZE, convert, extract_base, extract_v5


class HarmonicsTests(unittest.TestCase):
    def test_robust_fit_and_clipped_grid(self):
        import numpy as np

        f0 = np.repeat([95, 145, 195, 245], 1000)
        f1 = np.full_like(f0, 310)
        delta = np.tile([2.0, -3.0], (len(f0), 1))
        delta[0] = [200, -500]
        raw = fit_harmonics.fit(f0, f1, delta)
        self.assertEqual(len(raw), 32)
        np.testing.assert_array_equal(np.frombuffer(raw, "i1")[:8], [16, -24] * 4)
        np.testing.assert_array_equal(
            fit_harmonics.basis(np.array([50.0, 120.0, 440.0]), 95, 50),
            [[1, 0, 0, 0], [0.5, 0.5, 0, 0], [0, 0, 0, 1]],
        )
        delta[0] = np.nan
        with self.assertRaises(ValueError):
            fit_harmonics.fit(f0, f1, delta)

    def test_exclude_unreliable_vowel_centres(self):
        import numpy as np

        src = np.ones((4, 5, 4))
        ref = src.copy()
        ref[:, :, 2:] = [4.0, -1.0]
        ref[1, 2, 1] = 0.0
        src[2, 3, 0] += 12.0
        ac = np.tile([106.0, 330.0, 2200.0, 3300.0, 1.0, 0.0], (4, 1))
        data = fit_harmonics.targets(ac, np.array([1.0, 1.0, 1.0, 0.0]), src, ref)
        np.testing.assert_array_equal(data, [[106, 330, 3, -2]])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Training requires PyTorch")
class ConnectedTests(unittest.TestCase):
    def test_harmonic_interpolation(self):
        import torch
        from voiced_loss import harmonic_balance

        grid = torch.arange(32).view(4, 4, 2).float() / 100
        f0 = torch.tensor([50.0, 120.0, 400.0]).view(1, 3, 1)
        f1 = torch.tensor([200.0, 370.0, 800.0]).view(1, 3, 1)
        change = harmonic_balance(f0, f1, grid)
        expected = torch.stack([grid[0, 0], grid[:2, :2].mean((0, 1)), grid[3, 3]])
        torch.testing.assert_close(change[0, :, :1] - change[0, :, 1:3], expected)
        self.assertFalse(change[:, :, 3].any())

    def test_v3_through_v6_resume_the_same_base_weights(self):
        import torch

        raw = (ROOT / "overlays/tract.ttso").read_bytes()
        # Exercise both refiner formats regardless of which one is shipped.
        if raw[4] == 6:
            v6 = raw
        else:
            v6 = b"TTSO\x06\x00\x00\x00" + raw[8:] + bytes(V6_SIZE - V5_SIZE)
        v5 = extract_v5(v6)
        net, head = fit.load_model(raw)
        base = extract_base(raw)
        expanded = convert(base, unpack=True)
        for source in (v5, v6):
            self.assertEqual(convert(source, unpack=True), expanded)
            _, original = fit.pulse.unpack(source)
            self.assertEqual(original, base[: len(original)])
        for source in (v6, v5, base, expanded):
            for model, resumed in zip((net, head), fit.load_model(source)):
                for old, new in zip(model.parameters(), resumed.parameters()):
                    torch.testing.assert_close(old, new, atol=0, rtol=0)
        trunk = fit.base.export(net, 0.38)
        packed = fit.pulse.export(trunk, head)
        self.assertEqual(len(packed), len(base))
        self.assertEqual(packed[:24], base[:24])
        # Recomputing row scales after dequantization can round the last
        # bit of a float32 scale. Check the actual weights used for training.
        for model, resumed in zip((net, head), fit.load_model(packed)):
            for old, new in zip(model.parameters(), resumed.parameters()):
                torch.testing.assert_close(old, new, atol=0, rtol=2e-7)
        for source in (v6, v5, base, expanded):
            for invalid in (source[:-1], source + b"x"):
                with self.assertRaises(ValueError):
                    fit.load_model(invalid)
        with self.assertRaises(ValueError):
            fit.load_model(trunk)

    def test_neighbourhoods_follow_teacher_time_and_ignore_bad_mappings(self):
        import torch

        frames = torch.arange(40, dtype=torch.float32)[None] * 0.005
        speed = torch.ones_like(frames)
        teacher = torch.eye(9)[None]
        student = teacher.roll(-1, dims=1)
        # The second teacher phone is at the start of the student crop.
        speed[:, :11] = 0
        speed[:, 23:] = 0
        aligned = fit.local_distance(student, teacher, frames + 0.020, speed)
        shifted = fit.local_distance(student, teacher, frames, speed)
        self.assertLess(float(aligned), 1e-8)
        self.assertGreater(float(shifted), 0.01)
        self.assertEqual(float(fit.local_distance(student, teacher, frames + 2, speed)), 0)

    def test_voiced_features_match_harmonics_at_different_pitches(self):
        import torch
        from voiced_loss import VoicedLoss

        loss = VoicedLoss("cpu")
        phase = torch.arange(60 * HOP) * (2 * torch.pi / fit.SR)
        p = torch.tensor([126.0, 223.0])[:, None] * phase
        wave = p.sin() + 0.5 * (2 * p).sin() + 0.25 * (3 * p).sin()
        features, confidence = loss.describe(wave)
        self.assertTrue((confidence[:, 4:-4] > 0.95).all())
        expected = torch.tensor([2.0, 4.0]).log().expand(2, 2)
        torch.testing.assert_close(features[:, 4:-4, :2].mean(1), expected, atol=0.035, rtol=0)
        silent, _ = loss.describe(torch.zeros_like(wave))
        self.assertTrue(torch.isfinite(silent).all())
        self.assertEqual(float(loss.distance(silent, features, confidence < 0)), 0)

    def test_formant_contrast_measures_log_amplitude_and_ignores_level(self):
        import torch
        from voiced_loss import VoicedLoss

        loss = VoicedLoss("cpu", holds=True)
        power = torch.zeros(1, 4, len(loss.freq))
        # Both the 3 kHz peak and its upper shoulder fall on exact FFT bins.
        bins = [hz * loss.fft // fit.SR for hz in (3000, 3500)]
        power[0, :3, bins] = torch.tensor([[4.0, 1.0], [40.0, 10.0], [1.0, 4.0]])
        power.requires_grad_()
        contrast = loss.contrast(power)
        self.assertTrue(torch.isfinite(contrast).all())
        self.assertFalse(contrast[0, 3].any())
        measured = contrast[0, :, loss.centres == 3000].flatten()
        expected = torch.tensor([2.0, 2.0, 0.5, 1.0]).log()
        torch.testing.assert_close(measured, expected)
        measured[0].backward()
        self.assertGreater(power.grad[0, 0, bins[0]], 0)
        self.assertLess(power.grad[0, 0, bins[1]], 0)

    def test_held_contrast_follows_f3_and_requires_a_reliable_vowel(self):
        from unittest.mock import patch

        import torch
        from voiced_loss import VoicedLoss

        loss = VoicedLoss("cpu", holds=True)
        # One five-window comparison. The centre is frame 5 in the source
        # and frame 6 in the reference due to the 10 ms alignment shift.
        n = 22
        x = torch.zeros(1, n, CHANNELS)
        x[:, :, 49] = 1
        x[:, :, 56] = 1
        reliable = torch.ones(1, n, 1)
        mapping = (torch.arange(n)[None] + 2) * HOP / fit.SR
        speed = torch.ones_like(mapping)
        audio = torch.zeros(1, n * HOP)
        confidence = torch.ones(1, n // loss.stride + 1)
        # Isolate the new loss from pitch and wide-band terms. Equal and
        # opposite errors at adjacent centres cancel halfway between them.
        src = torch.zeros(*confidence.shape, 10 + len(loss.centres) + 1)
        ref = torch.zeros_like(src)
        src[0, 5, 10:-1] = loss.centres == 2600
        ref[0, 6, 10:-1] = loss.centres == 2800
        src.requires_grad_()

        def measure(f3):
            x[0, 10, 53] = (f3 - 2600) / 600
            descriptors = [(src, confidence), (ref, confidence)]
            with patch.object(loss, "describe", side_effect=descriptors):
                return loss(audio, audio, mapping, speed, x, reliable)

        left = measure(2600)
        self.assertGreater(left.item(), 0)
        left.backward()
        self.assertEqual(torch.count_nonzero(src.grad).item(), 1)
        torch.testing.assert_close(left, measure(2800))
        self.assertEqual(measure(2700).item(), 0)
        self.assertEqual(measure(3200).item(), 0)
        reliable[0, 6] = 0
        self.assertEqual(measure(2600).item(), 0)
        reliable[0, 6] = 1
        x[0, 14, 56:58] = torch.tensor([0.0, 1.0])
        self.assertEqual(measure(2600).item(), 0)

    def test_pitch_motion_tracks_glides_without_matching_register(self):
        import torch
        from voiced_loss import VoicedLoss

        t = torch.arange(12).float()[None, :] * 0.25
        valid = torch.ones(1, 8, dtype=torch.bool)
        compare = VoicedLoss.pitch_motion
        self.assertEqual(compare(t, t + 12, valid).item(), 0)
        self.assertGreater(compare(t, -t, valid).item(), 0)
        self.assertEqual(compare(t, -t, ~valid).item(), 0)
        self.assertEqual(compare(t, t * 12, valid).item(), 0)
        # Check that the sub-sample pitch estimate trains the waveform.
        samples = torch.arange(48 * HOP) / fit.SR
        f0 = 125 + samples * 50
        wave = (2 * torch.pi / fit.SR * f0.cumsum(0)).sin()[None].requires_grad_()
        features, _ = VoicedLoss("cpu").describe(wave, pitch=True)
        notes = features[:, 5:-5, -1]
        self.assertGreater((notes[0, -1] - notes[0, 0]).item(), 0.5)
        loss = compare(
            notes, torch.zeros_like(notes), torch.ones_like(notes[:, 4:], dtype=torch.bool)
        )
        loss.backward()
        self.assertTrue(torch.isfinite(wave.grad).all())
        self.assertGreater(float(wave.grad.abs().sum()), 0)

    def test_phonation_alignment_and_gradients(self):
        import torch
        from voiced_loss import VoicedLoss

        n = 48
        x = torch.zeros(2, n, CHANNELS)
        x[:, :, 49] = 0.85
        x[:, :, 56] = 1
        x[0, :, 51] = -0.65
        time = torch.arange(n * HOP) * (2 * torch.pi * 150 / fit.SR)
        wave = (time.sin() + 0.42 * (2 * time).sin()).repeat(2, 1)
        gain = torch.zeros(2, n, 48, requires_grad=True)
        controls = torch.full((2, n, 16), 0.12, requires_grad=True)
        render = fit.renderer("cpu", phonation=True, width=n)
        y = render(wave, x, gain, controls)
        mapping = (torch.arange(n) * HOP / fit.SR).repeat(2, 1)
        speed = torch.ones_like(mapping)
        reliable = torch.ones(2, n, 1)
        loss = VoicedLoss("cpu", holds=True)
        self.assertEqual(float(loss(y, wave, mapping + 1, speed, x, reliable).detach()), 0.0)
        dist = loss(y, wave, mapping, speed, x, reliable)
        self.assertGreater(float(dist.detach()), 0)
        dist.backward()
        for v in [gain.grad, controls.grad]:
            self.assertTrue(torch.isfinite(v).all())
            self.assertGreater(float(v.abs().sum()), 0)

    def test_vowel_motion_is_local_and_bounded(self):
        import torch
        from voiced_loss import vowel_balance

        x = torch.zeros(2, 48, CHANNELS)
        x[0, :, 49] = 1
        x[0, :32, 56] = 1  # IY
        x[0, 32:, 57] = 1  # short IH
        x[1, :, 55] = 1  # silence
        f0 = torch.full((2, 48, 1), 140.0)
        energy = torch.zeros(2, 48, 257)
        energy[0, :, [5, 30, 55, 85]] = 1
        energy[0, 13:19, 55] = 100
        drive, colour, air, rotation, weight = vowel_balance(energy, x, f0)
        self.assertFalse(rotation.any())
        sweep = f0.clone()
        sweep[0, :32, 0] = torch.linspace(130, 150, 32)
        turn = vowel_balance(energy, x, sweep)[3]
        self.assertTrue((turn[0, 10] < 0).all() and (turn[0, 22] > 0).all())
        self.assertFalse(turn[0, 32:].any())
        self.assertGreater(colour[0, 15, 1], colour[0, 15, 0])
        self.assertGreater(air[0, 15, 0], 1)
        self.assertLessEqual(colour.abs().max(), 0.42)
        self.assertTrue(air.ge(0.65).all() and air.le(2.60).all())
        for value in (drive, colour, air - 1, rotation, weight):
            self.assertFalse(value[0, 32:].any())
            self.assertFalse(value[1].any())
        energy[0, 32:] *= 1e6
        for old, new in zip((drive, colour, air, rotation, weight), vowel_balance(energy, x, f0)):
            torch.testing.assert_close(old, new)

    def test_resynthesis_and_gradients(self):
        import torch

        render = fit.renderer("cpu")
        x = torch.zeros(2, 24, CHANNELS)
        wave = torch.sin(torch.arange(24 * HOP) * 0.043).repeat(2, 1) * 0.15
        wave[1].zero_()
        gain = torch.zeros(2, 24, 48, requires_grad=True)
        controls = torch.zeros(2, 24, 16, requires_grad=True)
        torch.testing.assert_close(render(wave, x, gain, controls), wave, atol=1e-6, rtol=1e-5)
        x[:, :, 49] = 1
        x[:, :, 56] = 1
        y = render(wave, x, gain, controls)
        self.assertEqual(y.shape, wave.shape)
        y.square().sum().backward()
        for v in [gain.grad, controls.grad]:
            self.assertTrue(torch.isfinite(v).all())
            self.assertGreater(float(v[0].abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
