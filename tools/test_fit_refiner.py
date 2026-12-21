"""Check the v5 and v6 training/rendering bridge without downloads or GPU."""

import importlib.util
import struct
import unittest

import numpy as np
from pack_tract import BASE_SIZE, V5_SIZE, V6_SIZE, extract_base, extract_v5


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class RefinerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fit_refiner
        import torch

        cls.r = fit_refiner
        cls.t = torch

    def test_phone_contrast_matches_only_distinct_voiced_or_unvoiced_phones(self):
        t, r = self.t, self.r
        # A 5 ms timestamp grid maps the two 20 ms student steps to
        # teacher steps 1 and 2, with a frame of context on each side.
        x = t.eye(2).unsqueeze(0).requires_grad_()
        teacher = t.cat((x.detach(), x.detach()), dim=1).roll(1, dims=1)
        times = t.arange(8)[None, :] * 0.005 + 0.02
        speed = t.ones_like(times)
        ids = t.tensor([[1] * 4 + [18] * 4])
        phones = t.nn.functional.one_hot(ids, 20).float()
        correct = r.phone_contrast(x, teacher, times, speed, phones)
        wrong = r.phone_contrast(x.flip(1), teacher, times, speed, phones)
        self.assertLess(correct.item(), 0.001)
        self.assertGreater(wrong.item(), 1)
        for single in (phones[:, :1].expand_as(phones), t.zeros_like(phones)):
            loss = r.phone_contrast(x, teacher, times, speed, single)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(t.isfinite(x.grad).all())
        wrong.backward()
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_speech_critic_separates_the_two_gradient_steps(self):
        t, r = self.t, self.r
        critic = r.SpeechCritic("cpu", width=16)
        x = t.randn(3, 5, 8, requires_grad=True)
        y = t.randn(3, 7, 8, requires_grad=True)
        for _ in range(2):
            before = critic.net[0].weight.detach().clone()
            loss = critic([x, x], [y, y])
            self.assertFalse(t.equal(before, critic.net[0].weight))
            self.assertIsNone(x.grad)
            dgrad = critic.net[0].weight.grad.clone()
            loss.backward()
            self.assertTrue(t.equal(dgrad, critic.net[0].weight.grad))
            self.assertIsNone(y.grad)
            self.assertTrue(t.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
            x.grad = None

    def test_critic_transitions_stay_inside_each_recording(self):
        t, r = self.t, self.r
        critic = r.SpeechCritic("cpu", width=1, transitions=True)
        x = t.tensor([[[1.0], [4.0], [2.0]], [[9.0], [9.0], [9.0]]], requires_grad=True)
        y = t.randn(2, 5, 1, requires_grad=True)
        t.testing.assert_close(
            critic.context([x]), t.tensor([[[4.0, 3.0, -2.0]], [[9.0, 0.0, 0.0]]])
        )
        critic([x], [y]).backward()
        self.assertTrue(t.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertIsNone(y.grad)

    def test_harmonic_motion_requires_continuous_voicing(self):
        t, r = self.t, self.r
        target = t.ones(2, 5, 3)
        target[1] *= 9
        mask = t.ones(2, 5, 1, dtype=t.bool)
        source = t.zeros_like(target)
        # Different steady levels in consecutive clips are not a change.
        self.assertEqual(r.harmonic_motion(source, target, mask).item(), 0)
        source[:, -1] = 0.6
        source.requires_grad_(True)
        loss = r.harmonic_motion(source, target, mask)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertTrue(t.isfinite(source.grad).all())
        mask[:, 2] = False
        self.assertEqual(r.harmonic_motion(source, target, mask).item(), 0)

    def test_harmonic_loss_respects_pitch_and_voicing(self):
        t, r = self.t, self.r
        n = 80
        phase = t.arange(n * 120) * (2 * t.pi * 150 / 24000)

        def signal(a):
            return (
                phase.sin() + a * (phase * 2).sin() + 0.1 * (phase * 3).sin()
            ).unsqueeze(0)

        u = signal(0.75).requires_grad_()
        v = signal(0.25)
        rows = t.zeros(1, n, 145)
        rows[:, :, 56] = 1
        rows[:, :, -1] = 1
        pos = t.arange(n).unsqueeze(0) / 200
        speed = t.ones_like(pos)
        y = r.harmonic_loss(u, v, pos, speed, rows)
        self.assertGreater(y.item(), 0.01)
        y.backward()
        self.assertTrue(t.isfinite(u.grad).all())
        self.assertGreater(u.grad.abs().sum().item(), 0)
        same = r.harmonic_loss(2 * v, v, pos, speed, rows)
        self.assertLess(same.item(), 1e-6)
        for x in (t.zeros_like(u), u):
            self.assertEqual(r.harmonic_loss(x, v, pos, speed, rows * 0).item(), 0)
        self.assertEqual(
            r.harmonic_loss(t.zeros_like(u), v, pos, speed, rows).item(), 0
        )

    def test_export_preserves_base_and_calibration_only_changes_final_projection(self):
        base = struct.pack("<4sIBBH", b"TTSO", 4, 2, 8, 160) + bytes(BASE_SIZE - 12)
        net = self.r.Refiner()
        raw = self.r.export(net, base, 0.55)
        tuned = self.r.export(net, base, 0.55, (0.2, 0.8, 0.6, 0.25, 0.2))
        self.assertEqual(len(tuned), V5_SIZE)
        self.assertEqual(extract_base(tuned), base)
        self.assertEqual(raw[:-4352], tuned[:-4352])
        self.assertAlmostEqual(struct.unpack_from("<f", tuned, BASE_SIZE)[0], 0.55)
        a, b = [np.frombuffer(x[-4352:], "<f4").reshape(2, 544) for x in (raw, tuned)]
        np.testing.assert_allclose(b[:, 256:512], a[:, 256:512] * 0.25)
        np.testing.assert_allclose(b[1, 512:], a[1, 512:] + np.log(0.2), rtol=1e-6)
        self.assertRaises(ValueError, self.r.export, net, raw)
        self.assertRaises(ValueError, self.r.export, net, base, float("nan"))

    def test_detail_measures_noise_between_harmonics(self):
        t, r = self.t, self.r
        phase = t.arange(12000) * (2 * t.pi * 200 / 24000)
        # Anchor the period with the first three harmonics so that the
        # pitch tracker cannot lock onto a side peak of the isolated H21.
        core = phase.sin() + 0.5 * (2 * phase).sin() + 0.3 * (3 * phase).sin()
        voice = core + 0.15 * (phase * 21).sin()
        both = t.stack([voice, voice + 0.08 * (phase * 21.5).sin()])
        both.requires_grad_()
        features, reliable = r.harmonic_features(both, detail=True)
        self.assertTrue(reliable[:, 20].all())
        # H1 ratios, then four columns per band. Adding a tone halfway
        # between H21 and H22 raises the 3.5-5.5 kHz floor only.
        changes = features[1, 20] - features[0, 20]
        self.assertLess(abs(float(changes[7].detach())), 0.02)
        self.assertGreater(float(changes[8].detach()), 1.0)
        self.assertLess(float(changes[9].detach()), -1.0)
        changes[9].backward()
        self.assertTrue(t.isfinite(both.grad).all())

    def test_perceptual_anchor_and_style(self):
        t = self.t
        mapping = t.arange(40).float()[None] / 200
        speed = t.ones_like(mapping)

        def features(x):
            return [x.reshape(1, 10, 4)] * 3

        def loss(x, y, **kwargs):
            return self.r.perceptual(features, x, y, mapping, speed, **kwargs)

        x = t.randn(40, requires_grad=True)
        y = x.detach() + 0.15
        baseline = loss(x, y)
        anchored = loss(x, y, source=x.detach(), preserve=1.0)
        t.testing.assert_close(baseline, anchored)
        self.assertGreater(loss(x, y, source=y, preserve=1.0), baseline)
        styled = loss(x, y, style=1.0)
        self.assertGreater(styled, baseline)
        styled.backward()
        self.assertTrue(t.isfinite(x.grad).all())

    def test_second_refiner_uses_complete_first_pass(self):
        r = self.r
        v4 = struct.pack("<4sIBBH", b"TTSO", 4, 2, 8, 160) + bytes(BASE_SIZE - 12)
        v5 = r.export(r.Refiner(), v4, 0.54)
        net = r.Refiner(r.DETAIL_DIM)
        v6 = r.export(net, v5, 0.42, (0.24, 0.63, 0.7, 0.4, 0.15))
        self.assertEqual(len(v6), V6_SIZE)
        self.assertEqual(extract_v5(v6), v5)
        self.assertEqual(extract_base(v6), v4)
        self.assertAlmostEqual(struct.unpack_from("<f", v6, V5_SIZE)[0], 0.42)
        self.assertRaises(ValueError, r.export, net, v4)
        self.assertRaises(ValueError, r.export, net, v5[:-1])
        bad_mix = bytearray(v5)
        struct.pack_into("<f", bad_mix, BASE_SIZE, float("nan"))
        self.assertRaises(ValueError, r.export, net, bad_mix)

    def test_packed_forward_matches_export_and_trains_float_weights(self):
        t, r = self.t, self.r
        net = r.Refiner()
        base = struct.pack("<4sIBBH", b"TTSO", 4, 2, 8, 160) + bytes(BASE_SIZE - 12)
        calibration = (0.15, 0.99, 0.61, 0.26, 0.18)
        x = t.randn(2, 8, 304)
        with t.no_grad():
            net.stem.weight[0].zero_()
        original = net.stem.weight.detach().clone()
        data = r.export(net, base, 0.55, calibration)
        logits = r.packed_forward(net, x)
        scale, offset = (
            t.as_tensor(a, dtype=t.float32)
            for a in r.projection_calibration(*calibration)
        )
        actual = logits * scale + offset
        # Reconstruct a second network directly from the browser payload.
        restored = r.Refiner()
        cursor = BASE_SIZE + 4

        def read(shape, fmt="<f4"):
            nonlocal cursor
            a = np.frombuffer(data, fmt, int(np.prod(shape)), cursor)
            cursor += a.nbytes
            return t.from_numpy(a.copy()).reshape(shape)

        residuals = {b.pw2: b.gamma for b in restored.blocks}
        with t.no_grad():
            for layer in restored.modules():
                if isinstance(layer, t.nn.Linear):
                    q = read(layer.weight.shape, "i1")
                    layer.weight.copy_(q * read((layer.out_features, 1)))
                    layer.bias.copy_(read(layer.bias.shape))
                elif isinstance(layer, (t.nn.LayerNorm, t.nn.Conv1d)):
                    layer.weight.copy_(read(layer.weight.shape))
                    layer.bias.copy_(read(layer.bias.shape))
                if layer in residuals:
                    residuals[layer].copy_(read(residuals[layer].shape))
        self.assertEqual(cursor, len(data))
        t.testing.assert_close(actual, restored(x), atol=1e-6, rtol=1e-5)
        actual.square().mean().backward()
        self.assertTrue(t.equal(net.stem.weight, original))
        for layer in (net.stem, net.blocks[0].pw1, net.head):
            self.assertTrue(t.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0.0)

    def test_refinement_is_conditioned_on_the_tract_and_preserves_silence(self):
        t = self.t
        window = t.hann_window(480)
        net = self.r.Refiner()
        x = t.randn(2, 120 * 24) * 0.03
        x[1] = 0
        c = t.zeros(2, 24, 48)
        audio, *_ = self.r.refine(net, x, c, window, 0)
        t.testing.assert_close(audio, x, rtol=1e-5, atol=1e-6)
        audio, _, _, g, _ = self.r.refine(net, x, c, window)
        self.assertEqual(tuple(audio.shape), tuple(x.shape))
        self.assertEqual(float(audio[1].detach().abs().max()), 0)
        c[:, :, 3] = 1
        other = self.r.refine(net, x, c, window)[3]
        self.assertGreater(float((other - g).detach().abs().max()), 1e-5)

    def test_vowel_motion_requires_continuous_valid_vowel(self):
        t = self.t
        n = 28
        gain = t.zeros(1, n, 256, requires_grad=True)
        source = t.ones(1, n + 1, 257)
        target = source.clone()
        target[:, 15:, :48] *= 3
        pos = t.arange(n, dtype=t.float32)[None, :]
        valid = t.ones_like(pos)
        vowels = t.zeros(1, n, 16)
        vowels[:, :, 0] = 1

        def loss(ref, extent=True):
            return self.r.vowel_motion(
                gain, t.zeros_like(gain), source, ref, pos, vowels, valid, extent
            )

        for extent in (False, True):
            value = loss(target, extent)
            self.assertGreater(value.item(), 0)
            grad = t.autograd.grad(value, gain)[0]
            self.assertTrue(t.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)
        # Full-strength logits can predict the right change even if the
        # mixed waveform is too static. Route that error back through playback.
        playback = source.clone().requires_grad_()
        value = self.r.vowel_motion(
            gain, t.zeros_like(gain), source, target, pos, vowels, valid, True, playback
        )
        grad = t.autograd.grad(value, playback)[0]
        self.assertTrue(t.isfinite(grad).all())
        self.assertGreater(grad.abs().max().item(), 0)
        matched = self.r.vowel_motion(
            gain, t.zeros_like(gain), source, target, pos, vowels, valid, True, target
        )
        self.assertLess(matched.item(), value.item())
        # Recording level alone should give no incentive to change motion.
        self.assertAlmostEqual(loss(source * 2).item(), 0, places=6)
        valid[0, 13] = 0
        self.assertEqual(loss(target).item(), 0)
        valid.fill_(1)
        vowels[:, 13:, 0] = 0
        vowels[:, 13:, 1] = 1
        self.assertEqual(loss(target).item(), 0)

    def test_connected_colour_tracks_joins_independently_of_volume(self):
        t = self.t
        n = 48
        ref = t.randn(2, 120 * n) * 0.04
        window = t.hann_window(480)
        mapping = t.arange(n)[None, :].repeat(2, 1) / 200
        rows = t.zeros(2, n, 145)
        rows[:, :, -1] = 1
        rows[:, :24, 56] = 1
        rows[:, 24:, 89] = 1  # vowel into /m/
        speed = t.ones_like(mapping)

        def loss(wave):
            return self.r.connected_colour(wave, ref, mapping, speed, rows, window)

        self.assertLess(loss(ref * 3).item(), 1e-6)
        changed = ref.clone()
        changed[:, 24 * 120 :] *= 0.25
        changed.requires_grad_()
        value = loss(changed)
        self.assertGreater(value.item(), 0.2)
        value.backward()
        self.assertTrue(t.isfinite(changed.grad).all())
        self.assertGreater(changed.grad.abs().max().item(), 0)
        speed.zero_()
        self.assertEqual(loss(changed).item(), 0)
        speed.fill_(1)
        rows.zero_()
        rows[:, :, -1] = rows[:, :, 55] = 1
        self.assertEqual(loss(changed).item(), 0)

    def test_time_aligned_loss_has_finite_gradients(self):
        t = self.t
        net = self.r.Refiner()
        window = t.hann_window(480)
        src = t.randn(2, 120 * 24) * 0.05
        ref = t.randn_like(src) * 0.04
        c = t.randn(2, 24, 48)
        mapping = t.arange(24)[None, :].repeat(2, 1) / 200
        valid = t.ones_like(mapping)
        audio, penalty, smooth, gain, spec = self.r.refine(net, src, c, window)
        loss = self.r.aligned(ref, mapping, valid, valid, window, gain, spec, 1.0)
        (loss + penalty + smooth + audio.abs().mean()).backward()
        self.assertTrue(all(t.isfinite(p.grad).all() for p in net.parameters()))
        self.assertGreater(float(net.head.weight.grad.abs().max()), 0)
        # Neither padding nor an invalid timing map can give a training target.
        zero = self.r.residual_target(spec, spec, mapping * 200, valid * 0)
        self.assertEqual(float(zero.abs().max()), 0)
