"""Closed-form checks of the independent force and energy diagnostics."""

import unittest

import numpy as np

from .quartic_diagnosis import AMPLITUDES, STEPS, curvature, estimate, stencil


class DiagnosisTests(unittest.TestCase):
    def test_signed_projection_and_quadrature(self):
        from .quartic_components import directional, paw_terms

        t = AMPLITUDES
        s = t**2
        energy = 5.0 + 11 * s - 32 * s**2 + 135 * s**3
        restoring = t * (11 - 64 * s + 405 * s**2)
        x, y, defect = directional(t, energy, restoring)
        np.testing.assert_allclose([x, y], -32, atol=1e-8)
        np.testing.assert_allclose(defect, -135 * np.diff(s) ** 3 / 2, atol=1e-14)
        np.testing.assert_allclose(
            paw_terms(" PAW double counting   =    10.4    -11.3\n"), [[10.4, -11.3]]
        )

    def test_smooth_quadrature_control(self):
        from .quartic_components import pair_contrast, smooth_error

        t = AMPLITUDES
        restoring = t * (11 - 64 * t**2 + 405 * t**4)
        np.testing.assert_allclose(smooth_error(t, restoring), -135 * np.diff(t**2) ** 3 / 2, atol=1e-15)
        self.assertAlmostEqual(pair_contrast([-4, -4], [-3.97, -3.95], [-3.95, -3.97], 0.1), 4.0)

    def test_polynomial(self):
        t = AMPLITUDES
        axes = np.array([[0.6, 0, 0.8], [0, 0.8, 0.6], [1.0, 0, 0]])
        k = np.array([111.0, 111.0, 35.0])
        forces = []
        for x, y, z in axes:
            r = x * x + y * y
            grad = np.array(
                [
                    x * (2400 * r / 3 - 260 * z * z),
                    y * (2400 * r / 3 - 260 * z * z),
                    z * (-260 * r + 320 * z * z / 3),
                ]
            )
            forces.append(
                t[:, None] * k * [x, y, z]
                + t[:, None] ** 3 * grad
                + 100 * t[:, None] ** 5 * np.array([x, y, z])
            )
        for steps in [STEPS, STEPS[:-1]]:
            fit = estimate(np.array(forces), axes, steps)
            np.testing.assert_allclose(fit["coefficients"], [2400, -260, 320], atol=1e-7)
            self.assertLess(fit["holdout"], 1e-9)
        s = t * t
        e = -20 + 111 * s + 400 * s**2 + 100 * s**3 / 3
        qf, qe = curvature(t, forces[2][:, 0], e)
        np.testing.assert_allclose(qf, 2400 + 600 * (s[:-2] + s[1:-1] + s[2:]) / 3, atol=1e-6)
        np.testing.assert_allclose(qe, qf, atol=2e-5)

    def test_shared_geometry(self):
        l = stencil(STEPS)
        self.assertLess((l @ l.T)[0, 2], 0)
        np.testing.assert_allclose(l @ AMPLITUDES, 0, atol=1e-10)
        np.testing.assert_allclose(l @ AMPLITUDES**3, 6)
