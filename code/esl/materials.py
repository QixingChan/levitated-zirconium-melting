"""Auditable constitutive laws for the idealized zirconium ESL benchmark.

Temperatures are kelvin; ``enthalpy`` is J/kg and ``cp`` is the effective
mass heat capacity, including regularized latent heat. ``dH`` is the
volumetric enthalpy derivative. No temperature is silently clipped into
the model's validity window.
"""

from __future__ import annotations

import numpy as np


_GL_X, _GL_W = np.polynomial.legendre.leggauss(12)


def _scalar_or_array(value, original):
    value = np.asarray(value, dtype=float)
    return float(value) if np.ndim(original) == 0 else value


class _SmoothPhase:
    """C1 smoothstep across a band whose *total* width is delta_T."""

    def check_temperature(self, T):
        a = np.asarray(T, dtype=float)
        if not np.all(np.isfinite(a)):
            raise ValueError("Temperature must be finite.")
        if self.valid_range is not None:
            lo, hi = self.valid_range
            if np.any((a < lo) | (a > hi)):
                raise ValueError(f"Temperature outside model validity [{lo}, {hi}] K.")
        return a

    def liquid_fraction(self, T):
        a = self.check_temperature(T)
        f = np.zeros_like(a)
        f[a >= self._Tb] = 1.0
        active = (a > self._Ta) & (a < self._Tb)
        s = (a[active] - self._Ta) / self.delta_T
        f[active] = s * s * (3.0 - 2.0 * s)
        return _scalar_or_array(f, T)

    def fraction_derivative(self, T):
        a = self.check_temperature(T)
        derivative = np.zeros_like(a)
        active = (a > self._Ta) & (a < self._Tb)
        s = (a[active] - self._Ta) / self.delta_T
        derivative[active] = 6.0 * s * (1.0 - s) / self.delta_T
        return _scalar_or_array(derivative, T)

    def dH(self, T):
        return _scalar_or_array(self.rho * np.asarray(self.cp(T)), T)


class ZirconiumMaterial(_SmoothPhase):
    """Pure-Zr literature laws plus explicitly declared benchmark extensions.

    The assembled benchmark window is 1790--2200 K. Its 1790--1800 K
    solid interval resolves transient radiation cooling of the dark surface
    and lies inside the original solid cp/conductivity source intervals.
    The enthalpy reference remains 1800 K. Solid cp is
    the NIST beta-phase Shomate law, held at its 2125 K endpoint above that
    temperature. Solid conductivity is held at its 2000 K endpoint by
    default, or explicitly extrapolated when ``solid_k_extension`` is
    ``'extrapolate'``. The active liquid-conductivity branch below 2128 K
    is held at its melting-point value. These are modeling extensions,
    not additional measured data. The common solid/liquid rho is likewise
    a fixed-volume modeling approximation.

    Liquid viscosity and surface tension are available only over their
    original 1850--2200 K range, even in a solid part of a requested array.
    A flow caller should evaluate these on its relevant liquid subset.
    """

    M = 0.091224  # kg/mol, NIST Chemistry WebBook
    Tm = 2128.0  # K, Paradis--Rhim (1999) and Ntonti et al. (2024)
    L = 20920.0 / M  # J/kg; JANAF 20.92 kJ/mol at its own Tm=2125 K
    rho = 6100.0  # kg/m^3, liquid reference at Tm used for both phases
    valid_range = (1790.0, 2200.0)
    reference_temperature = 1800.0
    _shomate = (22.00069, 2.211893, 0.410633, 0.705368, 2.927135)

    def __init__(self, delta_T=10.0, emissivity=0.3,
                 solid_k_extension="endpoint"):
        self.delta_T = float(delta_T)
        self.emissivity = float(emissivity)
        if not np.isfinite(self.delta_T) or self.delta_T <= 0:
            raise ValueError("delta_T must be finite and positive.")
        if not np.isfinite(self.emissivity) or not 0 <= self.emissivity <= 1:
            raise ValueError("emissivity must lie in [0, 1].")
        if solid_k_extension not in ("endpoint", "extrapolate"):
            raise ValueError("solid_k_extension must be 'endpoint' or 'extrapolate'.")
        self.solid_k_extension = solid_k_extension
        self._Ta = self.Tm - self.delta_T / 2.0
        self._Tb = self.Tm + self.delta_T / 2.0
        if self._Ta < self.valid_range[0] or self._Tb > self.valid_range[1]:
            raise ValueError("The regularization band must lie in 1790--2200 K.")
        self._band_start_sensible = float(self._solid_integral(self._Ta))
        self._band_end_sensible = self._band_start_sensible + float(
            self._blended_integral(self._Tb))

    @classmethod
    def _solid_cp_formula(cls, T):
        t = np.asarray(T, dtype=float) / 1000.0
        A, B, C, D, E = cls._shomate
        return (A + B*t + C*t*t + D*t*t*t + E/(t*t)) / cls.M

    @classmethod
    def _solid_cp(cls, T):
        # This named 2125 K endpoint extension is part of the model.
        return cls._solid_cp_formula(np.minimum(np.asarray(T), 2125.0))

    @classmethod
    def _solid_primitive(cls, T):
        t = np.asarray(T, dtype=float) / 1000.0
        A, B, C, D, E = cls._shomate
        return 1000.0*(A*t + B*t*t/2 + C*t*t*t/3
                       + D*t*t*t*t/4 - E/t) / cls.M

    @classmethod
    def _solid_integral(cls, T):
        a = np.asarray(T, dtype=float)
        b = np.minimum(a, 2125.0)
        return (cls._solid_primitive(b)
                - cls._solid_primitive(cls.reference_temperature)
                + cls._solid_cp_formula(2125.0)*np.maximum(a-2125.0, 0.0))

    @classmethod
    def _liquid_cp_formula(cls, T):
        return (39.72 - 7.42e-3*(np.asarray(T)-cls.Tm)) / cls.M

    def liquid_cp(self, T):
        a = self.check_temperature(T)
        if np.any(a < 1825.0):
            raise ValueError("Liquid cp correlation requires 1825--2200 K.")
        return _scalar_or_array(self._liquid_cp_formula(a), T)

    @classmethod
    def _liquid_integral(cls, lower, upper):
        x = np.asarray(upper)-cls.Tm
        y = np.asarray(lower)-cls.Tm
        return (39.72*(x-y) - 7.42e-3*(x*x-y*y)/2) / cls.M

    def sensible_cp(self, T):
        a = self.check_temperature(T)
        f = np.asarray(self.liquid_fraction(a))
        result = np.zeros_like(a)
        solid = f < 1.0
        liquid = f > 0.0
        result[solid] += (1.0-f[solid])*self._solid_cp(a[solid])
        result[liquid] += f[liquid]*self._liquid_cp_formula(a[liquid])
        return _scalar_or_array(result, T)

    def cp(self, T):
        effective = (np.asarray(self.sensible_cp(T))
                     + self.L*np.asarray(self.fraction_derivative(T)))
        return _scalar_or_array(effective, T)

    def _quadrature_piece(self, lower, upper):
        upper = np.asarray(upper, dtype=float)
        width = np.maximum(upper-lower, 0.0)
        nodes = lower + width[..., None]*(_GL_X+1.0)/2.0
        # The two intervals split at the solid-cp endpoint; no quadrature
        # interval straddles that derivative change.
        values = self.sensible_cp(nodes)
        return width*np.sum(values*_GL_W, axis=-1)/2.0

    def _blended_integral(self, upper):
        upper = np.asarray(upper, dtype=float)
        split = min(max(2125.0, self._Ta), self._Tb)
        first = self._quadrature_piece(self._Ta, np.minimum(upper, split))
        second = self._quadrature_piece(split, np.maximum(upper, split))
        return first + second

    def enthalpy(self, T):
        a = self.check_temperature(T)
        result = np.empty_like(a)
        solid = a <= self._Ta
        band = (a > self._Ta) & (a < self._Tb)
        liquid = a >= self._Tb
        result[solid] = self._solid_integral(a[solid])
        result[band] = (self._band_start_sensible
                        + self._blended_integral(a[band]))
        result[liquid] = (self._band_end_sensible
                          + self._liquid_integral(self._Tb, a[liquid]))
        result += self.L*np.asarray(self.liquid_fraction(a))
        return _scalar_or_array(result, T)

    @staticmethod
    def _fink_conductivity(T):
        return 8.8527 + 7.0820e-3*T + 2.5329e-6*T*T + 2991.8/T

    def conductivity(self, T):
        a = self.check_temperature(T)
        f = np.asarray(self.liquid_fraction(a))
        result = np.zeros_like(a)
        solid, liquid = f < 1.0, f > 0.0
        st = a[solid]
        if self.solid_k_extension == "endpoint":
            st = np.minimum(st, 2000.0)
        result[solid] += (1.0-f[solid])*self._fink_conductivity(st)
        # Explicit short extension into lower half of the numerical band.
        dt = np.maximum(a[liquid], self.Tm)-self.Tm
        result[liquid] += f[liquid]*(38.151 + .015074*dt - 1.3172e-6*dt*dt)
        return _scalar_or_array(result, T)

    def _check_liquid_transport(self, T):
        a = self.check_temperature(T)
        if np.any(a < 1850.0):
            raise ValueError("Liquid surface tension/viscosity requires 1850--2200 K.")
        return a

    def viscosity(self, T):
        a = self._check_liquid_transport(T)
        return _scalar_or_array(4.83e-3 - 5.31e-6*(a-self.Tm), T)

    def surface_tension(self, T):
        a = self._check_liquid_transport(T)
        return _scalar_or_array(1.459 - 2.44e-4*(a-self.Tm), T)


class ConstantMaterial(_SmoothPhase):
    """Synthetic constant coefficients for Stefan/manufactured benchmarks.

    ``cp`` is the *sensible* constructor coefficient in J/(kg K); the cp
    method returns that coefficient plus L*f'. The default reference is
    0 K (overridable), with no imposed temperature window. eta and gamma
    are synthetic constants, and do not represent zirconium measurements.
    """

    valid_range = None
    M = None

    def __init__(self, cp=1.0, k=1.0, rho=1.0, Tm=0.0, L=0.0,
                 delta_T=1.0, reference_temperature=0.0, emissivity=0.0,
                 eta=1.0, gamma=1.0):
        self._cp, self._k = float(cp), float(k)
        self.rho, self.Tm, self.L = float(rho), float(Tm), float(L)
        self.delta_T = float(delta_T)
        self.reference_temperature = float(reference_temperature)
        self.emissivity = float(emissivity)
        self._eta, self._gamma = float(eta), float(gamma)
        values = (self._cp, self._k, self.rho, self.Tm, self.L, self.delta_T,
                  self.reference_temperature, self.emissivity, self._eta, self._gamma)
        if not np.all(np.isfinite(values)):
            raise ValueError("Material coefficients must be finite.")
        if min(self._cp, self._k, self.rho, self.delta_T, self._eta, self._gamma) <= 0:
            raise ValueError("cp, k, rho, delta_T, eta and gamma must be positive.")
        if self.L < 0 or not 0 <= self.emissivity <= 1:
            raise ValueError("L must be nonnegative and emissivity must lie in [0, 1].")
        self._Ta, self._Tb = self.Tm-self.delta_T/2, self.Tm+self.delta_T/2

    def sensible_cp(self, T):
        a = self.check_temperature(T)
        return _scalar_or_array(np.full_like(a, self._cp), T)

    liquid_cp = sensible_cp

    def cp(self, T):
        return _scalar_or_array(self._cp + self.L*np.asarray(self.fraction_derivative(T)), T)

    def enthalpy(self, T):
        a = self.check_temperature(T)
        f_ref = float(self.liquid_fraction(self.reference_temperature))
        return _scalar_or_array(self._cp*(a-self.reference_temperature)
                               + self.L*(np.asarray(self.liquid_fraction(a))-f_ref), T)

    def conductivity(self, T):
        return _scalar_or_array(np.full_like(self.check_temperature(T), self._k), T)

    def viscosity(self, T):
        return _scalar_or_array(np.full_like(self.check_temperature(T), self._eta), T)

    def surface_tension(self, T):
        return _scalar_or_array(np.full_like(self.check_temperature(T), self._gamma), T)
