"""C2 phase regularization for the v2 Qp finite-element enthalpy model.

The audited material coefficients and their explicit source extensions are
inherited from :mod:`code.esl.materials`; that v1 module remains unchanged.
Only the numerical phase fraction changes from cubic to quintic. Temperatures
are never clipped into a validity window. For zirconium the assembled solid /
liquid model accepts 1790--2200 K, including the initial dark-surface radiation
cooling below 1800 K; the source solid laws cover that small interval.

``enthalpy`` / ``h`` / ``mass_enthalpy`` return J/kg, while ``H`` returns
J/m3. ``cp`` / ``hprime`` include regularized latent heat and ``dH`` /
``Hprime`` equal rho*cp. The C2 statement concerns the phase fraction only:
the inherited named material endpoint extensions need not be C2.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import Polynomial

from ..esl.materials import (
    ConstantMaterial as _CubicConstantMaterial,
    ZirconiumMaterial as _CubicZirconiumMaterial,
    _scalar_or_array,
)


class _QuinticPhase:
    """Monotone C2 phase fraction with delta_T the *total* band width."""

    phase_regularization = "quintic_C2"

    def liquid_fraction(self, T):
        a = self.check_temperature(T)
        fraction = np.zeros_like(a)
        fraction[a >= self._Tb] = 1.0
        active = (a > self._Ta) & (a < self._Tb)
        xi = (a[active] - self._Ta) / self.delta_T
        # Complement on the upper half avoids cancellation near f=1.
        lower_half = xi <= 0.5
        z = np.where(lower_half, xi, 1.0-xi)
        low_fraction = z*z*z*(10.0 + z*(-15.0 + 6.0*z))
        fraction[active] = np.where(lower_half, low_fraction, 1.0-low_fraction)
        return _scalar_or_array(fraction, T)

    def fraction_derivative(self, T):
        a = self.check_temperature(T)
        derivative = np.zeros_like(a)
        active = (a > self._Ta) & (a < self._Tb)
        xi = (a[active] - self._Ta) / self.delta_T
        derivative[active] = 30.0*xi*xi*(1.0-xi)*(1.0-xi)/self.delta_T
        return _scalar_or_array(derivative, T)

    def fraction_second_derivative(self, T):
        a = self.check_temperature(T)
        derivative = np.zeros_like(a)
        active = (a > self._Ta) & (a < self._Tb)
        xi = (a[active] - self._Ta) / self.delta_T
        derivative[active] = 60.0*xi*(1.0-xi)*(1.0-2.0*xi)/(self.delta_T**2)
        return _scalar_or_array(derivative, T)

    def h(self, T):
        """Mass enthalpy [J/kg], with the inherited reference convention."""
        return self.enthalpy(T)

    mass_enthalpy = h

    def H(self, T):
        """Volumetric enthalpy [J/m3]."""
        return _scalar_or_array(self.rho*np.asarray(self.enthalpy(T)), T)

    volumetric_enthalpy = H

    def hprime(self, T):
        """Derivative of mass enthalpy [J/(kg K)]."""
        return self.cp(T)

    def Hprime(self, T):
        """Derivative of volumetric enthalpy [J/(m3 K)]."""
        return self.dH(T)


class ZirconiumMaterial(_QuinticPhase, _CubicZirconiumMaterial):
    """Audited pure-Zr laws with quintic phase and consistent sensible heat.

    Defaults are delta_T=10 K, emissivity=0.3 and solid_k_extension='endpoint'.
    rho=6100 kg/m3, Tm=2128 K and L=20920/0.091224 J/kg remain the audited
    choices. The JANAF source uncertainty is +/-6300 J/mol (confidence level
    unspecified).
    Source JANAF Tm=2125 K and selected ESL Tm=2128 K remain distinguished.

    The parent sensible_cp and conductivity call self.liquid_fraction; the
    parent cp and enthalpy call the overridden phase methods. The sensible
    integral is precomputed in scaled band coordinates and split at 2125 K.
    Above 2125 K it is a polynomial primitive of the unchanged constitutive
    law. Below 2125 K the sole rational Shomate term uses a bounded binomial
    expansion through power 16. The bound concerns integration truncation,
    rather than a different material law or an additional cp endpoint freeze.
    """

    _inverse_square_order = 16

    def __init__(self, delta_T=10.0, emissivity=0.3,
                 solid_k_extension="endpoint"):
        # The inherited constructor calls _blended_integral once. Until the
        # cache exists that call uses its original Gauss rule; all subsequent
        # enthalpy evaluations use the scaled primitives below.
        super().__init__(delta_T, emissivity, solid_k_extension)
        self._prepare_sensible_primitive()
        self._band_end_sensible = self._band_start_sensible+float(
            self._blended_integral(self._Tb))

    def _prepare_sensible_primitive(self):
        ta, delta = self._Ta, self.delta_T
        split = min(max((2125.0-ta)/delta, 0.0), 1.0)
        self._primitive_split_xi = split
        self._primitive_low = None
        self._primitive_low_at_split = 0.0
        self.primitive_sensible_cp_truncation_bound_J_kgK = 0.0
        self.primitive_enthalpy_truncation_bound_J_kg = 0.0
        self._primitive_low_cp = None
        if split > 0:
            # t=T/1000 = Ta/1000+(delta/1000)*xi. The polynomial
            # terms are represented directly in xi, never in high powers T.
            t = Polynomial([ta/1000.0, delta/1000.0])
            A, B, C, D, E = self._shomate
            solid = (A+B*t+C*t*t+D*t*t*t)/self.M
            order = self._inverse_square_order
            ratio = delta/ta
            coefficients = np.array([(-1.0)**n*(n+1)*ratio**n
                                     for n in range(order+1)])
            inverse_square = Polynomial(coefficients)*(E*(1000.0/ta)**2/self.M)
            solid = solid+inverse_square
            xi = Polynomial([0., 1.])
            phase = 10*xi**3-15*xi**4+6*xi**5
            liquid = Polynomial([(39.72-.00742*(ta-self.Tm))/self.M,
                                 -.00742*delta/self.M])
            sensible = solid+phase*(liquid-solid)
            self._primitive_low_cp = sensible.coef
            self._primitive_low = (delta*sensible.integ()).coef
            self._primitive_low_at_split = float(
                np.polynomial.polynomial.polyval(split, self._primitive_low))
            # For z=(T-Ta)/Ta in [0,r], the omitted inverse-square
            # series tail is bounded by sum_{n=N+1}^infty (n+1)r^n.
            # Because 0<=1-f<=1, this also bounds the mixed cp error.
            r = ratio*split
            tail = r**(order+1)*((order+2)-(order+1)*r)/(1-r)**2
            cp_bound = abs(E)*(1000.0/ta)**2/self.M*tail
            self.primitive_sensible_cp_truncation_bound_J_kgK = float(cp_bound)
            self.primitive_enthalpy_truncation_bound_J_kg = float(delta*split*cp_bound)
        # The upper primitive uses v=xi-split, so evaluating its increment
        # never subtracts two close antiderivative values at the endpoint.
        xi = Polynomial([split, 1.])
        phase = 10*xi**3-15*xi**4+6*xi**5
        solid = float(self._solid_cp_formula(2125.0))
        start_T = ta+delta*split
        liquid = Polynomial([(39.72-.00742*(start_T-self.Tm))/self.M,
                             -.00742*delta/self.M])
        sensible = solid+phase*(liquid-solid)
        self._primitive_high_cp = sensible.coef
        self._primitive_high = (delta*sensible.integ()).coef

    def _blended_integral(self, upper):
        if not hasattr(self, "_primitive_high"):
            return super()._blended_integral(upper)
        a = np.asarray(upper, dtype=float)
        # Preserve the inherited private helper's behavior on requests
        # outside its usual phase-band domain; production enthalpy calls
        # this helper only inside the declared band or at its upper endpoint.
        if np.any((a < self._Ta) | (a > self._Tb)):
            return super()._blended_integral(upper)
        xi = (a-self._Ta)/self.delta_T
        low = xi <= self._primitive_split_xi
        result = np.empty_like(xi)
        if self._primitive_low is None:
            result[low] = 0.0
        else:
            result[low] = np.polynomial.polynomial.polyval(xi[low], self._primitive_low)
        result[~low] = self._primitive_low_at_split+np.polynomial.polynomial.polyval(
            xi[~low]-self._primitive_split_xi, self._primitive_high)
        return result


class ConstantMaterial(_QuinticPhase, _CubicConstantMaterial):
    """Synthetic constant sensible coefficients with quintic latent heat.

    The inherited enthalpy subtracts L*f(reference_temperature), preserving
    h(reference_temperature)=0 even when that reference lies in the band.
    """


__all__ = ["ZirconiumMaterial", "ConstantMaterial"]
