#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "numpy",
# ]
# ///
"""Outer-layer BCS fermion RG: ef diagnostics, pairing, and density-of-states flow."""

import numpy as np
from bcs.distributions import nB, nF
from bcs.keys import Key
from bcs.sector import CouplingSpec, RGSector
from bcs.state import RGState

thetaFunc = lambda x: (np.arctan(1000.0 * x)) / np.pi + 1.0 / 2.0


class efDiag:
    def __init__(self, prsdata: RGState, beta, muf, mf, isBEC=False):
        self.mf = mf
        self.muf = muf
        self.beta = beta
        self.iz0 = 1.0j * np.pi / self.beta
        self.ydata = prsdata
        self.yval = lambda x: self.ydata.value(x)
        self.isBEC = isBEC

    def upd(self, k2):
        self.ekb = k2 / (2.0 * (2.0 * self.mf))
        self.ekf = k2 / (2.0 * self.mf)
        self.ef_muf = self.yval("ef") - self.muf
        if self.isBEC:
            self.eBoson = np.sqrt(
                (self.yval("all") / self.yval("avv"))
                * self.ekb
                * (self.ekb + 2.0 * self.yval("avv") * self.yval("g") * self.yval("rho"))
            )
        self.eBosonThr = self.yval("eb") + self.ekb
        self.rho = 0.0
        if self.isBEC:
            self.rho = self.yval("rho")
        self.eFermi = np.sqrt(
            pow(self.ekf + self.ef_muf, 2) + self.rho * pow(self.yval("h") * self.yval("dfac"), 2)
        )
        self.grho = self.yval("g") * self.yval("rho") * self.yval("avv") if self.isBEC else 0.0
        self.zfactor = np.sqrt(self.yval("all") / self.yval("avv")) if self.isBEC else 1.0

    def gBosonThr(self, z):
        return 1.0 / (z - self.eBosonThr)

    def gBosonBEC(self, z):
        return (self.zfactor * z + pow(self.zfactor, 2) * (self.ekb + self.grho)) / (
            pow(z, 2) - pow(self.eBoson, 2)
        )

    def ResBosBECp(self):
        return (self.zfactor * self.eBoson + pow(self.zfactor, 2) * (self.ekb + self.grho)) / (
            2.0 * self.eBoson
        )

    def ResBosBECm(self):
        return (-1.0 * self.zfactor * self.eBoson + pow(self.zfactor, 2) * (self.ekb + self.grho)) / (
            -2.0 * self.eBoson
        )

    def gFermion(self, z):
        return (z + self.ekf + self.ef_muf) / (pow(z, 2) - pow(self.eFermi, 2))

    def ResFerp(self):
        return (self.eFermi + self.ekf + self.ef_muf) / (2.0 * self.eFermi)

    def ResFerm(self):
        return (-1.0 * self.eFermi + self.ekf + self.ef_muf) / (-2.0 * self.eFermi)

    def efDiag(self, k2):
        self.upd(k2)
        if self.isBEC:
            r1 = self.gFermion(self.iz0 + self.eBoson) * self.ResBosBECp() * nB(self.eBoson, self.beta)
            r2 = self.gFermion(self.iz0 - self.eBoson) * self.ResBosBECm() * nB(-1.0 * self.eBoson, self.beta)
            r3 = self.gBosonBEC(self.eFermi - self.iz0) * self.ResFerp() * nF(self.eFermi, self.beta)
            r4 = self.gBosonBEC(-1.0 * self.eFermi - self.iz0) * self.ResFerm() * nF(-1.0 * self.eFermi, self.beta)
            return np.real(r1 + r2 + r3 + r4) * pow(self.yval("h"), 2)
        r1 = self.gFermion(self.iz0 + self.eBosonThr) * nB(self.eBosonThr, self.beta)
        r2 = self.gBosonThr(self.eFermi - self.iz0) * self.ResFerp() * nF(self.eFermi, self.beta)
        r3 = self.gBosonThr(-1.0 * self.eFermi - self.iz0) * self.ResFerm() * nF(-1.0 * self.eFermi, self.beta)
        return np.real(r1 + r2 + r3) * pow(self.yval("h"), 2)


ydatakeysPrompt = ["eb", "ef", "g", "h", "dfac", "rhoF"]


class OuterBCSFermion(RGSector):
    def __init__(self, prsdata: RGState, mf, beta, gFF, mu, cutoff, lpar=0.0, h=1.0,
                 zmSwitch=False, gorkovSwitch=False):
        self.efSwitch = False
        self.zmSwitch = zmSwitch
        self.gorkovSwitch = gorkovSwitch
        self.muf = mu
        self.mf = mf
        self.efx2mf = 0.0
        self.kF2 = max(self.muf * 2.0 * self.mf, 0.0)
        self.mf_div_2pi = self.mf / (2.0 * np.pi)
        self.cutoff2 = pow(cutoff * np.exp(-1.0 * lpar), 2)
        self.beta = beta
        eb = -1.0 * pow(h, 2) / gFF - 2.0 * self.muf
        assert eb > 0, "already condensed"
        couplings = (
            CouplingSpec("eb", eb, Key.EB),
            CouplingSpec("ef", 0.0, Key.EF),
            CouplingSpec("g", 1e-4, Key.G),
            CouplingSpec("h", h, Key.H),
            CouplingSpec("dfac", 1.0, Key.DFAC),
            CouplingSpec("rhoF", 0.0, Key.RHO_F),
        )
        if zmSwitch:
            couplings = couplings + (CouplingSpec("Zm", 1.0, Key.ZM),)
        super().__init__(prsdata, couplings)
        self.ydatakeys = self.coupling_names
        self.yval = lambda x: self.ydata.value(x)
        self.lpar0 = lpar
        self.lpar = lpar
        self.isBEC = False
        # hGorkov records the Gorkov part of dh; it is not a coupling, never
        # enters keysUpd, and is rewritten by every contribute() call.
        self.ydata.data[Key.HGORKOV.value] = 0.0
        self.dEfdiagObj = efDiag(self.ydata, self.beta, self.muf, self.mf, self.isBEC)
        self.dEfdiagfunc = self.dEfdiagObj.efDiag

    def BECcritUpd(self, isBEC):
        self.isBEC = isBEC
        self.dEfdiagObj.isBEC = isBEC

    def k_scale(self, lpar):
        self.efx2mf = self.yval("ef") * (2.0 * self.mf)
        self.kF2new = max(self.kF2 - self.efx2mf, 0.0)
        self.explpar = np.exp(-2.0 * (lpar - self.lpar0))
        self.k2p = (self.cutoff2 - self.kF2new) * self.explpar + self.kF2new
        self.holeinvolv = self.k2p < 2.0 * self.kF2new
        self.holetheta = thetaFunc(2.0 * self.kF2new - self.k2p)
        self.k2h = (2.0 * self.kF2new - self.k2p) if self.holeinvolv else 0.0
        self.k2Boson = self.cutoff2 * self.explpar
        self.bosonInvolv = self.k2Boson < self.k2h

    def dosCoeff(self):
        """Particle/hole DOS share the k_scale k^2 shell."""
        self.dosp0 = (self.k2p - self.kF2new) / (2.0 * np.pi)
        self.dosh0 = (self.k2p - self.kF2new) / (2.0 * np.pi) if self.holeinvolv else 0.0
        self.dosb = self.k2Boson / (2.0 * np.pi) if self.bosonInvolv else 0.0

    def dosCoeff_dEf(self):
        if self.efSwitch:
            diagp = self.dEfdiagfunc(self.k2p)
            diagh = self.dEfdiagfunc(self.k2h) if self.holeinvolv else 0.0
            numer = diagp * self.dosp0 + diagh * self.dosh0
            denom = 1.0 - self.mf_div_2pi * (diagp - diagh)
            dEf = np.real(numer / (denom + 1e-2j))
            self.dosp = self.dosp0 + dEf * self.mf_div_2pi
            self.dosh = (self.dosh0 - dEf * self.mf_div_2pi) if self.holeinvolv else 0.0
            return dEf
        self.dosp = self.dosp0
        self.dosh = self.dosh0
        return 0.0

    def upd(self, lpar):
        self.k_scale(lpar)
        self.dosCoeff()
        self.dEf = self.dosCoeff_dEf()
        self.ek0p = self.k2p / (2.0 * self.mf) - (self.muf - self.yval("ef"))
        self.ek0h = self.k2h / (2.0 * self.mf) - (self.muf - self.yval("ef"))
        self.rho = 0.0
        if self.isBEC:
            self.rho = self.yval("rho") 
        self.h2 = pow(self.yval("h"), 2)
        self.dlt2 = self.rho * pow(self.yval("h") * self.yval("dfac"), 2)
        self.qp = self.dosp * self.h2
        self.qh = self.dosh * self.h2
        self.ekp_cp = np.sqrt(pow(self.ek0p, 2) + self.dlt2)
        self.ekh_cp = np.sqrt(pow(self.ek0h, 2) + self.dlt2)
        self.nf_p = nF(self.ekp_cp, self.beta)
        self.nf_h = nF(self.ekh_cp, self.beta)
        self.secsq_p = 4.0 * self.nf_p * (1.0 - self.nf_p)
        self.tanh_p = 1.0 - 2.0 * self.nf_p
        self.secsq_h = 4.0 * self.nf_h * (1.0 - self.nf_h)
        self.tanh_h = 1.0 - 2.0 * self.nf_h

    def ebDiag(self):
        if self.beta * self.ekp_cp > 1e-6:
            coeff_p = self.dosp * self.h2
            self.ebrs_p = -1.0 * coeff_p * self.tanh_p / (2.0 * self.ekp_cp)
        else:
            self.ebrs_p = -1.0 * pow(self.yval("h"), 2) * self.beta * self.dosp / 4.0
        if self.holeinvolv:
            if self.beta * self.ekh_cp > 1e-6:
                coeff_h = self.dosh * self.h2
                self.ebrs_h = -1.0 * coeff_h * self.tanh_h / (2.0 * self.ekh_cp)
                return self.ebrs_p + self.ebrs_h
            self.ebrs_h = -1.0 * self.beta * pow(self.yval("h"), 2) * self.dosh / 4.0
            return self.ebrs_p + self.ebrs_h
        self.ebrs_h = 0.0
        return self.ebrs_p

    def gDiag(self):
        if abs(self.beta * self.ekp_cp) > 1e-6:
            coeff_p = self.dosp * pow(self.yval("h"), 4)
            term1p = -1.0 * self.secsq_p * self.beta * self.ekp_cp
            term2p = 2.0 * self.tanh_p
            rs_p = coeff_p * (term1p + term2p) / (8.0 * pow(self.ekp_cp, 3))
        else:
            rs_p = self.dosp * pow(self.yval("h"), 4) * pow(self.beta, 3) / 48.0
        if self.holeinvolv:
            if abs(self.beta * self.ekh_cp) > 1e-6:
                coeff_h = self.dosh * pow(self.yval("h"), 4)
                term1h = -1.0 * self.secsq_h * self.beta * self.ekh_cp
                term2h = 2.0 * self.tanh_h
                rs_h = coeff_h * (term1h + term2h) / (8.0 * pow(self.ekh_cp, 3))
                return rs_h + rs_p
            rs_h = self.dosh * pow(self.yval("h"), 4) * pow(self.beta, 3) / 48.0
            return rs_h + rs_p
        return rs_p

    def dZDiag(self):
        dZp = self.ebrs_p * self.ek0p / (-2.0 * pow(self.ekp_cp, 2))
        if self.holeinvolv:
            dZh = self.ebrs_h * self.ek0h / (-2.0 * pow(self.ekh_cp, 2))
            return dZp + dZh
        return dZp

    # ------------------------------------------------------------------
    # Second-order momentum (p^2) correction of the fermionic bubble.
    #
    # Two traces enter:  Pnn = T sum_n Gn Gn  and  Paa = T sum_n Ga Ga.
    # Their eps_b coefficients (eps_b = p^2/(4 mf) = p^2/(2 mb)) are Dnn and
    # Daa below; eps_b = eps/2 with eps = k^2/(2 mf).  Both carry the one-loop
    # measure dosp*h^2 (dosh*h^2 in the hole sector).
    #
    # The bubble corrects the dimer dispersion in two ways, depending on phase:
    #
    #   uncondensed (rho = 0):  Delta = 0, so Daa = 0 and only a mass exists.
    #       dZm/dl = Zm^2 * (Dnn + dz) + dZ*(1-Zm)*Zm
    #     evaluated in the PRE-CANCELLED form.  There the on-shell combination
    #     Dnn + dz has its leading large-E pieces cancelling algebraically;
    #     evaluating it as a difference of two O(1/E^2) numbers would lose
    #     every significant digit in the ultraviolet (the ratio of the sum to
    #     its parts falls as (Delta/E)^2 ~ k^-4).
    #
    #   condensed (rho > 0):  Zm frozen -- the same bubble is absorbed into
    #     the two stiffnesses, so counting it in Zm as well would double count:
    #       dA_l/dl      = Dnn + Daa      (sum)
    #       d(1/A_v)/dl  = Dnn - Daa      (difference)
    #     The z-linear piece belongs to the field-strength renormalization
    #     d(1/Z_d) and is carried by the merge hook, not by these two.
    # ------------------------------------------------------------------

    def _moments(self, E, tanh_e, secsq_e):
        """M2, M3, M4 = T sum_n (z_n^2 - E^2)^(-k),  k = 2, 3, 4.

        M_k = -1/(k-1)! d^(k-1)/d(E^2)^(k-1) [tanh(beta E/2)/(2E)], with
        tanh_e = tanh(beta E/2) and secsq_e = sech^2(beta E/2).

        For beta E -> 0 the closed forms below are differences of O(beta^3/E^3)
        terms that cancel to O(beta^3), so they lose every digit; the series in E
        (from the same expressions, exact to O((beta E)^6)) is used instead.  Its
        E -> 0 values are the Matsubara sums T sum_n z_n^(-2k):
        beta^3/48, -beta^5/480, 17 beta^7/80640.
        """
        b = self.beta
        if abs(b * E) < 0.1:
            b2 = b * b
            M2 = b * b2 / 48.0 - b2 * b2 * b * E * E / 240.0 + 17.0 * b2 * b2 * b2 * b * E**4 / 26880.0
            M3 = -b * b2 * b2 / 480.0 + 17.0 * b2 * b2 * b2 * b * E * E / 26880.0 \
                - 31.0 * b2**4 * b * E**4 / 241920.0
            M4 = (17.0 * b * b2**3 / 80640.0 - 31.0 * b2**4 * b * E * E / 362880.0
                  + 691.0 * b2**5 * b * E**4 / 31933440.0)
            return M2, M3, M4
        M2 = tanh_e / (4.0 * E**3) - b * secsq_e / (8.0 * E**2)
        M3 = (3.0 * b * secsq_e / (32.0 * E**4)
              - 3.0 * tanh_e / (16.0 * E**5)
              + b * b * tanh_e * secsq_e / (32.0 * E**3))
        M4 = (5.0 * tanh_e / (32.0 * E**7)
              - 5.0 * b * secsq_e / (64.0 * E**6)
              - b * b * tanh_e * secsq_e / (32.0 * E**5)
              + b**3 * secsq_e**2 / (384.0 * E**4)
              - b**3 * tanh_e * tanh_e * secsq_e / (192.0 * E**4))
        return M2, M3, M4

    def _dlt2(self):
        """Delta^2 = rho (h dfac)^2, the gap squared seen by the fermions."""
        dt2 = getattr(self, "dlt2", None)
        if dt2 is not None:
            return dt2
        return self.rho * pow(self.yval("h") * self.yval("dfac"), 2)

    def _bubbleSectors(self):
        """Per shell: (q, ek0, E, tanh, secsq, k^2), q = dos * h^2."""
        qp = getattr(self, "qp", None)
        qh = getattr(self, "qh", None)
        if qp is None:
            h2 = pow(self.yval("h"), 2)
            qp, qh = self.dosp * h2, self.dosh * h2
        out = [(qp, self.ek0p, self.ekp_cp, self.tanh_p, self.secsq_p, self.k2p)]
        if self.holeinvolv:
            out.append((qh, self.ek0h, self.ekh_cp, self.tanh_h, self.secsq_h, self.k2h))
        return out

    def _DthSector(self, q, ek0, E, tanh_e, secsq_e, k2):
        """Uncondensed: pre-cancelled Dnn + dz, one sector.

        Delta = 0 here, so E = |ek0| and the two O(1/E^2) pieces of Dnn and dz
        would cancel if written separately.  Written as below they do not:
        q*ek0/(8 E^2) stays finite at the Fermi surface because q -> 0 there.
        The exact limit at E = 0 (reachable only when k_F^2 = 2 m (mu-ef),
        where q = m h^2 ek0/pi) is m h^2 beta secsq/(8 pi).
        """
        b = self.beta
        if E > 1.0e-12:
            t1 = q * ek0 * b * secsq_e / (8.0 * E**2)
            t2 = q * b * b * k2 * secsq_e * tanh_e / (16.0 * self.mf * E)
        else:
            # E = |ek0| here; keep the sign of ek0 so that the particle and
            # hole sectors cancel (necessary when the shell approaches the
            # Fermi surface: ek0 -> 0+ for the particle, ek0 -> 0- for hole)
            t1 = np.sign(ek0) * self.mf * pow(self.yval("h"), 2) * b * secsq_e / (8.0 * np.pi)
            t2 = 0.0
        return t1 - t2

    def _DnnDaaSector(self, q, ek0, E, tanh_e, secsq_e, k2):
        """Condensed: (q*Dnn, q*Daa), one sector; no pre-cancellation."""
        m = self.mf
        dlt2 = self._dlt2()
        M2, M3, M4 = self._moments(E, tanh_e, secsq_e)
        Dnn = (-(3.0 * k2 + 2.0 * m * ek0) / (2.0 * m) * M2
               - (k2 * (E * E + ek0 * ek0) + 2.0 * m * ek0 * dlt2) / m * M3
               - 2.0 * k2 * ek0 * ek0 * dlt2 / m * M4)
        Daa = (dlt2 * (k2 + 2.0 * m * ek0) / m * M3
               + 2.0 * k2 * ek0 * ek0 * dlt2 / m * M4)
        return q * Dnn, q * Daa

    def _DsumSector(self, q, ek0, E, tanh_e, secsq_e, k2):
        """Condensed: q*(Dnn + Daa), one sector, pre-cancelled.

        A3 + B3 = -k^2 xi^2/(2 m^2) and A4 + B4 = 0, so the Delta^2 terms
        cancel algebraically.  This avoids adding the separate large Dnn and
        Daa pieces near xi -> 0.
        """
        m = self.mf
        M2, M3, _M4 = self._moments(E, tanh_e, secsq_e)
        Dsum = (-(3.0 * k2 + 2.0 * m * ek0) / (2.0 * m) * M2
                - 2.0 * k2 * ek0 * ek0 / m * M3)
        return q * Dsum

    def dZmDiag(self):
        """Uncondensed branch: pre-cancelled Dnn + dz, summed over the shells."""
        tot = 0.0
        for q, ek0, E, th, sq, k2 in self._bubbleSectors():
            tot += self._DthSector(q, ek0, E, th, sq, k2)
        return tot

    def dABDiag(self):
        """Condensed branch: (B_l, B_v) for A_l and 1/A_v.

        B_l = -sum_i q (Dnn + Daa)_i,   B_v = -sum_i q (Dnn - Daa)_i,
        the sum running over the particle and the hole shell.  The minus is the
        self-energy sign: dGamma_11 = -Sigma_11, so Dnn < 0 raises A_l.
        """
        bl = bv = 0.0
        for q, ek0, E, th, sq, k2 in self._bubbleSectors():
            dnn, daa = self._DnnDaaSector(q, ek0, E, th, sq, k2)
            bl -= self._DsumSector(q, ek0, E, th, sq, k2)
            bv -= dnn - daa
        # Conversion into the boson basis: the bubble is the p^2 coefficient of
        # the fermion pair against eps = p^2/(4 mf), while the A's multiply the
        # boson kinetic term eps_b = k^2/(4 mf Zm) (bcs/quantum.py: mEff = m Zm).
        # So dA_l = Zm q (Dnn + Daa), d(1/A_v) = Zm q (Dnn - Daa).
        zm = self.yval("Zm") if self.zmSwitch else 1.0
        return zm * bl, zm * bv

    def dhRen(self):
        dZ = self.dZDiag()
        return -(1.0 / 2.0) * dZ * self.yval("h")

    def dDfac(self):
        if self.isBEC:
            if self.yval("dfac") <= 1e-10:      # dfac frozen once it decays away
                return 0.0
            zm = self.yval("Zm") if self.zmSwitch else 1.0
            ek_bos = self.k2Boson / (4.0 * self.mf * zm)
            ek_sf = np.sqrt(
                ek_bos * (ek_bos + 2.0 * self.yval("g") * self.yval("avv") * self.yval("rho"))
                * self.yval("all")
                / self.yval("avv")
            )
            coeff =  zm * self.mf / (4.0 * np.pi * self.yval("all") * self.yval("rho"))
            coth = -2.0 * nB(ek_sf, self.beta)
            return -1.0 * coeff * ek_sf * coth * self.yval("dfac")
        return 0.0

    def drhoF(self):
        integ = (1.0 / 2.0) * (1.0 - (1.0 - 2.0 * self.nf_p) * self.ek0p / self.ekp_cp) * self.dosp
        if self.holeinvolv:
            integ += (1.0 / 2.0) * (1.0 - (1.0 - 2.0 * self.nf_h) * self.ek0h / self.ekh_cp) * self.dosh
        return integ

    # ------------------------------------------------------------------
    # Gorkov (screening) correction of h from the closed ring of four
    # cubic vertices.  Thermal (uncondensed) part only; the broken phase
    # needs the Nambu propagators G_a, G_12 and returns zero here.
    #
    # Orthogonal routing: the two in-legs at +i pi T and -i pi T, so the
    # fermionic lines carry i w_m -+ i pi T and the dimer lines sit on the
    # bosonic grid:
    #   J4 = -h^4 T sum_m int_q 1/(z_m-Ed)^2 * 1/((z_m-xi)^2 + (pi T)^2),
    # the same sign as the tree-level exchange.  Rebosonizing the shift
    # d -> d + dM psi_up psi_dn, applied to both d and d^dag, gives
    #   2h dM + J4 = 0,   dM = -J4/(2h),   dh = P_d dM,  P_d = -Ed,
    # hence
    #   dh|Gorkov = -(h^3/2) sum_branch dos * Ed * S4 ,
    # Ed = eb + k^2/(4 Zm mf).  With d = Ed - xi,
    #   S4 = beta n_B(Ed)[1+n_B(Ed)]/(d^2+(pi T)^2)
    #        + 2[n_B(Ed)+n_F(xi)] d/(d^2+(pi T)^2)^2 ,
    # real and positive for every xi.  Sign check: the ring adds J4 < 0 to the
    # A^dag A coefficient, i.e. to g = h^2/eps_b, and dh = (eps_b/2h) dg < 0:
    # h decreases, the interaction is screened.  The 1/2 is the 2 in
    # dM = -J4/(2h); the 2 in dg = 2h dh/eps_b is the same 2, not a second one.
    # T -> 0 gives 2/(Ed-xi)^3 for xi < 0 and 0 for xi > 0.
    #
    # Both shells and the cached distributions come from upd() through
    # _bubbleSectors().  Two traps in the helpers: bcs.distributions.nB
    # returns -1/(exp(beta z)-1), i.e. minus the Bose function, so coth and
    # beta n_B(1+n_B) are written for that sign; and the cached tanh_p/tanh_h
    # are 1-2 n_F(E_qp) with E_qp >= 0, so they cannot be used for xi < 0 --
    # nF(ek0, beta) is used instead, which carries the sign.
    # ------------------------------------------------------------------

    def _gorkovS4(self, Ed, ek0):
        """S4 = T sum_m (z_m-Ed)^(-2) ((z_m-ek0)^2 + (pi T)^2)^(-1)."""
        b = self.beta
        x = 0.5 * b * Ed
        if x < 1.0e-3:
            cothx = 1.0 / x + x / 3.0 - pow(x, 3) / 45.0
            nb1nb = 0.25 * b * (1.0 / (x * x) - 1.0 / 3.0 + x * x / 15.0)
        else:
            nb_e = nB(Ed, b)
            cothx = 1.0 - 2.0 * nb_e
            nb1nb = b * nb_e * (nb_e - 1.0)
        tanhf = 1.0 - 2.0 * nF(ek0, b)
        d = Ed - ek0
        den = d * d + pow(np.pi / b, 2)
        return nb1nb / den + (cothx - tanhf) * d / (den * den)

    def _gorkovDimerEnergy(self, k2):
        """Ed = eb + k^2/(4 Zm mf): inverse dimer propagator at zero frequency."""
        zm = self.yval("Zm") if self.zmSwitch else 1.0
        return self.yval("eb") + k2 / (4.0 * zm * self.mf)

    def dhGorkov(self):
        """Thermal Gorkov (screening) correction to dh/dl."""
        if not self.gorkovSwitch:
            return 0.0
        if self.isBEC and self.rho > 0.0:
            # broken phase: needs the Nambu propagators G_a, G_12
            return 0.0
        h = self.yval("h")
        tot = 0.0
        for q, ek0, E, th, sq, k2 in self._bubbleSectors():
            Ed = self._gorkovDimerEnergy(k2)
            tot += (q / pow(h, 2)) * Ed * self._gorkovS4(Ed, ek0)
        return -0.5 * pow(h, 3) * tot

    def contribute(self, l, dy: RGState):
        self.upd(l)
        dy.data["eb"] = self.ebDiag()
        if self.zmSwitch:
            dZ_tmp = self.dZDiag()
            if self.isBEC and self.rho > 0.0:
                # condensed: Zm frozen, the bubble goes into A_l and 1/A_v
                bl, bv = self.dABDiag()
                dy.data["Zm"] = 0.0
                if "all" in dy.data and not self.ydata.data.get("alFrozen", 0.0):
                    dy.data["all"] += bl
                if "avv" in dy.data:
                    dy.data["avv"] += -1.0 * pow(self.yval("avv"), 2) * bv
            else:
                dy.data["Zm"] = pow(self.yval("Zm"), 2) * self.dZmDiag()
                dy.data["Zm"] += dZ_tmp * (1-self.yval("Zm")) * self.yval("Zm")
        # dy["h"] carries only the dZ (bubble) part of the h-flow.  The Gorkov
        # part is recorded in the state under Key.HGORKOV and added onto
        # dy["h"] inside the thermal h-renormalization hook, after dZ has been
        # taken, so it reaches the ODE without acting as a field-strength
        # renormalization.
        dy.data["h"] = self.dhRen()
        self.ydata.data[Key.HGORKOV.value] = self.dhGorkov()
        dy.data["g"] = self.gDiag()
        dy.data["ef"] = self.dEf
        dy.data["dfac"] = self.dDfac()
        dy.data["rhoF"] = self.drhoF()

    def contribute_post(self, l: float, dy: RGState) -> RGState | None:
        return super().contribute_post(l, dy)

    def dylst_BCSonly(self, l, ylst):
        self.ydata.update(ylst)
        dy = self.ydata.zeroVecGen()
        self.contribute(l, dy)
        return dy.ylst()


def dh2dZ(dh, h):
    return -2.0 * dh / h
