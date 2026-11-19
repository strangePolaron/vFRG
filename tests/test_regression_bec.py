import numpy as np
import pytest

import BECna as bec


# BECAction pins Lambda0 = 10 (bcs/bec_action.py), so eb must stay above 100.
# eb = 3758.83 is the first point of the plotTcBEC grid; beta = 9 sits just
# below the BKT transition, beta = 500 deep in the superfluid phase.
BEC_DIRECT = {
    "eb": 3758.830051004118,
    "beta": 9.0,
    "mu": 0.17,
    "mass": 1.0,
    "sol_status": 0,
    "FinalNum": 0.07993709114095406,
    "FinalRhoSF": 0.9356798794067546,
}

BEC_FINDMU = {
    "eb": 3758.830051004118,
    "beta": 500.0,
    "mass": 1.0,
    "targetNum": 1.0 / (4.0 * np.pi),
    "mu": 0.16360233271089092,
    "sol_status": 0,
    "FinalNum": 0.07957991210059902,
    "FinalRhoSF": 0.9999980414562136,
}


def test_bec_direct_mu():
    p = BEC_DIRECT
    a = bec.BECAction(p["eb"], p["beta"], p["mu"], p["mass"])
    assert int(a.sol.status) == p["sol_status"]
    assert a.FinalNum() == pytest.approx(p["FinalNum"], rel=1e-9, abs=1e-12)
    assert a.FinalRhoSF() == pytest.approx(p["FinalRhoSF"], rel=1e-9, abs=1e-12)


def test_bec_find_mu():
    p = BEC_FINDMU
    mu = bec.findMu(p["targetNum"], p["eb"], p["beta"], p["mass"])
    assert mu == pytest.approx(p["mu"], rel=1e-5, abs=1e-7)
    a = bec.BECAction(p["eb"], p["beta"], mu, p["mass"])
    assert int(a.sol.status) == p["sol_status"]
    assert a.FinalNum() == pytest.approx(p["FinalNum"], rel=1e-9, abs=1e-12)
    assert a.FinalRhoSF() == pytest.approx(p["FinalRhoSF"], rel=1e-9, abs=1e-12)
