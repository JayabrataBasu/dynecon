"""Aiyagari transition vs stored results of the Sequence-Space Jacobian toolkit.

``REF`` is the output of ``scripts/crosscheck_ssj_transition.py`` with sequence-jacobian 1.0.0 (numpy
2.5.5, Python 3.12), on Dynecon's asset grid and income chain: T = 200, TFP deviation
``size * 0.8**t``, steady state to 1e-12, nonlinear paths by Newton to 1e-11 in asset-market
clearing, linear response from two-sided derivatives with step 1e-5. Capital is moved to our dates
(the toolkit's ``K[t]`` is held at the end of period t, so it is ``capital[t + 1]`` here).

Differences are relative to the peak response. Measured: at most 1.4e-7 for the nonlinear paths,
and 0.17 times the shock size for the linear response (its second-order term).
"""

from typing import Any

import numpy as np
import pytest

from dynecon.models import aiyagari

pytestmark = pytest.mark.crosscheck

KW: dict[str, Any] = dict(sigma=2.0, rho=0.9, sigma_e=0.1, n_a=80, n_z=5, a_max=200.0)
PERIODS = [0, 1, 2, 5, 10, 20, 40, 80, 150]
NODES = [0, 10, 20, 30, 40, 50, 60]  # asset nodes at which the wealth CDF is stored
FIELDS = {"K": "capital", "r": "r", "w": "wage", "Y": "output", "C": "consumption"}

# fmt: off
REF: dict[str, Any] = {
    "steady": [0.036869314559, 5.8001687759, 1.4189358012],
    "cdf": [0.058879737533, 0.35984782488, 0.6678170922, 0.9068181812, 0.99215189846, 0.99993712986, 0.99999999425],
    "linear": {
        "K": [0.0, 1.3409578022, 2.3111859689, 3.7353323441, 3.7303888015, 2.0720763459, 0.42405367734, 0.0023569067464, -0.0045541582713],
        "r": [0.11686931456, 0.076203064449, 0.044992349144, -0.0098734247049, -0.035556664906, -0.025373150826, -0.0054528704266, -3.0391541803e-05, 5.872837166e-05],
        "w": [1.2050875541, 1.0643688075, 0.94412433541, 0.67427235737, 0.40841479949, 0.16887748461, 0.03187785568, 0.00017630934065, -0.00034063446755],
        "Y": [1.8829493032, 1.6630762618, 1.4751942741, 1.0535505584, 0.63814812421, 0.2638710697, 0.0498091495, 0.00027548334476, -0.00053224135555],
        "C": [0.54199150104, 0.58557147088, 0.6088744824, 0.60137758067, 0.48218704163, 0.24318706293, 0.050122970291, 0.0012322128836, -0.00023940300491],
    },
    "+0.01": {
        "K": [5.8001687759, 5.8135809563, 5.8232960205, 5.8375759298, 5.8375357552, 5.8209171819, 5.8044127603, 5.800192265, 5.800123196],
        "r": [0.038038007705, 0.037630257891, 0.037318108863, 0.036770850445, 0.036514950876, 0.036615978207, 0.036814774139, 0.036869011676, 0.036869902341],
        "w": [1.2171384296, 1.2157387149, 1.2145388026, 1.2118376993, 1.2091736742, 1.2067768022, 1.2054065166, 1.2050893112, 1.2050841449],
        "Y": [1.9017787963, 1.8995917421, 1.8977168791, 1.8934964052, 1.889333866, 1.8855887534, 1.8834476822, 1.8829520487, 1.8829439763],
        "C": [1.4243531138, 1.4247902014, 1.4250240056, 1.4249500341, 1.4237586648, 1.4213688981, 1.4194373817, 1.4189481254, 1.4189334049],
    },
    "+0.05": {
        "K": [5.8001687759, 5.8672806116, 5.9161098177, 5.9882718006, 5.9882493297, 5.9044629314, 5.8214692335, 5.8002899138, 5.7999417403],
        "r": [0.042712780287, 0.040652479101, 0.039091019406, 0.036382413121, 0.03512136894, 0.035610512414, 0.036596232869, 0.036867752549, 0.036872242401],
        "w": [1.2653419318, 1.258492358, 1.2525431984, 1.2389858179, 1.225556374, 1.2135430845, 1.206686902, 1.2050966157, 1.2050705724],
        "Y": [1.9770967684, 1.9663943094, 1.9570987475, 1.9359153405, 1.9149318344, 1.8961610695, 1.8854482844, 1.8829634621, 1.8829227694],
        "C": [1.4459714306, 1.4481826544, 1.4493672888, 1.4490173825, 1.4430695711, 1.4311236746, 1.4214512341, 1.4189977677, 1.4189238577],
    },
    "-0.05": {
        "K": [5.8001687759, 5.7331859233, 5.6849940546, 5.614746531, 5.6152136028, 5.6972246434, 5.7790464873, 5.8000538502, 5.8003993078],
        "r": [0.031025848831, 0.033031704631, 0.034591036725, 0.037369913857, 0.038677994454, 0.038148315645, 0.037141735521, 0.036870796509, 0.036866341821],
        "w": [1.1448331764, 1.152056494, 1.1581322, 1.1715596741, 1.1847151801, 1.1966533253, 1.2034978403, 1.2050789569, 1.2051047968],
        "Y": [1.7888018381, 1.8000882719, 1.8095815625, 1.8305619907, 1.8511174689, 1.8697708207, 1.8804653755, 1.8829358702, 1.882976245],
        "C": [1.3917711886, 1.3896252668, 1.3884798363, 1.3888800962, 1.3948543006, 1.4068055798, 1.4164373279, 1.4188744153, 1.4189478791],
    },
    "delta": {
        "K": [5.8001687759, 5.8559735566, 5.9081287117, 6.0449065999, 6.2187351874, 6.4285080772, 6.5840889137, 6.6312261456, 6.6342346322],
        "r": [0.046869314559, 0.0461553111, 0.045498018638, 0.043818579201, 0.041772040654, 0.039423846374, 0.037761905209, 0.037271028309, 0.037239892861],
        "w": [1.2050875541, 1.2092487649, 1.2131149512, 1.2231514322, 1.2356990617, 1.2505459205, 1.2613581607, 1.2646016846, 1.2648081976],
        "Y": [1.8829493032, 1.8894511952, 1.8954921113, 1.9111741128, 1.9307797838, 1.9539780007, 1.9708721261, 1.9759401322, 1.9762628088],
        "C": [1.4211327082, 1.427377891, 1.4331903256, 1.448324749, 1.4673405928, 1.4899835996, 1.5065670041, 1.5115513112, 1.5118643273],
    },
}
# fmt: on


def shock(size: float, n: int = 200) -> np.ndarray:
    return np.asarray(1.0 + size * 0.8 ** np.arange(n))


@pytest.fixture(scope="module")
def steady() -> aiyagari.TransitionPath:
    return aiyagari.transition(np.ones(200), tol=1e-10, **KW)


def test_steady_state(steady: aiyagari.TransitionPath) -> None:
    eq = steady.steady_state
    assert eq.distribution is not None
    ours = [eq.price, eq.aggregates["capital_supply"], steady.consumption[0]]
    np.testing.assert_allclose(ours, REF["steady"], rtol=1e-7)
    cdf = np.cumsum(eq.distribution.sum(axis=1))[NODES]
    np.testing.assert_allclose(cdf, REF["cdf"], rtol=0, atol=1e-8)


@pytest.mark.parametrize("size", [1e-3, -1e-4])
def test_small_shocks_converge_to_the_linear_response(
    steady: aiyagari.TransitionPath, size: float
) -> None:
    path = aiyagari.transition(shock(size), tol=1e-10, **KW)
    for name, field in FIELDS.items():
        scaled = (getattr(path, field) - getattr(steady, field))[PERIODS] / size
        linear = np.array(REF["linear"][name])
        # the bound shrinks with the shock, so this is also the check of first-order convergence
        assert np.abs(scaled - linear).max() < 0.3 * abs(size) * np.abs(linear).max(), name


@pytest.mark.parametrize("case", ["+0.05", "-0.05", "delta"])
def test_large_shocks_and_a_permanent_change(steady: aiyagari.TransitionPath, case: str) -> None:
    if case == "delta":
        path = aiyagari.transition(
            np.ones(200), initial=steady.steady_state, tol=1e-8, **{**KW, "delta": 0.07}
        )
    else:
        path = aiyagari.transition(shock(float(case)), tol=1e-8, **KW)
    for name, field in FIELDS.items():
        theirs = np.array(REF[case][name])
        gap = np.abs(getattr(path, field)[PERIODS] - theirs).max()
        assert gap < 1e-6 * np.ptp(theirs), name


def test_a_long_enough_horizon_does_not_matter() -> None:
    path = aiyagari.transition(shock(0.05, 250), tol=1e-8, **KW)
    for name, field in FIELDS.items():
        # up to t = 80: the last periods of any finite path feel its end (2e-6 at t = 150)
        theirs = np.array(REF["+0.05"][name])[:-1]
        gap = np.abs(getattr(path, field)[PERIODS[:-1]] - theirs).max()
        assert gap < 1e-6 * np.ptp(theirs), name
