"""Temperature-programmed desorption from a distribution of binding energies.

Each binding site desorbs as an independent first-order Polanyi-Wigner channel.
The discrete set of sites is smoothed with a Gaussian kernel density estimate and
resampled, so that the simulated spectrum reflects the shape of the distribution
rather than the particular sites that were computed.

Procedure and parameters follow Appendix B of the submitted manuscript.
"""

import numpy as np
from scipy.stats import gaussian_kde

from .targets import K_PER_KCAL, KCAL_PER_KJ

BOLTZMANN = 1.380649e-23
AVOGADRO = 6.02214076e23
# Follows from the conversion the binding energies themselves use, so the
# package has one factor rather than two.
KJ_TO_K = K_PER_KCAL * KCAL_PER_KJ

MIN_BINDING_ENERGY_KJ = 2.0  # about 239 K; below this a site is not bound
NU_REDHEAD = 1e12
NU_TST = 3.04e16  # transition-state theory for CH3OH, Ahmad et al. (2026)
HEATING_RATE = 1.0 / 60.0  # 1 K per minute, in K per second

# A fixed temperature window rather than one scaled from the binding energies.
# The window used in the submitted version was calibrated for the Redhead factor
# and starts above the desorption peak when the larger transition-state factor is
# used, which places the maximum on the first grid point.
T_MIN = 5.0
T_MAX = 400.0

N_TEMPERATURE_POINTS = 5000
N_VIRTUAL_SITES = 500
SEED = 42


def simulate(
    binding_energies_kJ,
    nu=NU_REDHEAD,
    beta=HEATING_RATE,
    n_temperature_points=N_TEMPERATURE_POINTS,
    n_virtual_sites=N_VIRTUAL_SITES,
):
    """Return (temperature, normalised desorption rate) for a set of binding energies."""
    energies = np.abs(np.asarray(binding_energies_kJ, dtype=float))
    energies = energies[energies >= MIN_BINDING_ENERGY_KJ]
    if len(energies) < 3:
        return np.linspace(10, 300, n_temperature_points), np.zeros(
            n_temperature_points
        )

    kernel = gaussian_kde(energies, bw_method="scott")
    resampled = np.abs(kernel.resample(n_virtual_sites, seed=SEED).flatten())
    resampled = resampled[
        (resampled >= energies.min() * 0.8) & (resampled <= energies.max() * 1.2)
    ]

    joules = resampled * 1000.0 / AVOGADRO
    temperature = np.linspace(T_MIN, T_MAX, n_temperature_points)
    step = temperature[1] - temperature[0]
    coverage = np.ones(len(joules))
    rate = np.zeros(n_temperature_points)
    for index, value in enumerate(temperature):
        desorption = nu * np.exp(-joules / (BOLTZMANN * value))
        rate[index] = (desorption * coverage).sum() / len(joules)
        coverage = coverage * np.exp(-np.minimum(desorption * (step / beta), 50))
    if rate.max() > 0:
        rate /= rate.max()
    return temperature, rate


def peak_temperature(temperature, rate):
    """Temperature of maximum desorption rate."""
    return float(temperature[np.argmax(rate)])


def excluded_sites(binding_energies_kJ):
    """How many sites fall below the unbound threshold."""
    energies = np.abs(np.asarray(binding_energies_kJ, dtype=float))
    return int((energies < MIN_BINDING_ENERGY_KJ).sum())
