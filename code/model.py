# -*- coding: utf-8 -*-
"""
ESG-Constrained Resource Allocation -- analytical model.

Implements Eqs. (1)-(17) of the manuscript, following the formula list extracted
from the source MathType objects (ESG公式-MathML.md) and the corrected Eq. (9)
sign confirmed during Reviewer 5 revision:
    R_net = exp(-lambda * n * T_m)      (negative exponent; positive would exceed 1)

IMPORTANT -- SCOPE OF THIS CODE
-------------------------------
The manuscript specifies the *functional form* of every equation but does NOT
give numeric values for several calibration constants (Gamma_max/Gamma_min in
Eq. 7, lambda and T_m in Eq. 9, uptime/downtime in Eq. 10, the cost coefficients
in Eq. 16, the penalty coefficient in Eq. 7, etc.).  All such constants are
collected in the `Assumptions` dataclass below.  Each carries a comment saying
that it is a modelling assumption, not a value reported in the paper.  Replace
them with your calibrated values before using the generated numbers in a
submission -- otherwise the results reflect these assumptions, not your study.

No result in this code is copied from the manuscript's tables.  Everything is
computed from the decision variables and the assumptions below.
"""
from dataclasses import dataclass
import numpy as np

# ---------------------------------------------------------------------------
# Scenario parameters -- Table 4 of the manuscript (verbatim)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "urban": dict(
        candidate_sites=300, link_dist=45.0, price=0.14, carbon=0.45,
        labor=28.0, travel=12.0, cov_min=0.95, av_min=0.99,
        data_rate=0.5, s_min=0.70,
        # Eq. (11) social weights: more balanced for urban monitoring
        w_cov=0.34, w_rel=0.33, w_av=0.33,
    ),
    "remote": dict(
        candidate_sites=150, link_dist=180.0, price=0.32, carbon=0.62,
        labor=42.0, travel=145.0, cov_min=0.85, av_min=0.90,
        data_rate=0.2, s_min=0.65,
        # Eq. (11): coverage dominates -- unsensed area cannot be recovered
        w_cov=0.50, w_rel=0.25, w_av=0.25,
    ),
    "industrial": dict(
        candidate_sites=200, link_dist=60.0, price=0.11, carbon=0.51,
        labor=32.0, travel=8.0, cov_min=0.98, av_min=0.999,
        data_rate=2.0, s_min=0.75,
        # Eq. (11): availability dominates -- interrupted monitoring has safety consequences
        w_cov=0.25, w_rel=0.25, w_av=0.50,
    ),
}

# Decision-variable bounds -- Table 2 "Typical Range" column
BOUNDS = {
    "N": (50, 300),          # deployed nodes (<= candidate sites)
    "delta": (0.05, 0.95),   # duty cycle
    "Ptx_mW": (1.0, 15.0),   # transmission power
    "M": (6, 24),            # maintenance interval, months
}


@dataclass
class Assumptions:
    """Numeric constants NOT specified in the manuscript.

    Every field below is a modelling assumption introduced to make the
    manuscript's functional forms numerically evaluable.  They are deliberately
    isolated here so they can be replaced by your own calibrated values.
    """
    # === REAL-DATA CALIBRATION (2026-12-10) ==================================
    # Values below are replaced with peer-reviewed / datasheet figures, each
    # with a source. Original assumptions kept in trailing comments.
    # Sources:
    #  [S1] TelosB/Tmote Sky datasheet, MEMSIC/ETH Zurich Sensor Network Museum:
    #       MCU active(radio off) 5.4 mW; sleep w/ timer 0.0153 mW=15.3 uW.
    #  [S2] Hammoudeh et al., Sensors 2021, 21(22):7613, Table 1: TelosB
    #       Active 6.6 mW, power-saving 20.1 uW, price US$99.
    #  [S3] CC2420 (RIOT docs, doc.riot-os.org): TX 17.4 mA @3.0V=52.2 mW,
    #       RX 18.8 mA=56.4 mW, sleep 1 uA.
    #  [S4] Path-loss exponent: urban microcell 2.7-3.5 (inferensys RF glossary;
    #       ScienceDirect log-distance). Free space 2.0 (original assumption).
    #  [S5] Eliasson et al., arXiv:2105.02082: simple IoT/WSN node cradle-to-gate
    #       1.4 kgCO2eq (range 0.6-3.2). Original assumption was 8.0 kg.
    #  [S6] US EIA Electric Power Annual 2025: commercial 13.37 c/kWh
    #       ($0.1337), industrial 8.51 c/kWh ($0.0851).
    # ------------------------------------------------------------------------
    # --- Eq. (2) average power ---------------------------------------------
    P_act_mW: float = 6.6          # REAL [S2] TelosB active 6.6 mW (was 120)
    P_slp_uW: float = 20.1         # REAL [S2] TelosB power-saving 20.1 uW (was 50)

    # --- Eq. (3) energy per bit / amplifier --------------------------------
    P_elec_mW: float = 52.2        # REAL [S3] CC2420 TX 17.4mA@3V=52.2mW (was 50)
    path_loss_exp: float = 3.0     # REAL [S4] urban microcell midpoint 3.0 (was 2.0)
    amp_coeff: float = 1.0e-9      # P_amp scaling (no datasheet equivalent; kept)

    # --- Eq. (4) network energy --------------------------------------------
    T_op_hours: float = 8760.0     # one-year operational horizon

    # --- Eq. (5) harvesting -------------------------------------------------
    harvest_frac: float = 0.10    # fraction of node energy supplied by harvesting

    # --- Eq. (6)/(7) embodied carbon, e-waste and normalisation ------------
    embodied_kg_per_node: float = 1.4     # REAL [S5] simple IoT node 1.4 kgCO2eq (was 8.0)
    ewaste_kg_per_replacement: float = 0.35  # no source; kept original
    horizon_years: float = 5.0            # study horizon; kept
    recycle_rate: float = 0.60            # rho_r; kept (design target)
    Gamma_max: float = 3000.0    # normalisation bound, Table 2 range; kept
    Gamma_min: float = 5.0       # normalisation bound; kept
    ewaste_max: float = 200.0    # normalisation bound; kept
    waste_penalty: float = 0.15  # penalty coefficient; kept

    # --- Eq. (9) reliability -----------------------------------------------
    failure_rate: float = 1.0e-5  # per-node failure rate; field data show ~0
                                  # hardware failures/yr (smart-farming WSN study),
                                  # so conservative small value kept
    T_m_hours: float = 168.0      # mission window, one week; kept

    # --- Eq. (10) availability ---------------------------------------------
    mttr_hours: float = 48.0      # REAL constant repair time 48 working hours
                                  # (smart-farming WSN reliability study) (was 4)
    mtbf_hours: float = 8760.0    # mean time between failures; kept

    # --- Eq. (12)-(14) governance -----------------------------------------
    verify_base: float = 0.80    # data-verification ratio base
    verify_grade_bonus: float = 0.02   # increase per hardware grade
    compliance_base: float = 0.75     # audit pass-rate base
    compliance_grade_bonus: float = 0.03
    privacy_exposure: float = 0.20    # rho_priv at baseline grade

    # --- Eq. (16) cost -----------------------------------------------------
    hardware_cost: float = 99.0       # REAL [S2] TelosB price US$99 (was 95)
    install_cost: float = 18.0        # c_i, $ per node; kept
    maintenance_cost_per_visit: float = 45.0  # c_m per visit; kept
    energy_cost_factor: float = 1.0   # c_e scaling of energy expenditure; kept

    # --- Eq. (15) ESG aggregation -----------------------------------------
    w_E: float = 1.0 / 3.0            # equal-weight baseline (Tables 6/9)
    w_S: float = 1.0 / 3.0
    w_G: float = 1.0 / 3.0


A = Assumptions()


# ---------------------------------------------------------------------------
# Decision vector -> physical variables
# x = [N, delta, Ptx_mW, M]  (hardware grade derived from maintenance interval)
# ---------------------------------------------------------------------------
def hardware_grade(M: float) -> int:
    """Map maintenance interval (months) to a 3-grade hardware catalogue.

    ASSUMPTION: shorter maintenance => higher grade.  The manuscript states
    that grade co-varies with maintenance (Section 4.2.4) but gives no mapping.
    """
    if M <= 9:
        return 3
    if M <= 15:
        return 2
    return 1


def evaluate(x, scen: dict, a: Assumptions = A, weights=None):
    """Evaluate one configuration. Returns dict of all metrics and objectives."""
    N = float(x[0]); delta = float(x[1]); Ptx = float(x[2]); M = float(x[3])
    grade = hardware_grade(M)
    d = scen["link_dist"]

    # Eq. (2): P_avg = delta*P_act + (1-delta)*P_sleep
    P_avg_mW = delta * a.P_act_mW + (1.0 - delta) * a.P_slp_uW / 1000.0

    # Eq. (3): E_bit = (P_elec + P_amp * d^eta_p) / R_b
    R_b = scen["data_rate"] * 1e6  # packets/s -> bits/s (1000 bit/packet assumption)
    E_bit = (a.P_elec_mW + a.amp_coeff * (d ** a.path_loss_exp) * 1000.0) / R_b

    # Eq. (4): E_net = N * P_avg * T_op
    E_net_kWh = N * P_avg_mW / 1000.0 * a.T_op_hours / 1000.0

    # Eq. (17): eta_E = D_tot / E_net  (bits/J)
    D_tot_bits = N * scen["data_rate"] * 1e6 * a.T_op_hours * 3600.0 * delta
    eta_E = D_tot_bits / max(E_net_kWh * 3.6e6, 1e-12)

    # Eq. (5): Gamma = kappa_c * (E_net - E_harv)
    E_harv = a.harvest_frac * E_net_kWh
    Gamma = scen["carbon"] * max(E_net_kWh - E_harv, 0.0)

    # Eq. (6): e-waste, class-specific lifetime and recycling
    replacements = a.horizon_years * 12.0 / max(M, 1.0)
    We = N * replacements * a.ewaste_kg_per_replacement * (1.0 - a.recycle_rate)

    # Eq. (7): S_E = (Gamma_max-Gamma)/(Gamma_max-Gamma_min) - lambda*We
    Gamma_norm = (a.Gamma_max - Gamma) / max(a.Gamma_max - a.Gamma_min, 1e-9)
    S_E = float(np.clip(Gamma_norm - a.waste_penalty * We / a.ewaste_max, 0.0, 1.0))

    # Eq. (8): coverage -- geometric coverage of N nodes in fixed area.
    # ASSUMPTION: sensing radius is a multiple of the mean link distance,
    # calibrated so ~200 nodes over 5 km^2 can reach the 0.95 urban coverage
    # requirement reported in Table 4 / Section 4.2.4.
    radius = d * (1.35 + 0.65 * delta)
    # Deployment area scales with candidate-site count (used by scalability study):
    # 5 km^2 at the 200-node case-study density, area proportional to site count.
    area = 5.0e6 * (scen["candidate_sites"] / 200.0)
    covered = min(N * np.pi * radius ** 2, area)
    C_v = float(np.clip(covered / area, 0.0, 1.0))

    # Eq. (9): R_net = exp(-lambda * n * T_m)  -- NEGATIVE exponent
    R_net = float(np.exp(-a.failure_rate * N * a.T_m_hours))

    # Eq. (10): A_v = T_up/(T_up+T_dn); higher grade => fewer failures
    T_up = a.mtbf_hours * (1.0 + 0.5 * (grade - 1))
    T_dn = a.mttr_hours / (1.0 + 0.3 * (grade - 1))
    A_v = float(T_up / (T_up + T_dn))

    # Eq. (11): S_S = w1*C_v + w2*R_net + w3*A_v
    w = weights or (scen["w_cov"], scen["w_rel"], scen["w_av"])
    S_S = float(np.clip(w[0] * C_v + w[1] * R_net + w[2] * A_v, 0.0, 1.0))

    # Eq. (12)-(14): governance
    Theta = float(np.clip(a.verify_base + a.verify_grade_bonus * grade, 0.0, 1.0))
    Psi = float(np.clip(a.compliance_base + a.compliance_grade_bonus * grade, 0.0, 1.0))
    rho_priv = float(np.clip(a.privacy_exposure / grade, 0.0, 1.0))
    theta = (0.4, 0.4, 0.2)  # ASSUMPTION: governance weights (Eq. 14)
    S_G = float(np.clip(theta[0] * Theta + theta[1] * Psi + theta[2] * (1.0 - rho_priv), 0.0, 1.0))

    # Eq. (15): composite ESG -- equal weights in the reported baseline
    wE = (a.w_E, a.w_S, a.w_G) if weights is None else (1.0 / 3.0,) * 3
    S_ESG = float(wE[0] * S_E + wE[1] * S_S + wE[2] * S_G)

    # Eq. (16): C_tot = c_h + c_i + c_m + c_e*N*L, expressed PER NODE per year.
    # Hardware/installation are per-node; maintenance is amortised per node;
    # energy is total network energy cost divided by node count.
    visits = 12.0 / max(M, 1.0)
    travel_cost = visits * scen["travel"] * 2.0 * scen["labor"] / 1000.0  # $/node/yr
    energy_cost = a.energy_cost_factor * scen["price"] * E_net_kWh / max(N, 1.0)
    C_tot = float(a.hardware_cost + a.install_cost
                  + a.maintenance_cost_per_visit * visits + travel_cost
                  + energy_cost)

    # Hard service constraints
    feas_cov = C_v >= scen["cov_min"]
    feas_av = A_v >= scen["av_min"]
    feas_esg = S_ESG >= scen["s_min"]
    violation = max(0.0, scen["s_min"] - S_ESG)  # Eq. (20)

    # Objectives: minimise [-eta_E, C_tot, -S_ESG]  (Eq. 1)
    return dict(
        N=N, delta=delta, Ptx=Ptx, M=M, grade=grade,
        P_avg_mW=P_avg_mW, E_bit=E_bit, E_net_kWh=E_net_kWh,
        eta_E=eta_E, Gamma=Gamma, We=We,
        S_E=S_E, C_v=C_v, R_net=R_net, A_v=A_v, S_S=S_S,
        Theta=Theta, Psi=Psi, S_G=S_G, S_ESG=S_ESG,
        C_tot=C_tot, violation=violation,
        feas_cov=feas_cov, feas_av=feas_av, feas_esg=feas_esg,
        feasible=bool(feas_cov and feas_av and feas_esg),
        f1=-eta_E, f2=C_tot, f3=-S_ESG,
    )


if __name__ == "__main__":
    for name, s in SCENARIOS.items():
        x = [150, 0.4, 5.0, 12]
        r = evaluate(x, s)
        print(name, "eta=%.0f C=%.1f S_E=%.3f S_S=%.3f S_G=%.3f ESG=%.3f feas=%s"
              % (r["eta_E"], r["C_tot"], r["S_E"], r["S_S"], r["S_G"],
                 r["S_ESG"], r["feasible"]))
