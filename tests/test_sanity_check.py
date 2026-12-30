"""
Mandatory Sanity Check (Requirement 2 of MESIIN594526 Gen AI Final Project).

Verifies that our EVSE and SE implementation reproduces the exact numbers from
Table 1 and Table 2 of Kunitomo-Jacquin et al. (EACL 2026):
  - Question: "Sir William Walton's 'Crown Imperial Coronation March' was written for whose coronation?"
  - Sampled answers:
      s1 = "george vi"
      s2 = "george VI"
      s3 = "queen elizabeth ii"
      s4 = "queen elizabeth"
      s5 = "edward viii"
  - Entailments (Example 2):
      s1 <-> s2 (bilateral entailment -> merged into cluster {theta_1})
      s3 -> s4  ("queen elizabeth ii" entails "queen elizabeth" -> {theta_2} subset of {theta_2, theta_3})
  - Scenario 1 (lighter tail, unobserved mass = 0.2):
      SE = 1.55 bits, EVSE = 1.83 bits
      BetP = [0.540, 0.190, 0.090, 0.140, 0.040]
  - Scenario 2 (heavier tail, unobserved mass = 0.6):
      SE = 1.55 bits, EVSE = 2.20 bits
      BetP = [0.370, 0.195, 0.145, 0.170, 0.120]
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evse import ENTAILMENT, NEUTRAL, compute_evse_and_se, jousselme_entropy


def _paper_running_example_entailment_matrix():
    """Return the 5x5 entailment matrix of Example 2 in the EACL 2026 paper."""
    # Order: ["george vi", "george VI", "queen elizabeth ii", "queen elizabeth", "edward viii"]
    mat = [[NEUTRAL] * 5 for _ in range(5)]
    for idx in range(5):
        mat[idx][idx] = ENTAILMENT
    # s1 <-> s2
    mat[0][1] = ENTAILMENT
    mat[1][0] = ENTAILMENT
    # s3 -> s4 ("queen elizabeth ii" entails "queen elizabeth")
    mat[2][3] = ENTAILMENT
    return mat


def test_table2_direct_masses_sanity_check():
    """Check direct mass -> BetP -> EVSE calculation from the caption of Table 2."""
    # Bitmasks over Theta = {theta_1, theta_2, theta_3, theta_4, theta_5}:
    # {theta_1} = 0b00001 = 1
    # {theta_2} = 0b00010 = 2
    # {theta_2, theta_3} = 0b00110 = 6
    # {theta_4} = 0b01000 = 8
    # Theta = 0b11111 = 31
    focal_sets = [1, 2, 6, 8, 31]

    # Scenario 1 (lighter tail: m(Theta) = 0.2)
    masses_s1 = [0.5, 0.1, 0.1, 0.1, 0.2]
    evse_1, betp_1 = jousselme_entropy(focal_sets, masses_s1, frame_size=5)
    assert round(evse_1, 2) == 1.83
    assert [round(p, 3) for p in betp_1] == [0.540, 0.190, 0.090, 0.140, 0.040]

    # Scenario 2 (heavier tail: m(Theta) = 0.6)
    masses_s2 = [0.25, 0.05, 0.05, 0.05, 0.6]
    evse_2, betp_2 = jousselme_entropy(focal_sets, masses_s2, frame_size=5)
    assert round(evse_2, 2) == 2.20
    assert [round(p, 3) for p in betp_2] == [0.370, 0.195, 0.145, 0.170, 0.120]


def test_full_pipeline_running_example_scenarios():
    """Check full pipeline (Steps 2-5 + SE) on Scenario 1 and Scenario 2."""
    responses = [
        "george vi",
        "george VI",
        "queen elizabeth ii",
        "queen elizabeth",
        "edward viii",
    ]
    ent_matrix = _paper_running_example_entailment_matrix()

    # Scenario 1
    probs_s1 = [0.4, 0.1, 0.1, 0.1, 0.1]
    res_1 = compute_evse_and_se(responses, probs_s1, ent_matrix)
    assert round(res_1.unobserved_mass, 2) == 0.20
    assert round(res_1.se, 2) == 1.55
    assert round(res_1.evse, 2) == 1.83
    assert sorted(round(p, 3) for p in res_1.pignistic_probabilities) == sorted(
        [0.540, 0.190, 0.090, 0.140, 0.040]
    )

    # Scenario 2
    probs_s2 = [0.2, 0.05, 0.05, 0.05, 0.05]
    res_2 = compute_evse_and_se(responses, probs_s2, ent_matrix)
    assert round(res_2.unobserved_mass, 2) == 0.60
    assert round(res_2.se, 2) == 1.55
    assert round(res_2.evse, 2) == 2.20
    assert sorted(round(p, 3) for p in res_2.pignistic_probabilities) == sorted(
        [0.370, 0.195, 0.145, 0.170, 0.120]
    )


if __name__ == "__main__":
    test_table2_direct_masses_sanity_check()
    test_full_pipeline_running_example_scenarios()
    print("Sanity Check PASSED! Scenario 1: SE=1.55, EVSE=1.83 | Scenario 2: SE=1.55, EVSE=2.20")
