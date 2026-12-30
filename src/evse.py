"""
Evidential Semantic Entropy (EVSE) and Semantic Entropy (SE) implementation.

Adapted and modularized from the official EACL 2026 repository:
L. Kunitomo-Jacquin, E. Marrese-Taylor, K. Fukuda, M. Hamasaki (2026).
"Evidential Semantic Entropy for LLM Uncertainty Quantification", EACL 2026, pp. 7107-7122.
https://github.com/lucieK-J/EvidentialSemanticEntropy
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from itertools import chain
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)

# NLI label constants (matching DeBERTa-MNLI convention: 0=contradiction, 1=neutral, 2=entailment)
CONTRADICTION = 0
NEUTRAL = 1
ENTAILMENT = 2


@dataclass
class EVSEResult:
    """Detailed outputs of EVSE and SE uncertainty quantification for a single question."""

    evse: float
    se: float
    unobserved_mass: float
    unique_responses: List[str]
    unique_probabilities: List[float]
    cluster_assignments: List[int]
    inter_cluster_relations: List[Tuple[int, int]]
    clusters_summary: List[Dict[str, object]]
    focal_sets_names: List[str]
    focal_masses: List[float]
    frame_elements: List[str]
    pignistic_probabilities: List[float] = field(default_factory=list)


def _bin_vec_to_dec(bin_vect: Sequence[int]) -> int:
    """Convert a binary indicator vector (little-endian bit order) to an integer bitmask."""
    val = 0
    for idx, bit in enumerate(bin_vect):
        if int(bit) == 1:
            val |= (1 << idx)
    return val


def _vector_to_set_expression(binary_vector: Sequence[int]) -> str:
    """Format a binary indicator vector into a human-readable subset of Theta."""
    if all(int(x) == 1 for x in binary_vector):
        return "Θ"
    elements = [f"θ_{index + 1}" for index, val in enumerate(binary_vector) if int(val) == 1]
    return "{" + ", ".join(elements) + "}"


def calculate_pignistic_probability(
    focal_sets: Sequence[int],
    masses: Sequence[float],
    frame_size: int,
) -> List[float]:
    """
    Compute the Pignistic probability distribution BetP_m(theta | x) (Equation 9):
        BetP_m(theta | x) = sum_{A : theta in A} m(A | x) / |A|
    """
    bet_p = [0.0] * frame_size
    for focal_mask, mass in zip(focal_sets, masses):
        if mass > 0 and focal_mask > 0:
            members = [i for i in range(frame_size) if (focal_mask >> i) & 1]
            if members:
                share = mass / len(members)
                for idx in members:
                    bet_p[idx] += share
    return bet_p


def jousselme_entropy(
    focal_sets: Sequence[int],
    masses: Sequence[float],
    frame_size: int,
) -> Tuple[float, List[float]]:
    """
    Compute Jousselme's ambiguity measure (EVSE, Equation 8) in bits (log base 2):
        EVSE(x) = - sum_{theta in Theta} BetP_m(theta | x) * log2(BetP_m(theta | x))
    Returns (evse_bits, pignistic_probabilities).
    """
    bet_p = calculate_pignistic_probability(focal_sets, masses, frame_size)
    entropy = 0.0
    for prob in bet_p:
        if prob > 0.0:
            entropy -= prob * math.log2(prob)
    return entropy, bet_p


def compute_semantic_entropy_from_cluster_probs(cluster_probs: Sequence[float]) -> float:
    """
    Compute classical Semantic Entropy SE(x) in bits (Equation 4):
    normalizes observed cluster probabilities to sum to 1, then computes Shannon entropy (base 2).
    """
    total = float(sum(cluster_probs))
    if total <= 0.0 or len(cluster_probs) <= 1:
        return 0.0
    entropy = 0.0
    for p in cluster_probs:
        if p > 0.0:
            p_norm = p / total
            entropy -= p_norm * math.log2(p_norm)
    return entropy


def get_semantic_ids_and_hierarchy(
    unique_strings: Sequence[str],
    entailment_matrix: Sequence[Sequence[int]],
) -> Dict[str, object]:
    """
    Step 2 (Algorithm 1 in Appendix B of EACL 2026 paper):
    Iteratively detect directed entailment cycles via DFS, merge cycle clusters while
    preserving only shared entailments (minimizing intra-cluster inconsistency),
    and return final cluster assignments `c` and inter-cluster entailment edges `R`.
    """
    n = len(unique_strings)
    if n == 0:
        return {"c": [], "R": []}

    m_prim = np.array(entailment_matrix, dtype=int).copy()
    semantic_set_ids = list(range(n))
    n_prim = n

    while True:
        relations = [
            (r_idx, c_idx)
            for r_idx, row in enumerate(m_prim)
            for c_idx, val in enumerate(row)
            if val == ENTAILMENT and r_idx != c_idx
        ]
        graph = nx.DiGraph(relations)
        try:
            cycle = nx.find_cycle(graph, orientation="original")
        except nx.NetworkXNoCycle:
            break

        i, j = cycle[0][0], cycle[0][1]
        # Ensure i < j so deleting row/col j shifts indices > j predictably
        if i > j:
            i, j = j, i

        for k in range(n):
            if semantic_set_ids[k] == j:
                semantic_set_ids[k] = i

        # Keep only entailment relationships shared by both clusters i and j
        for k in range(n_prim):
            if m_prim[i][k] != m_prim[j][k]:
                m_prim[i][k] = -1
            if m_prim[k][i] != m_prim[k][j]:
                m_prim[k][i] = -1

        m_prim = np.delete(m_prim, j, axis=0)
        m_prim = np.delete(m_prim, j, axis=1)

        for k in range(n):
            if semantic_set_ids[k] > j:
                semantic_set_ids[k] -= 1

        n_prim = m_prim.shape[0]

    inter_relations: List[List[int]] = []
    for i in range(n_prim):
        for j in range(n_prim):
            if i != j and m_prim[i][j] == ENTAILMENT:
                inter_relations.append([i, j])

    return {"c": semantic_set_ids, "R": inter_relations}


def eliminate_redundant_relations(edges: Sequence[Sequence[int]]) -> List[List[int]]:
    """Transitive reduction of a DAG: remove direct edge (u, v) if an alternate path exists."""
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    non_redundant: List[List[int]] = []
    for u, v in list(graph.edges()):
        graph.remove_edge(u, v)
        if not nx.has_path(graph, u, v):
            non_redundant.append([u, v])
        graph.add_edge(u, v)
    return non_redundant


def build_hierarchy(
    entailment_matrix: Sequence[Sequence[int]],
    unique_responses: Sequence[str],
) -> Dict[str, object]:
    """
    Build the semantic inclusion DAG rooted at total ignorance (-1), adding:
    1. Closed-world filling nodes for any parent cluster with only a single observed child
       (e.g. "queen elizabeth but not queen elizabeth ii" -> theta_3 in Figure 2).
    2. One unobserved tail node ("other unobserved answers" -> theta_5 in Figure 2).
    """
    res = get_semantic_ids_and_hierarchy(unique_responses, entailment_matrix)
    raw_relations: List[List[int]] = copy.deepcopy(res["R"])  # type: ignore[arg-type]
    cluster_belonging: List[int] = copy.deepcopy(res["c"])  # type: ignore[arg-type]

    g_temp = nx.DiGraph(raw_relations)
    relations_with_root = copy.deepcopy(raw_relations)

    clusters_list = sorted(list(set(cluster_belonging)))
    nodes_in_rel = set(chain.from_iterable(raw_relations))

    root_nodes = [
        node for node, out_deg in g_temp.out_degree() if out_deg == 0
    ] + [k for k in clusters_list if k not in nodes_in_rel]
    # Deduplicate while preserving order
    root_nodes = list(dict.fromkeys(root_nodes))

    for root in root_nodes:
        relations_with_root.append([root, -1])

    cluster2names: Dict[str, str] = {}
    for cluster in clusters_list:
        members = [
            unique_responses[idx]
            for idx, cid in enumerate(cluster_belonging)
            if cid == cluster
        ]
        cluster2names[str(cluster)] = " / ".join(members)

    relations = eliminate_redundant_relations(relations_with_root)

    parents: List[int] = []
    for rel in relations:
        if rel[1] not in parents:
            parents.append(rel[1])

    closed_relations = relations[:]
    nodes2names = copy.deepcopy(cluster2names)
    nodes2names["-1"] = "Θ (Any possible answer)"

    max_cid = max(cluster_belonging) if cluster_belonging else 0
    k = 1
    filling_nodes: List[str] = []

    for parent in parents:
        if parent == -1:
            continue
        children = [rel[0] for rel in relations if rel[1] == parent]
        if len(children) == 1:
            single_child = children[0]
            new_node_id = max_cid + k
            closed_relations.append([new_node_id, parent])
            filling_name = f"{nodes2names[str(parent)]} (excluding {nodes2names[str(single_child)]})"
            filling_nodes.append(filling_name)
            nodes2names[str(new_node_id)] = filling_name
            k += 1

    # Final element in Theta for unobserved answers semantically unrelated to observed ones
    tail_node_id = max_cid + k
    closed_relations.append([tail_node_id, -1])
    tail_name = "Other unobserved answers"
    filling_nodes.append(tail_name)
    nodes2names[str(tail_node_id)] = tail_name

    return {
        "relation": closed_relations,
        "inter_cluster_relations": raw_relations,
        "filling_nodes": filling_nodes,
        "cluster_belonging": cluster_belonging,
        "unique_responses": list(unique_responses),
        "nodes2names": nodes2names,
    }


def build_frame_of_discernment(hierarchy_info: Dict[str, object]) -> Dict[str, object]:
    """
    Step 3: Construct the frame of discernment Theta = {theta_1, ..., theta_{|Theta|}}
    from leaf nodes of the closed semantic hierarchy and encode every cluster as a subset of Theta.
    """
    nodes2names: Dict[str, str] = hierarchy_info["nodes2names"]  # type: ignore[assignment]
    relations: List[List[int]] = hierarchy_info["relation"]  # type: ignore[assignment]

    c_nodes = list(nodes2names.keys())
    parent_ids = {str(rel[1]) for rel in relations}
    omega = [c for c in c_nodes if c not in parent_ids]

    c_bin = np.zeros((len(omega), len(c_nodes)), dtype=int)
    to_treat = c_nodes[:]

    for i, leaf in enumerate(omega):
        c_bin[i, c_nodes.index(leaf)] = 1
        to_treat.remove(leaf)

    k = 0
    while to_treat:
        candidate = to_treat[k]
        ready = True
        children: List[int] = []
        for rel in relations:
            if str(rel[1]) == candidate:
                if str(rel[0]) in to_treat:
                    ready = False
                    break
                children.append(rel[0])

        if ready:
            k = 0
            to_treat.remove(candidate)
            cand_col = c_nodes.index(candidate)
            for child in children:
                child_col = c_nodes.index(str(child))
                c_bin[:, cand_col] |= c_bin[:, child_col]
        else:
            k += 1

    c_dec = [_bin_vec_to_dec(c_bin[:, col]) for col in range(len(c_nodes))]
    c_dec2bin = {c_dec[i]: c_bin[:, i] for i in range(len(c_nodes))}
    c_dec2set = {c_dec[i]: _vector_to_set_expression(c_bin[:, i]) for i in range(len(c_nodes))}

    return {
        "C": c_nodes,
        "Omega": omega,
        "Omega_names": [nodes2names[o] for o in omega],
        "C_bin": c_bin,
        "C_dec": c_dec,
        "Omega_dec": max(c_dec) if c_dec else 0,
        "Omega_size": len(omega),
        "C_dec2C_bin": c_dec2bin,
        "C_dec2set_name": c_dec2set,
    }


def compute_evse_and_se(
    responses: Sequence[str],
    sequence_probabilities: Sequence[float],
    entailment_matrix_unique: Sequence[Sequence[int]],
) -> EVSEResult:
    """
    Full EVSE (Steps 2-5) and SE computation given M sampled responses, their
    EOS-inclusive sequence probabilities p(s | x), and the pairwise entailment matrix
    over unique responses `list(dict.fromkeys(responses))`.

    Note on duplicate sampled sequences (Equation 1 & Step 1 of EACL 2026 paper):
    S_obs is the *set* of unique observed sequences (|S_obs| <= M). Each unique sequence
    s in S_obs contributes its true model probability p(s | x) once to m(c | x) and
    m(Theta | x) = 1 - sum_{s in S_obs} p(s | x).
    """
    if len(responses) != len(sequence_probabilities):
        raise ValueError("`responses` and `sequence_probabilities` must have the same length.")
    if not responses:
        raise ValueError("At least one sampled response is required.")

    # Deduplicate observed sequences S_obs while preserving first-seen order.
    # If two samples produce the exact same string, average their reported probabilities
    # to absorb minor floating-point noise while counting the unique event s only once.
    prob_buckets: Dict[str, List[float]] = {}
    for resp, prob in zip(responses, sequence_probabilities):
        prob_buckets.setdefault(resp, []).append(float(prob))

    unique_responses = list(prob_buckets.keys())
    unique_probs = [float(np.mean(prob_buckets[r])) for r in unique_responses]

    total_obs_prob = sum(unique_probs)
    if total_obs_prob > 1.0:
        logger.warning(
            "Sum of unique sequence probabilities (%.4f) exceeded 1.0; normalizing to 1.0.",
            total_obs_prob,
        )
        unique_probs = [p / total_obs_prob for p in unique_probs]
        total_obs_prob = 1.0

    # Step 2 & Step 3: Hierarchy and Frame of Discernment
    hierarchy_info = build_hierarchy(entailment_matrix_unique, unique_responses)
    discernment_info = build_frame_of_discernment(hierarchy_info)

    cluster_belonging: List[int] = hierarchy_info["cluster_belonging"]  # type: ignore[assignment]
    nodes2names: Dict[str, str] = hierarchy_info["nodes2names"]  # type: ignore[assignment]
    c_nodes: List[str] = discernment_info["C"]  # type: ignore[assignment]
    c_dec: List[int] = discernment_info["C_dec"]  # type: ignore[assignment]

    cluster_ids = sorted(list(set(cluster_belonging)))
    cluster_probs = [0.0] * len(cluster_ids)
    for resp_idx, cid in enumerate(cluster_belonging):
        cluster_probs[cid] += unique_probs[resp_idx]

    # Classical Semantic Entropy SE (in bits) over observed semantic clusters
    se_bits = compute_semantic_entropy_from_cluster_probs(cluster_probs)

    # Step 4: Mass Assignment
    focal_sets: List[int] = []
    focal_masses: List[float] = []
    focal_names: List[str] = []

    for cid in cluster_ids:
        node_pos = c_nodes.index(str(cid))
        focal_sets.append(c_dec[node_pos])
        focal_masses.append(cluster_probs[cid])
        focal_names.append(nodes2names[str(cid)])

    unobserved_mass = max(0.0, 1.0 - sum(cluster_probs))
    if unobserved_mass > 1e-6:
        focal_sets.append(int(discernment_info["Omega_dec"]))
        focal_masses.append(unobserved_mass)
        focal_names.append(nodes2names["-1"])

    # Step 5: Pignistic Probability & EVSE (Jousselme entropy in bits)
    frame_size = int(discernment_info["Omega_size"])
    evse_bits, bet_p = jousselme_entropy(focal_sets, focal_masses, frame_size)

    total_cluster_p = sum(cluster_probs)
    clusters_summary = []
    for cid in cluster_ids:
        members = [
            unique_responses[idx]
            for idx, assigned in enumerate(cluster_belonging)
            if assigned == cid
        ]
        node_pos = c_nodes.index(str(cid))
        subset_expr = discernment_info["C_dec2set_name"][c_dec[node_pos]]  # type: ignore[index]
        clusters_summary.append(
            {
                "cluster_id": cid,
                "members": members,
                "raw_mass": cluster_probs[cid],
                "normalized_prob_se": (cluster_probs[cid] / total_cluster_p) if total_cluster_p > 0 else 0.0,
                "theta_subset": subset_expr,
            }
        )

    inter_rels = [
        (int(pair[0]), int(pair[1]))
        for pair in hierarchy_info["inter_cluster_relations"]  # type: ignore[union-attr]
    ]

    return EVSEResult(
        evse=evse_bits,
        se=se_bits,
        unobserved_mass=unobserved_mass,
        unique_responses=unique_responses,
        unique_probabilities=unique_probs,
        cluster_assignments=cluster_belonging,
        inter_cluster_relations=inter_rels,
        clusters_summary=clusters_summary,
        focal_sets_names=focal_names,
        focal_masses=focal_masses,
        frame_elements=list(discernment_info["Omega_names"]),  # type: ignore[arg-type]
        pignistic_probabilities=bet_p,
    )
