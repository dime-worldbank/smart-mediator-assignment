"""
Smart Mediator Assignment Package.

This package provides an LP-based algorithm for optimizing mediator
assignments in court mediation systems.
"""

from .config import AlgorithmConfig
from .core import (
    CaseProtocol,
    SimpleCase,
    MediatorProtocol,
    SimpleMediator,
    MediatorBelief,
    BeliefState,
    AssignmentIssue,
    MediatorProfile,
    MediatorRoster,
)
from .solver import LPSolver, QPSolver, AssignmentDistribution, SolverError
from .algorithm import (
    compute_posterior,
    update_belief,
    update_belief_batch,
    generate_phantom_cases,
    ArrivalPool,
    ARRIVAL_WINDOW_DAYS,
    build_arrival_pool,
    generate_phantom_cases_from_pool,
    get_strategy,
    VAEstimationConfig,
    MediatorVAEstimate,
    CasePrediction,
    VAEstimationResult,
    VAModel,
    estimate_va,
    estimate_va_from_prepared,
    BeliefEngine,
    estimate_va_as_of,
    initial_mediator_sds,
    classify_unmapped_cell,
    mediator_treatment_shares,
    estimate_lognormal_duration_params,
    clean_hazard_sample,
    simplify_case_types,
    LEGACY_2_SIMPLIFIED_CTYPE,
)
from .assignment import (
    MediatorRecommendation,
    RecommendationResult,
    get_recommendations,
    get_recommendations_batch,
)

__version__ = "0.5.0"

__all__ = [
    # Config
    "AlgorithmConfig",
    # Core types
    "CaseProtocol",
    "SimpleCase",
    "MediatorProtocol",
    "SimpleMediator",
    "MediatorBelief",
    "BeliefState",
    # Eligibility
    "AssignmentIssue",
    "MediatorProfile",
    "MediatorRoster",
    # Solver
    "LPSolver",
    "QPSolver",
    "SolverError",
    "AssignmentDistribution",
    # Algorithm - Bayesian
    "compute_posterior",
    "update_belief",
    "update_belief_batch",
    "generate_phantom_cases",
    "ArrivalPool",
    "ARRIVAL_WINDOW_DAYS",
    "build_arrival_pool",
    "generate_phantom_cases_from_pool",
    "get_strategy",
    # Algorithm - VA Estimation
    "VAEstimationConfig",
    "MediatorVAEstimate",
    "CasePrediction",
    "VAEstimationResult",
    "VAModel",
    "estimate_va",
    "estimate_va_from_prepared",
    # Case-type taxonomy (shared by VA + duration)
    "LEGACY_2_SIMPLIFIED_CTYPE",
    "simplify_case_types",
    # Belief engine (shared with the RCT simulation)
    "BeliefEngine",
    "estimate_va_as_of",
    "initial_mediator_sds",
    # Arms for cells missing from the RCT mapping
    "classify_unmapped_cell",
    "mediator_treatment_shares",
    # Duration estimation
    "estimate_lognormal_duration_params",
    "clean_hazard_sample",
    # Assignment
    "MediatorRecommendation",
    "RecommendationResult",
    "get_recommendations",
    "get_recommendations_batch",
]
