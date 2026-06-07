"""Moteur DOE de l'application Plan d'Expérience TISSERAND V12 finale."""

from .designs import (
    DesignResult,
    FactorSpec,
    box_behnken_design,
    central_composite_design,
    full_factorial,
    hadamard_screening,
    replicate_design,
    taguchi_array,
    taguchi_design,
)
from .diagnostics import DiagnosticResult, compute_diagnostics
from .modeling import AnalysisConfig, DOEModelResult, fit_doe_model
from .optimization import ResponseGoal, optimize_responses
from .guidance import PlanRecommendation, recommend_plan
from .confirmation import ConfirmationAssessment, assess_confirmation
from .validation import DesignValidation, validate_design

__all__ = [
    "AnalysisConfig",
    "DOEModelResult",
    "DesignResult",
    "DesignValidation",
    "DiagnosticResult",
    "FactorSpec",
    "ResponseGoal",
    "PlanRecommendation",
    "ConfirmationAssessment",
    "box_behnken_design",
    "central_composite_design",
    "compute_diagnostics",
    "fit_doe_model",
    "full_factorial",
    "hadamard_screening",
    "optimize_responses",
    "replicate_design",
    "taguchi_array",
    "taguchi_design",
    "validate_design",
    "recommend_plan",
    "assess_confirmation",
]
