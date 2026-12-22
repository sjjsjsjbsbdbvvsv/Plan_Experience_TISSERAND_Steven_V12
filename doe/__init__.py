"""Moteur DOE de l'application Plan d'Expérience TISSERAND V13."""

from .advisor import PlanAdvice, PlanOption, StudyNeeds, advise_plan
from .conclusions import Conclusion, conclude
from .confirmation import ConfirmationAssessment, assess_confirmation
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
from .interactions import InteractionPair, analyze_interactions, interaction_table
from .lenth import LenthResult, lenth_analysis
from .mixture import mixture_design
from .modeling import (
    AnalysisConfig,
    DOEModelResult,
    box_cox,
    fit_doe_model,
    select_terms,
    verification_errors,
)
from .optimal import LinearConstraint, d_optimal_design
from .optimization import ResponseGoal, optimize_responses
from .power import detectable_effect, replicates_needed, two_level_power
from .robust import response_table, signal_to_noise, summarize_replicates
from .screening import (
    alias_structure,
    definitive_screening,
    fold_over,
    fractional_factorial,
    plackett_burman,
)
from .splitplot import split_plot_design
from .validation import DesignValidation, validate_design

__all__ = [
    "AnalysisConfig",
    "Conclusion",
    "ConfirmationAssessment",
    "DOEModelResult",
    "DesignResult",
    "DesignValidation",
    "DiagnosticResult",
    "FactorSpec",
    "InteractionPair",
    "LenthResult",
    "LinearConstraint",
    "PlanAdvice",
    "PlanOption",
    "ResponseGoal",
    "StudyNeeds",
    "advise_plan",
    "alias_structure",
    "analyze_interactions",
    "assess_confirmation",
    "box_behnken_design",
    "box_cox",
    "central_composite_design",
    "compute_diagnostics",
    "conclude",
    "d_optimal_design",
    "definitive_screening",
    "detectable_effect",
    "fit_doe_model",
    "fold_over",
    "fractional_factorial",
    "full_factorial",
    "hadamard_screening",
    "interaction_table",
    "lenth_analysis",
    "mixture_design",
    "optimize_responses",
    "plackett_burman",
    "replicate_design",
    "replicates_needed",
    "response_table",
    "select_terms",
    "signal_to_noise",
    "split_plot_design",
    "summarize_replicates",
    "taguchi_array",
    "taguchi_design",
    "two_level_power",
    "validate_design",
    "verification_errors",
]
