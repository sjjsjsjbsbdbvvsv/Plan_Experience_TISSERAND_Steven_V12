from __future__ import annotations

import html
import io
import json
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from doe.advisor import GOAL_QUESTIONS, PlanAdvice, PlanOption, StudyNeeds, advise_plan
from doe.blocking import block_confounding
from doe.conclusions import CAREFUL, RELIABLE, Conclusion, conclude
from doe.confirmation import assess_confirmation
from doe.designs import (
    DesignResult,
    FactorSpec,
    box_behnken_design,
    central_composite_design,
    code_physical,
    full_factorial,
    hadamard_screening,
    replicate_design,
    taguchi_design,
)
from doe.diagnostics import DiagnosticResult, compute_diagnostics
from doe.interactions import CLEAR, analyze_interactions, interaction_table
from doe.modeling import AnalysisConfig, DOEModelResult, fit_doe_model
from doe.optimization import ResponseGoal, optimize_responses
from doe.plots import (
    influence_plot,
    interaction_matrix,
    interaction_plot,
    main_effects_plot,
    normal_plot_standardized_effects,
    observed_vs_predicted,
    pareto_standardized_effects,
    residuals_four_in_one,
    response_surface,
)
from doe.reporting import build_pdf_report, dataframe_to_excel_bytes
from doe.screening import (
    alias_structure,
    definitive_screening,
    fractional_factorial,
    plackett_burman,
)
from doe.splitplot import split_plot_design, split_plot_repeats
from doe.storage import (
    OBSERVATION_COLUMN,
    apply_edits,
    merge_imported_results,
    new_token,
    read_project,
    read_results_file,
    write_project,
)
from doe.validation import DesignValidation, validate_design

st.set_page_config(page_title="DOE TISSERAND V13 (moteur)", layout="wide", page_icon="🧪")


# -----------------------------------------------------------------------------
# Etat de l'application
# -----------------------------------------------------------------------------

def _default_factor_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Nom": "Température moule",
                "Type": "Quantitatif",
                "Unité": "°C",
                "Bas": 30.0,
                "Centre": 40.0,
                "Haut": 50.0,
                "Niveaux_personnalisés": "",
                "Difficile_à_changer": False,
            },
            {
                "Nom": "Pression maintien",
                "Type": "Quantitatif",
                "Unité": "bar",
                "Bas": 300.0,
                "Centre": 400.0,
                "Haut": 500.0,
                "Niveaux_personnalisés": "",
                "Difficile_à_changer": False,
            },
            {
                "Nom": "Temps maintien",
                "Type": "Quantitatif",
                "Unité": "s",
                "Bas": 4.0,
                "Centre": 7.0,
                "Haut": 10.0,
                "Niveaux_personnalisés": "",
                "Difficile_à_changer": False,
            },
            {
                "Nom": "Vitesse injection",
                "Type": "Quantitatif",
                "Unité": "mm/s",
                "Bas": 40.0,
                "Centre": 60.0,
                "Haut": 80.0,
                "Niveaux_personnalisés": "",
                "Difficile_à_changer": False,
            },
        ]
    )


def _default_response_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Réponse": "Masse pièce",
                "Unité": "g",
                "Objectif": "Cible",
                "Limite_basse": 19.7,
                "Cible": 20.0,
                "Limite_haute": 20.3,
            }
        ]
    )


def initialize_state() -> None:
    defaults: dict[str, Any] = {
        "factor_table": _default_factor_table(),
        "response_table": _default_response_table(),
        "design_result": None,
        "design_validation": None,
        "experiment_data": pd.DataFrame(),
        "models": {},
        "diagnostics": {},
        "conclusions": {},
        "analysis_units": {},
        "project_name": "Optimisation procédé",
        "ui_mode": "Parcours guidé",
        "study_goal": "comprendre",
        "maximum_runs": 20,
        "extremes_risky": False,
        "simulation": False,
        "smallest_effect": None,
        "usual_variation": None,
        "optimization_results": None,
        "confirmation_results": {},
        "last_plan_choice": {},
        "discard_pieces": 5,
        "measure_pieces": 3,
        "stabilization_minutes": 5,
        "save_token": None,
        "save_error": None,
        "editor_version": 0,
        "current_run": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# -----------------------------------------------------------------------------
# Fonctions utilitaires
# -----------------------------------------------------------------------------

def parse_levels(text: Any) -> list[str]:
    if text is None or pd.isna(text):
        return []
    return [part.strip() for part in str(text).replace(",", ";").split(";") if part.strip()]


def factor_specs_from_table(table: pd.DataFrame) -> list[FactorSpec]:
    factors: list[FactorSpec] = []
    for _, row in table.dropna(subset=["Nom"]).iterrows():
        name = str(row["Nom"]).strip()
        if not name:
            continue
        factor_type = str(row.get("Type", "Quantitatif"))
        levels = parse_levels(row.get("Niveaux_personnalisés", ""))
        if factor_type == "Catégoriel":
            if len(levels) < 2:
                raise ValueError(f"Le facteur catégoriel '{name}' doit avoir au moins deux niveaux.")
            factor = FactorSpec(
                name=name,
                kind="categorical",
                low=levels[0],
                high=levels[-1],
                levels=levels,
                unit=str(row.get("Unité", "") or ""),
                hard_to_change=bool(row.get("Difficile_à_changer", False)),
            )
        else:
            numeric_levels: list[float] = []
            if levels:
                try:
                    numeric_levels = [float(level) for level in levels]
                except ValueError as exc:
                    raise ValueError(
                        f"Les niveaux personnalisés du facteur '{name}' doivent être numériques."
                    ) from exc
            if numeric_levels:
                low, high = min(numeric_levels), max(numeric_levels)
            else:
                if pd.isna(row["Bas"]) or pd.isna(row["Haut"]):
                    raise ValueError(f"Renseignez les valeurs Bas et Haut du facteur '{name}'.")
                low, high = float(row["Bas"]), float(row["Haut"])
            if low >= high:
                raise ValueError(f"Facteur '{name}' : la valeur Bas doit être inférieure à Haut.")
            center = float(row["Centre"]) if pd.notna(row.get("Centre")) else (low + high) / 2
            if not low < center < high:
                center = (low + high) / 2
            factor = FactorSpec(
                name=name,
                kind="integer" if factor_type == "Entier" else "quantitative",
                low=low,
                high=high,
                center=center,
                levels=numeric_levels,
                unit=str(row.get("Unité", "") or ""),
                hard_to_change=bool(row.get("Difficile_à_changer", False)),
            )
        factors.append(factor)
    if not factors:
        raise ValueError("Définissez au moins un facteur.")
    return factors


def ignored_centers(table: pd.DataFrame, factors: list[FactorSpec]) -> list[str]:
    """Facteurs dont le centre saisi est hors des bornes et remplacé par le milieu."""
    typed = {str(row["Nom"]).strip(): row.get("Centre") for _, row in table.iterrows()}
    return [
        factor.name
        for factor in factors
        if factor.kind != "categorical"
        and pd.notna(typed.get(factor.name))
        and not np.isclose(float(typed[factor.name]), factor.midpoint())
    ]


def response_names() -> list[str]:
    table = st.session_state.response_table
    return [str(value).strip() for value in table["Réponse"].dropna() if str(value).strip()]


def factor_metadata_from_specs(factors: list[FactorSpec]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for factor in factors:
        metadata[factor.name] = {
            "kind": factor.kind,
            "low": factor.low,
            "center": factor.midpoint(),
            "high": factor.high,
            "levels": factor.physical_levels(),
            "unit": factor.unit,
            "hard_to_change": factor.hard_to_change,
        }
    return metadata


def format_number(value: Any, digits: int = 3, unavailable: str = "—") -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return unavailable
    if not np.isfinite(numeric):
        return unavailable
    return f"{numeric:.{digits}f}"


def model_status_html(diagnostic: DiagnosticResult) -> str:
    colors = {
        "Modèle acceptable": ("#166534", "#dcfce7"),
        "Précautions nécessaires": ("#9a3412", "#ffedd5"),
        "Modèle à améliorer": ("#991b1b", "#fee2e2"),
        "Modèle saturé": ("#991b1b", "#fee2e2"),
    }
    foreground, background = colors.get(diagnostic.status, ("#334155", "#f1f5f9"))
    return (
        f'<div style="display:inline-block;padding:0.55rem 0.9rem;border-radius:0.65rem;'
        f'background:{background};color:{foreground};font-weight:700;border:1px solid {foreground};">'
        f'{diagnostic.status}</div>'
    )


def create_design(
    plan_label: str,
    factors: list[FactorSpec],
    *,
    randomize: bool,
    seed: int,
    blocks: int,
    center_points: int,
    taguchi_name: str,
    hadamard_runs: int,
    alpha_mode: str,
    replicates: int,
) -> DesignResult:
    # Avec des répétitions, les blocs portent sur le plan répété et non sur le plan de base.
    requested_blocks = blocks
    if replicates > 1 or any(factor.hard_to_change for factor in factors):
        blocks = 1
    if plan_label == "Factoriel complet":
        result = full_factorial(factors, randomize=randomize, seed=seed, blocks=blocks)
    elif plan_label == "Criblage Hadamard":
        result = hadamard_screening(
            factors,
            runs=hadamard_runs,
            randomize=randomize,
            seed=seed,
            center_points=center_points,
            blocks=blocks,
        )
    elif plan_label == "Factoriel fractionnaire":
        result = fractional_factorial(
            factors,
            runs=hadamard_runs,
            center_points=center_points,
            randomize=randomize,
            seed=seed,
            blocks=blocks,
        )
    elif plan_label == "Plackett-Burman":
        result = plackett_burman(
            factors, runs=None, center_points=center_points, randomize=randomize, seed=seed, blocks=blocks
        )
    elif plan_label == "Criblage définitif":
        result = definitive_screening(
            factors, center_points=max(1, center_points), randomize=randomize, seed=seed, blocks=blocks
        )
    elif plan_label == "Taguchi":
        result = taguchi_design(
            factors,
            taguchi_name,
            randomize=randomize,
            seed=seed,
            blocks=blocks,
        )
    elif plan_label == "Plan composite centré (CCD)":
        result = central_composite_design(
            factors,
            alpha_mode="rotatable" if alpha_mode == "Rotatable" else "face",
            center_points=center_points,
            randomize=randomize,
            seed=seed,
            blocks=blocks,
        )
    elif plan_label == "Box-Behnken":
        result = box_behnken_design(
            factors,
            center_points=center_points,
            randomize=randomize,
            seed=seed,
            blocks=blocks,
        )
    else:
        raise ValueError(f"Type de plan inconnu : {plan_label}")

    if any(factor.hard_to_change for factor in factors):
        result = split_plot_design(
            result,
            factors,
            **split_plot_repeats(result, factors, max(replicates, requested_blocks)),
            blocks=requested_blocks,
            randomize=randomize,
            seed=seed,
        )
    elif replicates > 1:
        result.metadata["blocks"] = requested_blocks
        result = replicate_design(result, replicates=replicates, seed=seed)
    result.metadata["plan_id"] = new_token()
    return result


def empty_measurements(result: DesignResult) -> pd.DataFrame:
    data = result.design.copy()
    for response in response_names():
        data[response] = np.nan
    data[OBSERVATION_COLUMN] = ""
    return data


def measurement_count() -> int:
    data = st.session_state.experiment_data
    columns = [name for name in response_names() if name in data.columns]
    return int(data[columns].notna().any(axis=1).sum()) if columns else 0


def reset_analysis() -> None:
    st.session_state.models = {}
    st.session_state.diagnostics = {}
    st.session_state.conclusions = {}
    st.session_state.optimization_results = None
    st.session_state.confirmation_results = {}


def activate_design(result: DesignResult, validation: DesignValidation, source: dict[str, Any]) -> None:
    st.session_state.design_result = result
    st.session_state.design_validation = validation
    st.session_state.experiment_data = empty_measurements(result)
    st.session_state.editor_version += 1
    st.session_state.current_run = None
    st.session_state.last_plan_choice = source
    reset_analysis()
    autosave()


_SCREENING_PLANS = {"factorial_full", "screening_hadamard", "fractional_factorial", "plackett_burman"}


def validation_for_plan(result: DesignResult) -> DesignValidation:
    rsm = result.metadata.get("plan_type") in {"ccd", "box_behnken", "definitive_screening", "d_optimal"}
    coded = result.coded_design
    if result.metadata.get("plan_type") in _SCREENING_PLANS and result.metadata.get("center_points"):
        # Les points centraux s'ajoutent à la table : l'équilibre se juge sur les sommets.
        names = [name for name in coded if name not in {"StdOrder", "RunOrder", "Block", "WholePlot", "Replicate"}]
        coded = coded[(coded[names] != 0).any(axis=1)]
    return validate_design(coded, require_pairwise_balance=not rsm)


def analysis_frame(use_coded: bool) -> pd.DataFrame:
    result: DesignResult = st.session_state.design_result
    experiment = st.session_state.experiment_data.reset_index(drop=True)
    base = result.design.copy()
    if use_coded:
        base = code_physical(base, factor_specs_from_table(st.session_state.factor_table))
    base = base.reset_index(drop=True)
    for response in response_names():
        if response in experiment.columns:
            base[response] = pd.to_numeric(experiment[response], errors="coerce")
    if OBSERVATION_COLUMN in experiment.columns:
        base[OBSERVATION_COLUMN] = experiment[OBSERVATION_COLUMN]
    return base


def ask_and_advise(factors: list[FactorSpec]) -> PlanAdvice:
    """Pose les questions simples et renvoie le plan conseillé."""
    st.markdown("### Quel plan me faut-il ?")
    state = st.session_state
    left, right = st.columns([2, 1])
    # Les mélanges n'ont pas encore leur écran de saisie ni d'analyse.
    goals = [goal for goal in GOAL_QUESTIONS if goal != "formule"]
    state.study_goal = left.radio(
        "Que cherchez-vous ?",
        goals,
        index=goals.index(state.study_goal) if state.study_goal in goals else 0,
        format_func=GOAL_QUESTIONS.get,
    )
    state.maximum_runs = int(
        right.number_input(
            "Combien d'essais au maximum ?",
            min_value=4,
            max_value=10000,
            value=int(state.maximum_runs),
            step=1,
        )
    )
    state.extremes_risky = left.checkbox(
        "Pousser tous les réglages à l'extrême en même temps est risqué", value=state.extremes_risky
    )
    state.simulation = left.checkbox(
        "Les résultats viennent d'une simulation (Moldflow, Creo...)", value=state.simulation
    )
    with st.expander("Je connais la variation normale de mes mesures (facultatif)"):
        state.usual_variation = st.number_input(
            "Écart-type de mesures refaites au même réglage",
            min_value=0.0,
            value=state.usual_variation,
            format="%g",
        )
        state.smallest_effect = st.number_input(
            "Plus petit effet intéressant à voir, dans l'unité de la mesure",
            min_value=0.0,
            value=state.smallest_effect,
            format="%g",
        )
    needs = StudyNeeds(
        goal=state.study_goal,
        maximum_runs=state.maximum_runs,
        extremes_risky=state.extremes_risky,
        simulation=state.simulation,
        smallest_effect=state.smallest_effect or None,
        usual_variation=state.usual_variation or None,
    )
    # Construire les plans prend une fraction de seconde : on ne recommence que si une réponse change.
    question = repr((factors, needs))
    if state.get("advice_question") != question:
        state.advice = advise_plan(factors, needs)
        state.advice_question = question
    return state.advice


def show_advice(advice: PlanAdvice) -> PlanOption:
    """Affiche le plan conseillé et les autres possibilités, et renvoie celui qui est choisi."""
    options = [("Plan conseillé", advice.best), *advice.alternatives]
    position = 0
    if len(options) > 1:
        position = st.radio(
            "Plan",
            range(len(options)),
            format_func=lambda index: (
                f"{options[index][0]} : {options[index][1].title}, {options[index][1].runs} essais"
            ),
            key=f"advice_choice_{abs(hash(st.session_state.advice_question))}",
        )
    option = options[position][1]
    st.markdown(
        f'''<div class="doe-card"><h4>{html.escape(option.title)}</h4>
        <b>{option.runs} essais</b><br>
        <span class="doe-help">{html.escape(option.reason)}</span></div>''',
        unsafe_allow_html=True,
    )
    st.markdown("**Ce plan montrera :** " + ", ".join(option.learns) + ".")
    for limit in option.limits:
        st.warning(limit)
    if option is advice.best:
        for note in advice.notes:
            st.caption(note)
    return option


def response_unit(response: str) -> str:
    rows = st.session_state.response_table
    match = rows.loc[rows["Réponse"] == response, "Unité"] if "Réponse" in rows else []
    return str(match.iloc[0] or "") if len(match) else ""


def show_conclusion(conclusion: Conclusion) -> None:
    text = f"**{conclusion.confidence}.** " + " ".join(conclusion.confidence_reasons)
    {RELIABLE: st.success, CAREFUL: st.warning}.get(conclusion.confidence, st.error)(text)
    for sentence in conclusion.sentences():
        st.markdown(f"- {sentence}")
    st.info(f"**Et maintenant ?** {conclusion.next_step}")


def project_json_bytes() -> bytes:
    result: DesignResult | None = st.session_state.design_result
    payload: dict[str, Any] = {
        "project_name": st.session_state.project_name,
        "factors": st.session_state.factor_table.to_dict(orient="records"),
        "responses": st.session_state.response_table.to_dict(orient="records"),
        "metadata": result.metadata if result else {},
        "experiment_data": st.session_state.experiment_data.to_dict(orient="records"),
        "coded_design": result.coded_design.to_dict(orient="records") if result else [],
        "study_goal": st.session_state.study_goal,
        "maximum_runs": st.session_state.maximum_runs,
        "protocol": {
            "stabilization_minutes": st.session_state.stabilization_minutes,
            "discard_pieces": st.session_state.discard_pieces,
            "measure_pieces": st.session_state.measure_pieces,
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")


def autosave() -> None:
    """Enregistre le projet sur le serveur, sous l'adresse privée affichée dans le navigateur."""
    if st.session_state.design_result is None:
        return
    if st.session_state.save_token is None:
        st.session_state.save_token = new_token()
    try:
        write_project(st.session_state.save_token, project_json_bytes())
        st.session_state.save_error = None
    except OSError as exc:
        st.session_state.save_error = str(exc)
    st.query_params["projet"] = st.session_state.save_token


def latest_measurements() -> pd.DataFrame:
    """Dernières mesures enregistrées, y compris depuis un autre appareil."""
    current = st.session_state.experiment_data
    if st.session_state.save_token is None:
        return current
    try:
        content = read_project(st.session_state.save_token)
    except OSError:
        return current
    if content is None:
        return current
    payload = json.loads(content)
    plan_id = st.session_state.design_result.metadata.get("plan_id")
    if payload.get("metadata", {}).get("plan_id") != plan_id:
        raise ValueError(
            "Le plan a été remplacé depuis un autre appareil. Rechargez la page pour l'ouvrir."
        )
    stored = pd.DataFrame(payload.get("experiment_data", []))
    if len(stored) != len(current) or list(stored.columns) != list(current.columns):
        return current
    for response in response_names():
        stored[response] = pd.to_numeric(stored[response], errors="coerce").astype(float)
    return stored


def save_measurements_table(data: pd.DataFrame) -> None:
    st.session_state.experiment_data = data
    st.session_state.editor_version += 1
    reset_analysis()
    autosave()


def load_project_json(uploaded: Any) -> None:
    payload = json.load(uploaded)
    st.session_state.project_name = payload.get("project_name", "Projet DOE")
    st.session_state.factor_table = pd.DataFrame(payload.get("factors", []))
    st.session_state.response_table = pd.DataFrame(payload.get("responses", []))
    design = pd.DataFrame(payload.get("experiment_data", []))
    coded = pd.DataFrame(payload.get("coded_design", []))
    metadata = payload.get("metadata", {})
    saved_goal = str(payload.get("study_goal", st.session_state.study_goal))
    # Les projets de la V12 utilisaient d'autres libellés.
    saved_goal = {"Optimiser": "regler", "Robustesse": "robustesse"}.get(saved_goal, saved_goal)
    st.session_state.study_goal = saved_goal if saved_goal in GOAL_QUESTIONS else "comprendre"
    st.session_state.maximum_runs = int(payload.get("maximum_runs", st.session_state.maximum_runs))
    protocol = payload.get("protocol", {})
    st.session_state.stabilization_minutes = int(protocol.get("stabilization_minutes", st.session_state.stabilization_minutes))
    st.session_state.discard_pieces = int(protocol.get("discard_pieces", st.session_state.discard_pieces))
    st.session_state.measure_pieces = int(protocol.get("measure_pieces", st.session_state.measure_pieces))
    if not design.empty and not coded.empty:
        factor_columns = [factor.name for factor in factor_specs_from_table(st.session_state.factor_table)]
        physical_design = design[
            [column for column in ["StdOrder", "RunOrder", "Block", "WholePlot", "Replicate", *factor_columns] if column in design]
        ].copy()
        metadata.setdefault("plan_id", new_token())
        for response in response_names():
            if response not in design:
                design[response] = np.nan
            design[response] = pd.to_numeric(design[response], errors="coerce").astype(float)
        if OBSERVATION_COLUMN not in design:
            design[OBSERVATION_COLUMN] = ""
        design[OBSERVATION_COLUMN] = design[OBSERVATION_COLUMN].fillna("").astype(str)
        st.session_state.design_result = DesignResult(physical_design, coded, metadata)
        st.session_state.experiment_data = design
        st.session_state.design_validation = validation_for_plan(st.session_state.design_result)
    else:
        st.session_state.design_result = None
        st.session_state.design_validation = None
        st.session_state.experiment_data = pd.DataFrame()
    reset_analysis()
    st.session_state.editor_version += 1
    st.session_state.current_run = None
    for editor_key in ("factor_editor_v121", "response_editor_v121"):
        st.session_state.pop(editor_key, None)


def restore_from_address() -> None:
    """Rouvre le projet indiqué dans l'adresse, par exemple après une mise en veille du téléphone."""
    token = st.query_params.get("projet")
    if not token or st.session_state.save_token is not None:
        return
    try:
        content = read_project(token)
        if content is None:
            raise ValueError("sauvegarde introuvable sur ce serveur")
        load_project_json(io.BytesIO(content))
        st.session_state.save_token = token
    except Exception as exc:
        st.query_params.clear()
        st.warning(f"Le projet de cette adresse n'a pas pu être rouvert : {exc}.")


def next_run_to_measure(data: pd.DataFrame, responses: list[str], after: int = 0) -> int:
    """Prochain essai incomplet, en respectant l'ordre de réalisation."""
    incomplete = data.loc[data[responses].isna().any(axis=1), "RunOrder"].astype(int).tolist()
    following = [run for run in incomplete if run > after]
    return (following or incomplete or [int(data["RunOrder"].max())])[0]


def single_run_entry(responses: list[str]) -> None:
    """Saisie d'un essai à la fois, lisible sur un téléphone."""
    if not responses:
        st.error("Aucune réponse n'est définie.")
        return
    try:
        data = latest_measurements()
    except ValueError as exc:
        st.error(str(exc))
        return
    if not data.equals(st.session_state.experiment_data):
        st.session_state.experiment_data = data
        st.session_state.editor_version += 1
        reset_analysis()

    runs = sorted(data["RunOrder"].astype(int))
    if st.session_state.current_run not in runs:
        st.session_state.current_run = next_run_to_measure(data, responses)
    run = st.session_state.current_run
    position = runs.index(run)
    row_index = data.index[data["RunOrder"].astype(int) == run][0]
    row = data.loc[row_index]

    done = int(data[responses].notna().all(axis=1).sum())
    if done == len(data):
        st.success("Tous les essais sont mesurés. Passez à l'onglet Analyser.")
    title = f"Essai {run} sur {len(runs)}"
    if data["Block"].nunique() > 1:
        title += f" — bloc {row['Block']}"
        if position and data.loc[data["RunOrder"].astype(int) == runs[position - 1], "Block"].iloc[0] != row["Block"]:
            st.info(f"Début du bloc {row['Block']} : terminez le bloc précédent avant de continuer.")
    if "WholePlot" in data and (
        position == 0
        or data.loc[data["RunOrder"].astype(int) == runs[position - 1], "WholePlot"].iloc[0] != row["WholePlot"]
    ):
        st.info(
            "Nouveau groupe d'essais : refaites entièrement le réglage des facteurs difficiles à changer, "
            "même si la valeur est la même."
        )
    st.markdown(f"### {title}")

    lines = []
    for factor in factor_specs_from_table(st.session_state.factor_table):
        value = row[factor.name]
        shown = f"{value:.6g}" if isinstance(value, (int, float, np.number)) else str(value)
        lines.append(
            f'<div class="doe-setting"><span>{html.escape(factor.name)}</span>'
            f"<b>{html.escape(shown)} {html.escape(factor.unit)}</b></div>"
        )
    st.markdown(f'<div class="doe-card">{"".join(lines)}</div>', unsafe_allow_html=True)

    table = st.session_state.response_table.set_index("Réponse")
    widget_scope = f"{st.session_state.design_result.metadata.get('plan_id')}_{run}"
    with st.form(f"run_form_{widget_scope}", enter_to_submit=False):
        values: dict[str, float | None] = {}
        for response in responses:
            unit = table["Unité"].get(response) if "Unité" in table else None
            suffix = f" ({unit})" if isinstance(unit, str) and unit else ""
            current = row[response]
            values[response] = st.number_input(
                f"{response}{suffix}",
                value=float(current) if pd.notna(current) else None,
                step=0.001,
                format="%.10g",
                placeholder="Moyenne des pièces mesurées",
                key=f"run_{widget_scope}_{response}",
            )
        note = st.text_input(
            "Observation",
            value=str(row[OBSERVATION_COLUMN] or ""),
            placeholder="Incident, réglage modifié…",
            key=f"run_{widget_scope}_note",
        )
        submitted = st.form_submit_button(
            "Enregistrer et passer au suivant", type="primary", use_container_width=True
        )
    if submitted:
        for response, value in values.items():
            data.loc[row_index, response] = np.nan if value is None else float(value)
        data.loc[row_index, OBSERVATION_COLUMN] = note
        save_measurements_table(data)
        if all(value is not None for value in values.values()):
            st.session_state.current_run = next_run_to_measure(data, responses, after=run)
            st.toast(f"Essai {run} enregistré.")
        else:
            st.toast(f"Essai {run} enregistré, mesures incomplètes.")
        st.rerun()

    previous, following = st.columns(2)
    if previous.button("Essai précédent", disabled=position == 0, width="stretch"):
        st.session_state.current_run = runs[position - 1]
        st.rerun()
    if following.button("Essai suivant", disabled=position == len(runs) - 1, width="stretch"):
        st.session_state.current_run = runs[position + 1]
        st.rerun()


def table_entry(responses: list[str], disabled_columns: list[str]) -> None:
    """Saisie de tous les essais dans un tableau."""
    st.caption(
        "Saisissez plusieurs résultats à la suite, puis cliquez sur « Enregistrer les mesures ». "
        "Aucun recalcul n'est lancé tant que vous n'avez pas validé."
    )
    before = st.session_state.experiment_data
    with st.form("experiment_data_form", clear_on_submit=False, enter_to_submit=False):
        edited = st.data_editor(
            before,
            width="stretch",
            hide_index=True,
            disabled=disabled_columns,
            num_rows="fixed",
            key=f"experiment_editor_{st.session_state.editor_version}",
        )
        submitted = st.form_submit_button(
            "Enregistrer les mesures", type="primary", use_container_width=True
        )
    if submitted:
        try:
            # Les mesures saisies entre-temps sur un autre appareil sont conservées.
            merged = apply_edits(
                latest_measurements(), before, edited, [*responses, OBSERVATION_COLUMN]
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        save_measurements_table(merged)
        st.toast("Mesures enregistrées.")
        st.rerun()


restore_from_address()


# -----------------------------------------------------------------------------
# En-tête
# -----------------------------------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.6rem; padding-bottom: 3rem;}
    div[data-testid="stMetric"] {background: #f8fafc; border: 1px solid #e5e7eb; padding: 0.75rem; border-radius: 0.75rem;}
    .doe-card {background:#ffffff; border:1px solid #e5e7eb; border-radius:0.85rem; padding:1rem 1.15rem; margin:0.4rem 0 0.9rem 0;}
    .doe-card h4 {margin-top:0; color:#0f172a;}
    .doe-help {color:#475569; font-size:0.95rem;}
    .doe-setting {display:flex; justify-content:space-between; gap:1rem; padding:0.55rem 0; border-bottom:1px solid #e5e7eb; color:#0f172a; font-size:1.1rem;}
    .doe-setting:last-child {border-bottom:none;}
    .doe-setting b {white-space:nowrap; font-size:1.25rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Plan d'Expérience TISSERAND — V13 (moteur)")
st.caption(
    "Créer le plan, saisir les essais, comprendre les facteurs influents, prévoir les réponses, "
    "optimiser les réglages et confirmer le résultat — avec un parcours guidé et tous les détails experts disponibles."
)

with st.sidebar:
    st.session_state.project_name = st.text_input("Nom du projet", st.session_state.project_name)
    st.session_state.ui_mode = st.radio(
        "Mode d'utilisation",
        ["Parcours guidé", "Mode expert"],
        index=0 if st.session_state.ui_mode == "Parcours guidé" else 1,
        help="Le parcours guidé affiche uniquement les choix essentiels. Le mode expert donne accès à tous les réglages statistiques.",
    )
    st.markdown("### Projet")
    st.download_button(
        "Sauvegarder le projet JSON",
        data=project_json_bytes(),
        file_name="projet_doe_v12.json",
        mime="application/json",
        width="stretch",
    )
    project_upload = st.file_uploader("Charger un projet JSON", type=["json"])
    if project_upload is not None and st.button("Importer le projet", width="stretch"):
        try:
            load_project_json(project_upload)
            # Un projet importé reçoit sa propre adresse : il n'écrase pas le précédent.
            st.session_state.save_token = None
            st.query_params.clear()
            autosave()
            st.success("Projet chargé.")
            st.rerun()
        except Exception as exc:
            st.error(f"Import impossible : {exc}")
    if st.session_state.save_error:
        st.error(
            "Sauvegarde automatique impossible : téléchargez régulièrement le projet JSON. "
            f"({st.session_state.save_error})"
        )
    elif st.session_state.save_token:
        st.caption(
            "Sauvegarde automatique active. Ouvrez la même adresse sur un autre appareil pour "
            "continuer la saisie. Toute personne qui a cette adresse peut modifier le projet."
        )
    st.markdown("---")
    st.info(
        "Toutes les fonctions de la V11 sont conservées. Le parcours guidé masque seulement les options avancées pour accélérer l'utilisation."
    )
    st.caption("Randomisation activée par défaut. Toute désactivation doit être justifiée par une contrainte procédé.")

configuration_tab, execution_tab, analysis_tab, optimization_tab, report_tab = st.tabs(
    ["1. Créer le plan", "2. Réaliser les essais", "3. Analyser", "4. Optimiser et confirmer", "5. Rapport"]
)


# -----------------------------------------------------------------------------
# Onglet 1 : plan
# -----------------------------------------------------------------------------

with configuration_tab:
    st.subheader("Définir l'étude")
    st.markdown(
        '<div class="doe-card"><b>Principe :</b> définissez les facteurs, les niveaux et les réponses. '
        "L'application recommande ensuite un plan, mais tous les choix manuels restent disponibles.</div>",
        unsafe_allow_html=True,
    )

    measured_runs = measurement_count()
    replace_allowed = True
    if measured_runs:
        replace_allowed = st.checkbox(
            f"Autoriser le remplacement du plan : les mesures de {measured_runs} essai(s) seront effacées",
            value=False,
            key=f"replace_plan_{st.session_state.editor_version}",
            help="Sauvegardez d'abord le projet JSON si vous voulez garder ces mesures.",
        )

    st.markdown("### Facteurs et réponses")
    st.caption(
        "Saisissez toutes les valeurs librement, puis cliquez sur « Enregistrer les facteurs et réponses ». "
        "La page ne se recharge pas à chaque cellule, ce qui évite les valeurs qui disparaissent sur une connexion lente."
    )
    with st.form("configuration_editor_form", clear_on_submit=False, enter_to_submit=False):
        st.markdown("#### Facteurs")
        factor_draft = st.data_editor(
            st.session_state.factor_table,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "Type": st.column_config.SelectboxColumn(
                    "Type", options=["Quantitatif", "Entier", "Catégoriel"], required=True
                ),
                "Difficile_à_changer": st.column_config.CheckboxColumn("Difficile à changer"),
                "Niveaux_personnalisés": st.column_config.TextColumn(
                    "Niveaux personnalisés",
                    help="Séparer par un point-virgule. Laissez vide pour utiliser uniquement Bas et Haut.",
                ),
            },
            key="factor_editor_v121",
        )

        st.markdown("#### Réponses")
        response_draft = st.data_editor(
            st.session_state.response_table,
            num_rows="dynamic",
            width="stretch",
            column_config={
                "Objectif": st.column_config.SelectboxColumn(
                    "Objectif", options=["Minimiser", "Maximiser", "Cible"], required=True
                )
            },
            key="response_editor_v121",
        )
        save_configuration = st.form_submit_button(
            "Enregistrer les facteurs et réponses",
            type="primary",
            use_container_width=True,
            disabled=not replace_allowed,
        )

    if save_configuration:
        st.session_state.factor_table = factor_draft.copy()
        st.session_state.response_table = response_draft.copy()
        st.session_state.design_result = None
        st.session_state.design_validation = None
        st.session_state.experiment_data = pd.DataFrame()
        reset_analysis()
        # Le prochain plan aura une nouvelle adresse : l'ancien reste disponible à la sienne.
        st.session_state.save_token = None
        st.query_params.clear()
        st.success("Facteurs et réponses enregistrés. Vous pouvez maintenant générer le plan.")
        st.rerun()

    advice: PlanAdvice | None = None
    try:
        current_factors = factor_specs_from_table(st.session_state.factor_table)
        ignored = ignored_centers(st.session_state.factor_table, current_factors)
        if ignored:
            st.warning(
                "Centre hors des valeurs Bas et Haut pour : " + ", ".join(ignored)
                + ". Le milieu de la plage est utilisé à la place."
            )
        advice = ask_and_advise(current_factors)
    except Exception as exc:
        st.error(f"Aucun plan ne peut être conseillé : {exc}")

    if advice is not None:
        chosen = show_advice(advice)
        if st.button(
            "Générer le plan recommandé" if chosen is advice.best else "Générer cet autre plan",
            type="primary",
            width="stretch",
            disabled=not replace_allowed,
        ):
            result = chosen.design
            validation = validation_for_plan(result)
            if validation.is_valid:
                result.metadata["plan_id"] = new_token()
                result.metadata["simulation"] = st.session_state.simulation
                activate_design(
                    result,
                    validation,
                    {"source": "recommandation", "objective": st.session_state.study_goal},
                )
                st.success(f"Plan créé et contrôlé : {len(result.design)} essais.")
            else:
                st.error("Création impossible : " + "; ".join(validation.errors))

    expert_expanded = st.session_state.ui_mode == "Mode expert"
    with st.expander("Options avancées de création du plan", expanded=expert_expanded):
        left, middle, right = st.columns(3)
        with left:
            custom_plan_label = st.selectbox(
                "Type de plan",
                [
                    "Factoriel complet",
                    "Factoriel fractionnaire",
                    "Plackett-Burman",
                    "Criblage définitif",
                    "Criblage Hadamard",
                    "Taguchi",
                    "Plan composite centré (CCD)",
                    "Box-Behnken",
                ],
                key="custom_plan_label",
            )
            custom_randomize = st.checkbox("Randomiser l'ordre", value=True, key="custom_randomize")
            custom_seed = st.number_input("Graine aléatoire", min_value=0, value=2026, step=1, key="custom_seed")
        with middle:
            custom_blocks = st.number_input("Nombre de blocs", min_value=1, value=1, step=1, key="custom_blocks")
            custom_replicates = st.number_input(
                "Répétitions du plan", min_value=1, value=1, step=1, key="custom_replicates"
            )
            custom_center_points = st.number_input(
                "Points centraux", min_value=0, value=5, step=1, key="custom_center_points"
            )
        with right:
            custom_taguchi_name = st.selectbox(
                "Table Taguchi", ["L4", "L8", "L9", "L16", "L18", "L27"], key="custom_taguchi"
            )
            custom_hadamard_runs = st.selectbox(
                "Essais (fractionnaire ou Hadamard)", [4, 8, 16, 32, 64], index=2, key="custom_hadamard"
            )
            custom_alpha_mode = st.selectbox(
                "CCD — points axiaux", ["Face centrée", "Rotatable"], key="custom_alpha_mode"
            )

        if st.button(
            "Générer le plan personnalisé", width="stretch", disabled=not replace_allowed
        ):
            try:
                factors = factor_specs_from_table(st.session_state.factor_table)
                result = create_design(
                    custom_plan_label,
                    factors,
                    randomize=custom_randomize,
                    seed=int(custom_seed),
                    blocks=int(custom_blocks),
                    center_points=int(custom_center_points),
                    taguchi_name=custom_taguchi_name,
                    hadamard_runs=int(custom_hadamard_runs),
                    alpha_mode=custom_alpha_mode,
                    replicates=int(custom_replicates),
                )
                validation = validation_for_plan(result)
                if not validation.is_valid:
                    raise ValueError("; ".join(validation.errors))
                activate_design(result, validation, {"source": "personnalisé"})
                st.success(f"Plan créé et contrôlé : {len(result.design)} essais.")
            except Exception as exc:
                st.error(f"Création impossible : {exc}")

    result = st.session_state.design_result
    validation = st.session_state.design_validation
    if result is not None:
        st.markdown("### Plan actif")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Essais", len(result.design))
        metric_cols[1].metric("Facteurs", len(factor_specs_from_table(st.session_state.factor_table)))
        metric_cols[2].metric("Blocs", result.metadata.get("blocks", 1))
        metric_cols[3].metric("Randomisé", "Oui" if result.metadata.get("randomized") else "Non")
        st.dataframe(result.design, width="stretch", hide_index=True)

        if result.metadata.get("plan_type") in {"fractional_factorial", "plackett_burman"}:
            names = [factor.name for factor in factor_specs_from_table(st.session_state.factor_table)]
            with st.expander("Effets que ce plan ne peut pas séparer"):
                st.dataframe(
                    alias_structure(result.coded_design[names]), width="stretch", hide_index=True
                )
        if result.design["Block"].nunique() > 1:
            factor_columns = [
                factor.name for factor in factor_specs_from_table(st.session_state.factor_table)
            ]
            confounding = block_confounding(result.design[factor_columns], result.design["Block"])
            mixed_mains = confounding[(confounding["Ordre"] == 1) & (confounding["Part_confondue"] > 0.001)]
            lost = confounding[(confounding["Ordre"] == 2) & (confounding["Part_confondue"] > 0.999)]
            if not mixed_mains.empty:
                st.warning(
                    "Effets de facteurs partiellement mélangés avec les blocs : "
                    + ", ".join(mixed_mains["Effet"])
                    + ". Essayez un autre nombre de blocs ou de répétitions."
                )
            if not lost.empty:
                st.warning(
                    "Avec ce nombre de blocs, ces effets ne peuvent pas être séparés des blocs : "
                    + ", ".join(lost["Effet"]) + ". Ne les interprétez pas."
                )
            if mixed_mains.empty:
                st.success("Les effets principaux des facteurs sont séparés des blocs.")
            st.caption("Réalisez tous les essais d'un bloc avant de passer au suivant.")
            with st.expander("Confusion entre les effets et les blocs"):
                st.dataframe(confounding, width="stretch", hide_index=True)

        if validation is not None:
            if validation.warnings:
                for warning in validation.warnings:
                    st.warning(warning)
            with st.expander("Contrôles d'équilibre, d'orthogonalité et détails du plan"):
                st.json(validation.metrics)
                st.dataframe(validation.column_balance, width="stretch", hide_index=True)
                st.dataframe(validation.pairwise_balance, width="stretch", hide_index=True)

        sheets = {
            "Plan réel": result.design,
            "Plan codé": result.coded_design,
            "Réponses": st.session_state.response_table,
            "Facteurs": st.session_state.factor_table,
        }
        st.download_button(
            "Télécharger le plan Excel",
            dataframe_to_excel_bytes(sheets),
            file_name="plan_experience_v12.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# -----------------------------------------------------------------------------
# Onglet 2 : exécution
# -----------------------------------------------------------------------------

with execution_tab:
    st.subheader("Feuille d'essais atelier")
    if st.session_state.design_result is None:
        st.info("Générez d'abord un plan dans l'onglet Créer le plan.")
    else:
        protocol_cols = st.columns(3)
        st.session_state.stabilization_minutes = int(
            protocol_cols[0].number_input(
                "Stabilisation par réglage (min)", min_value=0, value=int(st.session_state.stabilization_minutes)
            )
        )
        st.session_state.discard_pieces = int(
            protocol_cols[1].number_input(
                "Pièces à écarter", min_value=0, value=int(st.session_state.discard_pieces)
            )
        )
        st.session_state.measure_pieces = int(
            protocol_cols[2].number_input(
                "Pièces à mesurer", min_value=1, value=int(st.session_state.measure_pieces)
            )
        )
        st.markdown(
            f'''<div class="doe-card"><h4>Protocole recommandé</h4>
            Appliquer le réglage dans l'ordre indiqué, attendre <b>{st.session_state.stabilization_minutes} min</b>,
            écarter <b>{st.session_state.discard_pieces} pièces</b>, puis mesurer
            <b>{st.session_state.measure_pieces} pièces</b> selon la même méthode pour tous les essais.
            Tracer tout incident dans la colonne « Observation atelier ».</div>''',
            unsafe_allow_html=True,
        )

        upload = st.file_uploader("Importer des résultats CSV ou Excel", type=["csv", "xlsx"], key="data_upload")
        if upload is not None and st.button("Importer ces résultats", width="stretch"):
            try:
                imported = read_results_file(upload.getvalue(), upload.name)
                save_measurements_table(
                    merge_imported_results(
                        latest_measurements(),
                        imported,
                        factors=[
                            factor.name
                            for factor in factor_specs_from_table(st.session_state.factor_table)
                        ],
                        responses=response_names(),
                    )
                )
                st.success("Résultats importés.")
            except Exception as exc:
                st.error(f"Import impossible : {exc}")

        response_columns = response_names()
        disabled_columns = [
            column
            for column in st.session_state.experiment_data.columns
            if column not in [*response_columns, OBSERVATION_COLUMN]
        ]
        on_phone = "Mobi" in (st.context.headers.get("User-Agent") or "")
        entry_mode = st.radio(
            "Mode de saisie",
            ["Un essai à la fois", "Tableau complet"],
            index=0 if on_phone else 1,
            horizontal=True,
            key="entry_mode",
        )
        if entry_mode == "Un essai à la fois":
            single_run_entry(response_columns)
        else:
            table_entry(response_columns, disabled_columns)

        saved_data = st.session_state.experiment_data
        completeness = st.columns(max(1, len(response_columns)))
        total_complete = 0
        total_expected = max(1, len(saved_data) * max(1, len(response_columns)))
        for index, response in enumerate(response_columns):
            completed = int(pd.to_numeric(saved_data[response], errors="coerce").notna().sum())
            total_complete += completed
            completeness[index].metric(response, f"{completed}/{len(saved_data)} mesures")
        st.progress(min(1.0, total_complete / total_expected), text="Avancement de la saisie des réponses")

        csv_bytes = saved_data.to_csv(index=False).encode("utf-8-sig")
        excel_bytes = dataframe_to_excel_bytes({"Essais": saved_data})
        col_csv, col_excel = st.columns(2)
        col_csv.download_button("Télécharger CSV", csv_bytes, "essais_doe_v12.csv", "text/csv")
        col_excel.download_button(
            "Télécharger Excel",
            excel_bytes,
            "essais_doe_v12.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# -----------------------------------------------------------------------------
# Onglet 3 : analyse statistique
# -----------------------------------------------------------------------------

with analysis_tab:
    st.subheader("Comprendre les résultats")
    if st.session_state.design_result is None:
        st.info("Générez un plan et saisissez les réponses avant l'analyse.")
    else:
        factors = factor_specs_from_table(st.session_state.factor_table)
        factor_names = [factor.name for factor in factors]
        categorical = [factor.name for factor in factors if factor.kind == "categorical"]
        factor_metadata = factor_metadata_from_specs(factors)
        responses = response_names()
        if not responses:
            st.error("Aucune réponse n'est définie.")
        else:
            selected_response = st.selectbox("Réponse à analyser", responses, key="analysis_response")
            plan_type = st.session_state.design_result.metadata.get("plan_type")
            guided_interactions = plan_type not in {"screening_hadamard", "plackett_burman", "definitive_screening", "taguchi"}
            guided_quadratic = plan_type in {"ccd", "box_behnken"}
            planned_model = st.session_state.design_result.metadata.get("model")
            if planned_model:
                guided_interactions = bool(planned_model["include_interactions"])
                guided_quadratic = bool(planned_model["include_quadratic"])

            with st.expander(
                "Options avancées du modèle",
                expanded=st.session_state.ui_mode == "Mode expert",
            ):
                controls = st.columns(5)
                expert_interactions = controls[0].checkbox(
                    "Interactions à 2 facteurs", value=guided_interactions, key="analysis_interactions"
                )
                expert_quadratic = controls[1].checkbox(
                    "Termes quadratiques", value=guided_quadratic, key="analysis_quadratic"
                )
                expert_coded = controls[2].checkbox("Ajuster en unités codées", value=True, key="analysis_coded")
                alpha = controls[3].selectbox("Seuil α", [0.10, 0.05, 0.01], index=1, key="analysis_alpha")
                has_blocks = st.session_state.experiment_data["Block"].nunique() > 1
                block_selection = controls[4].selectbox(
                    "Effet de bloc",
                    ["Block", "Aucun"] if has_blocks else ["Aucun"],
                    key=f"analysis_block_{st.session_state.design_result.metadata.get('plan_id')}",
                )

            if st.session_state.ui_mode == "Parcours guidé":
                include_interactions = guided_interactions
                include_quadratic = guided_quadratic
                use_coded = True
                alpha_value = 0.05
                block_value = "Block" if has_blocks else "Aucun"
                st.caption(
                    "Réglage automatique : "
                    + ("effets principaux + interactions" if include_interactions else "effets principaux")
                    + (" + termes quadratiques" if include_quadratic else "")
                    + ", seuil α = 5 %."
                )
            else:
                include_interactions = expert_interactions
                include_quadratic = expert_quadratic
                use_coded = expert_coded
                alpha_value = float(alpha)
                block_value = block_selection

            if st.button("Analyser la réponse", type="primary", width="stretch"):
                try:
                    frame = analysis_frame(use_coded)
                    design_metadata = st.session_state.design_result.metadata
                    model_result = fit_doe_model(
                        frame,
                        response=selected_response,
                        factors=factor_names,
                        categorical_factors=categorical,
                        config=AnalysisConfig(
                            include_interactions=include_interactions,
                            include_quadratic=include_quadratic,
                            alpha=float(alpha_value),
                            deterministic=bool(design_metadata.get("simulation")),
                            hard_factors=design_metadata.get("hard_factors", []),
                            whole_plot_column="WholePlot" if design_metadata.get("split_plot") else None,
                            block_column=None if block_value == "Aucun" else block_value,
                        ),
                        model_units="coded" if use_coded else "physical",
                        factor_metadata=factor_metadata,
                    )
                    diagnostic_result = compute_diagnostics(model_result, alpha=float(alpha_value))
                    st.session_state.models[selected_response] = model_result
                    st.session_state.diagnostics[selected_response] = diagnostic_result
                    st.session_state.conclusions[selected_response] = conclude(
                        model_result, diagnostic_result, unit=response_unit(selected_response)
                    )
                    st.session_state.analysis_units[selected_response] = "codées" if use_coded else "physiques"
                    st.session_state.optimization_results = None
                    st.success("Analyse calculée.")
                except Exception as exc:
                    st.error(f"Analyse impossible : {exc}")

            result: DOEModelResult | None = st.session_state.models.get(selected_response)
            diagnostic: DiagnosticResult | None = st.session_state.diagnostics.get(selected_response)
            if result is not None and diagnostic is not None:
                if result.warnings:
                    for warning in result.warnings:
                        st.warning(warning)

                st.markdown(model_status_html(diagnostic), unsafe_allow_html=True)
                stats_cols = st.columns(6)
                stats_cols[0].metric("R²", format_number(result.fit_statistics.get("R2")))
                stats_cols[1].metric("R² ajusté", format_number(result.fit_statistics.get("R2_ajuste")))
                stats_cols[2].metric("R² prédit", format_number(result.fit_statistics.get("R2_predit")))
                stats_cols[3].metric("Erreur RMSE", format_number(result.fit_statistics.get("RMSE"), 4))
                stats_cols[4].metric("DDL résiduels", format_number(result.fit_statistics.get("DDL_residuels"), 0))
                stats_cols[5].metric("Condition X", format_number(result.fit_statistics.get("Condition_number"), 2))
                st.caption(
                    f"Modèle ajusté en unités {st.session_state.analysis_units.get(selected_response, 'codées')}. "
                    "Les réglages et prédictions restent affichés en unités atelier."
                )

                overview_tab, expert_tab, prediction_tab = st.tabs(
                    ["Résultats essentiels", "Détails experts", "Prédiction manuelle"]
                )

                with overview_tab:
                    st.markdown("### Conclusion automatique")
                    conclusion = st.session_state.conclusions[selected_response]
                    show_conclusion(conclusion)
                    if conclusion.simplified is not None and st.button(
                        "Garder seulement les effets démontrés",
                        help="Le modèle simplifié prévoit mieux de nouveaux essais.",
                    ):
                        simpler = conclusion.simplified
                        simpler_diagnostic = compute_diagnostics(simpler, alpha=float(alpha_value))
                        st.session_state.models[selected_response] = simpler
                        st.session_state.diagnostics[selected_response] = simpler_diagnostic
                        st.session_state.conclusions[selected_response] = conclude(
                            simpler, simpler_diagnostic, unit=response_unit(selected_response)
                        )
                        st.session_state.optimization_results = None
                        st.rerun()

                    physical_data = st.session_state.experiment_data.copy()
                    physical_data[selected_response] = pd.to_numeric(
                        physical_data[selected_response], errors="coerce"
                    )
                    physical_data = physical_data.dropna(subset=[selected_response])

                    if diagnostic.available:
                        st.plotly_chart(
                            pareto_standardized_effects(result, float(alpha_value)),
                            width="stretch",
                            config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                        )
                    else:
                        st.plotly_chart(
                            pareto_standardized_effects(result, float(alpha_value)),
                            width="stretch",
                        )

                    st.plotly_chart(
                        main_effects_plot(
                            physical_data,
                            factor_names,
                            selected_response,
                            model_result=result,
                        ),
                        width="stretch",
                        config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                    )

                    if len(factor_names) >= 2:
                        interactions = analyze_interactions(result)
                        for answer in interactions:
                            if answer.status == CLEAR:
                                st.success(answer.message)
                        st.caption(
                            "En couleur : interaction nette. En gris : aucune interaction visible, ou impossible "
                            "à dire avec ce plan (« ? »)."
                        )
                        st.plotly_chart(
                            interaction_matrix(interactions, selected_response),
                            width="stretch",
                            config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                        )
                        with st.expander("Détail de chaque paire"):
                            for answer in interactions:
                                st.markdown(f"- {answer.message}")
                            st.dataframe(interaction_table(interactions), width="stretch", hide_index=True)

                        interaction_cols = st.columns(2)
                        factor_x = interaction_cols[0].selectbox(
                            "Facteur horizontal",
                            factor_names,
                            key=f"interaction_x_{selected_response}",
                        )
                        trace_options = [factor for factor in factor_names if factor != factor_x]
                        factor_trace = interaction_cols[1].selectbox(
                            "Facteur représenté par les courbes",
                            trace_options,
                            key=f"interaction_trace_{selected_response}",
                        )
                        st.plotly_chart(
                            interaction_plot(physical_data, factor_x, factor_trace, selected_response),
                            width="stretch",
                            config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                        )

                    st.plotly_chart(
                        observed_vs_predicted(result),
                        width="stretch",
                        config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                    )
                    st.plotly_chart(
                        residuals_four_in_one(result, diagnostic),
                        width="stretch",
                        config={"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}},
                    )

                    if len(result.quantitative_factors) >= 2:
                        with st.expander("Surface de réponse et courbes de niveau", expanded=guided_quadratic):
                            surface_cols = st.columns(2)
                            sx = surface_cols[0].selectbox(
                                "Facteur X",
                                result.quantitative_factors,
                                key=f"surface_x_{selected_response}",
                            )
                            sy_options = [factor for factor in result.quantitative_factors if factor != sx]
                            sy = surface_cols[1].selectbox(
                                "Facteur Y",
                                sy_options,
                                key=f"surface_y_{selected_response}",
                            )
                            try:
                                surface, contour, _ = response_surface(result, sx, sy)
                                st.plotly_chart(surface, width="stretch", config={"displaylogo": False})
                                st.plotly_chart(contour, width="stretch", config={"displaylogo": False})
                                if not include_quadratic:
                                    st.caption(
                                        "Cette surface provient d'un modèle sans termes quadratiques : elle illustre la tendance dans le domaine, mais ne prouve pas un optimum intérieur."
                                    )
                            except Exception as exc:
                                st.warning(f"Surface indisponible : {exc}")

                with expert_tab:
                    summary_tab, anova_tab, effects_tab, influence_tab, tests_tab = st.tabs(
                        ["Modèle", "ANOVA", "Coefficients", "Influence", "Tests des résidus"]
                    )
                    with summary_tab:
                        st.code(result.formula, language="text")
                        if result.curvature.get("available"):
                            curvature_cols = st.columns(4)
                            curvature_cols[0].metric(
                                "Moyenne centre", format_number(result.curvature.get("mean_center"), 5)
                            )
                            curvature_cols[1].metric(
                                "Moyenne sommets", format_number(result.curvature.get("mean_corner"), 5)
                            )
                            curvature_cols[2].metric(
                                "Écart centre-sommets", format_number(result.curvature.get("difference"), 5)
                            )
                            curvature_cols[3].metric("p courbure", format_number(result.curvature.get("p"), 4))
                        st.json(result.fit_statistics)
                    with anova_tab:
                        if result.anova.empty:
                            st.warning("ANOVA indisponible pour ce modèle.")
                        else:
                            st.dataframe(result.anova, width="stretch", hide_index=True)
                        st.markdown("#### Erreur pure et manque d'ajustement")
                        st.dataframe(result.lack_of_fit, width="stretch", hide_index=True)
                        if result.lack_of_fit["Source"].eq("Erreur pure").sum() == 0:
                            st.warning(
                                "Aucune erreur pure n'est estimable. Ajoutez des répétitions de combinaisons identiques pour tester le manque d'ajustement."
                            )
                    with effects_tab:
                        st.dataframe(result.coefficients, width="stretch", hide_index=True)
                        st.plotly_chart(normal_plot_standardized_effects(result), width="stretch")
                    with influence_tab:
                        st.plotly_chart(influence_plot(result, diagnostic), width="stretch")
                        if "Alerte_globale" in diagnostic.influence.columns:
                            flagged = diagnostic.influence[diagnostic.influence["Alerte_globale"]]
                            if flagged.empty:
                                st.success("Aucune observation ne dépasse les seuils pratiques.")
                            else:
                                st.dataframe(flagged, width="stretch", hide_index=True)
                        st.markdown("#### Facteurs d'inflation de variance")
                        st.dataframe(diagnostic.vif, width="stretch", hide_index=True)
                    with tests_tab:
                        st.dataframe(diagnostic.tests, width="stretch", hide_index=True)
                        for message in diagnostic.messages:
                            st.info(message)

                with prediction_tab:
                    st.markdown("### Prévoir une combinaison de réglages")
                    prediction_values: dict[str, Any] = {}
                    prediction_cols = st.columns(min(3, len(factors)))
                    for index, factor in enumerate(factors):
                        with prediction_cols[index % len(prediction_cols)]:
                            label = f"{factor.name} ({factor.unit})" if factor.unit else factor.name
                            widget_key = f"predict_{selected_response}_{factor.name}"
                            if factor.kind == "categorical":
                                options = factor.physical_levels()
                                # Un changement de plan peut laisser dans la session une ancienne valeur
                                # qui n'existe plus dans les nouveaux niveaux. On la réinitialise avant
                                # de construire le widget pour éviter une erreur Streamlit.
                                if widget_key in st.session_state and st.session_state[widget_key] not in options:
                                    st.session_state[widget_key] = options[0]
                                prediction_values[factor.name] = st.selectbox(
                                    label,
                                    options,
                                    key=widget_key,
                                )
                            else:
                                minimum = float(factor.low)
                                maximum = float(factor.high)
                                default = float(factor.midpoint())
                                # Streamlit conserve les valeurs des widgets dans st.session_state.
                                # Si l'utilisateur modifie ensuite les bornes d'un facteur, l'ancienne
                                # valeur peut devenir hors plage et empêcher toute l'application de se
                                # lancer. On la ramène proprement au centre du nouveau domaine.
                                current = st.session_state.get(widget_key, default)
                                try:
                                    current_value = float(current)
                                except (TypeError, ValueError):
                                    current_value = default
                                if not np.isfinite(current_value) or current_value < minimum or current_value > maximum:
                                    st.session_state[widget_key] = default
                                prediction_values[factor.name] = st.number_input(
                                    label,
                                    min_value=minimum,
                                    max_value=maximum,
                                    value=default,
                                    key=widget_key,
                                )
                    if st.button("Calculer la prédiction", key=f"predict_button_{selected_response}"):
                        prediction = result.predict_physical(
                            pd.DataFrame([prediction_values]), alpha=float(alpha_value)
                        )
                        st.dataframe(prediction, width="stretch", hide_index=True)
                        mean = prediction.iloc[0]["mean"]
                        mean_low = prediction.iloc[0]["mean_ci_lower"]
                        mean_high = prediction.iloc[0]["mean_ci_upper"]
                        obs_low = prediction.iloc[0]["obs_ci_lower"]
                        obs_high = prediction.iloc[0]["obs_ci_upper"]
                        if np.isfinite(mean_low) and np.isfinite(obs_low):
                            st.success(
                                f"Réponse moyenne prévue : {mean:.5g}. IC de la moyenne : [{mean_low:.5g}, {mean_high:.5g}]. "
                                f"Plage probable d'une future observation : [{obs_low:.5g}, {obs_high:.5g}]."
                            )
                        else:
                            st.warning(
                                f"Réponse prévue : {mean:.5g}. Les intervalles ne sont pas estimables avec le modèle actuel."
                            )


# -----------------------------------------------------------------------------
# Onglet 4 : optimisation
# -----------------------------------------------------------------------------

with optimization_tab:
    st.subheader("Trouver un réglage puis le confirmer")
    models: dict[str, DOEModelResult] = st.session_state.models
    if not models:
        st.info("Analysez au moins une réponse dans l'onglet Analyser.")
    else:
        available = list(models)
        selected = st.multiselect("Réponses à optimiser", available, default=available)
        goals: list[ResponseGoal] = []

        with st.expander(
            "Objectifs et réglages avancés de l'optimiseur",
            expanded=st.session_state.ui_mode == "Mode expert",
        ):
            for response in selected:
                metadata_rows = st.session_state.response_table[
                    st.session_state.response_table["Réponse"] == response
                ]
                metadata = metadata_rows.iloc[0] if not metadata_rows.empty else None
                with st.container(border=True):
                    st.markdown(f"**{response}**")
                    cols = st.columns(5)
                    default_goal_label = str(metadata["Objectif"]) if metadata is not None else "Cible"
                    goal_label = cols[0].selectbox(
                        "Objectif",
                        ["Minimiser", "Maximiser", "Cible"],
                        index=["Minimiser", "Maximiser", "Cible"].index(default_goal_label),
                        key=f"goal_{response}",
                    )
                    observed = models[response].clean_original[response]
                    lower_default = (
                        float(metadata["Limite_basse"])
                        if metadata is not None and pd.notna(metadata["Limite_basse"])
                        else float(observed.min())
                    )
                    target_default = (
                        float(metadata["Cible"])
                        if metadata is not None and pd.notna(metadata["Cible"])
                        else float(observed.mean())
                    )
                    upper_default = (
                        float(metadata["Limite_haute"])
                        if metadata is not None and pd.notna(metadata["Limite_haute"])
                        else float(observed.max())
                    )
                    lower = cols[1].number_input("Limite basse", value=lower_default, key=f"lower_{response}")
                    target = cols[2].number_input("Cible", value=target_default, key=f"target_{response}")
                    upper = cols[3].number_input("Limite haute", value=upper_default, key=f"upper_{response}")
                    importance = cols[4].number_input(
                        "Importance", min_value=0.1, value=1.0, step=0.1, key=f"importance_{response}"
                    )
                    goal_map = {"Minimiser": "minimize", "Maximiser": "maximize", "Cible": "target"}
                    goals.append(
                        ResponseGoal(
                            response=response,
                            goal=goal_map[goal_label],
                            lower=float(lower),
                            target=float(target),
                            upper=float(upper),
                            importance=float(importance),
                        )
                    )
            samples = st.slider(
                "Nombre de combinaisons explorées",
                1000,
                50000,
                12000 if st.session_state.ui_mode == "Parcours guidé" else 20000,
                step=1000,
            )

        # En parcours guidé, les objectifs du tableau Réponses suffisent même si l'expander reste fermé.
        if not goals:
            for response in selected:
                metadata_rows = st.session_state.response_table[
                    st.session_state.response_table["Réponse"] == response
                ]
                metadata = metadata_rows.iloc[0] if not metadata_rows.empty else None
                observed = models[response].clean_original[response]
                goal_label = str(metadata["Objectif"]) if metadata is not None else "Cible"
                goal_map = {"Minimiser": "minimize", "Maximiser": "maximize", "Cible": "target"}
                goals.append(
                    ResponseGoal(
                        response=response,
                        goal=goal_map[goal_label],
                        lower=float(metadata["Limite_basse"]) if metadata is not None else float(observed.min()),
                        target=float(metadata["Cible"]) if metadata is not None else float(observed.mean()),
                        upper=float(metadata["Limite_haute"]) if metadata is not None else float(observed.max()),
                        importance=1.0,
                    )
                )
            samples = 12000

        if selected and st.button("Rechercher le meilleur réglage", type="primary", width="stretch"):
            try:
                optimized = optimize_responses(models, goals, samples=int(samples), top_n=25)
                st.session_state.optimization_results = optimized
                st.session_state.confirmation_results = {}
            except Exception as exc:
                st.error(f"Optimisation impossible : {exc}")

        optimized = st.session_state.optimization_results
        if isinstance(optimized, pd.DataFrame) and not optimized.empty:
            best = optimized.iloc[0]
            first_model = models[selected[0]] if selected else next(iter(models.values()))
            st.markdown("### Réglage recommandé")
            factor_cols = st.columns(min(4, len(first_model.factors)))
            for index, factor in enumerate(first_model.factors):
                metadata = first_model.factor_metadata.get(factor, {})
                unit = metadata.get("unit", "")
                value = best[factor]
                label = f"{factor} ({unit})" if unit else factor
                if isinstance(value, (int, float, np.number)):
                    factor_cols[index % len(factor_cols)].metric(label, f"{float(value):.5g}")
                else:
                    factor_cols[index % len(factor_cols)].metric(label, str(value))

            response_cols = st.columns(max(1, len(selected)))
            for index, response in enumerate(selected):
                prediction = float(best[f"Prediction_{response}"])
                desirability = float(best[f"Desirabilite_{response}"])
                response_cols[index].metric(
                    f"{response} prévu",
                    f"{prediction:.5g}",
                    delta=f"désirabilité {desirability:.3f}",
                    delta_color="off",
                )
            st.success(
                f"Désirabilité globale : {float(best['Desirabilite_globale']):.3f}. "
                "Ce réglage reste une prévision : réalisez l'essai de confirmation ci-dessous."
            )

            with st.expander("Afficher les 25 meilleures solutions"):
                st.dataframe(optimized, width="stretch", hide_index=True)

            if len(first_model.quantitative_factors) >= 2:
                with st.expander("Visualiser la zone recommandée", expanded=True):
                    surface_cols = st.columns(2)
                    sx = surface_cols[0].selectbox(
                        "Facteur X de la surface",
                        first_model.quantitative_factors,
                        key="opt_surface_x",
                    )
                    sy_options = [factor for factor in first_model.quantitative_factors if factor != sx]
                    sy = surface_cols[1].selectbox(
                        "Facteur Y de la surface",
                        sy_options,
                        key="opt_surface_y",
                    )
                    recommended_point = {factor: best[factor] for factor in first_model.factors}
                    try:
                        surface, contour, _ = response_surface(
                            first_model,
                            sx,
                            sy,
                            recommended_point=recommended_point,
                        )
                        st.plotly_chart(surface, width="stretch", config={"displaylogo": False})
                        st.plotly_chart(contour, width="stretch", config={"displaylogo": False})
                    except Exception as exc:
                        st.warning(f"Visualisation indisponible : {exc}")

            st.markdown("### Essai de confirmation")
            st.markdown(
                f'''<div class="doe-card">Appliquer le réglage recommandé, attendre la stabilisation, écarter
                <b>{st.session_state.discard_pieces} pièces</b>, puis mesurer au moins
                <b>{max(3, st.session_state.measure_pieces)} pièces</b>. Saisir les valeurs séparées par un point-virgule.</div>''',
                unsafe_allow_html=True,
            )
            confirmation_inputs: dict[str, str] = {}
            for response in selected:
                confirmation_inputs[response] = st.text_input(
                    f"Mesures de confirmation — {response}",
                    placeholder="Exemple : 20.01; 19.98; 20.03",
                    key=f"confirmation_values_{response}",
                )

            if st.button("Vérifier la confirmation", width="stretch"):
                assessments = {}
                for goal in goals:
                    response = goal.response
                    raw = confirmation_inputs.get(response, "")
                    try:
                        values = [
                            float(value.strip().replace(",", "."))
                            for value in raw.replace("\n", ";").split(";")
                            if value.strip()
                        ]
                        practical_tolerance = None
                        if goal.goal == "target":
                            practical_tolerance = min(
                                abs(goal.target - goal.lower), abs(goal.upper - goal.target)
                            )
                        model = st.session_state.models[response]
                        interval = model.predict_physical(
                            pd.DataFrame([best[model.factors]]), future_n=max(1, len(values))
                        ).iloc[0]
                        assessment = assess_confirmation(
                            values,
                            predicted_mean=float(best[f"Prediction_{response}"]),
                            prediction_low=float(interval["obs_ci_lower"]),
                            prediction_high=float(interval["obs_ci_upper"]),
                            practical_tolerance=practical_tolerance,
                        )
                        assessments[response] = assessment
                    except Exception as exc:
                        st.error(f"Confirmation impossible pour {response} : {exc}")
                st.session_state.confirmation_results = assessments

            if st.session_state.confirmation_results:
                for response, assessment in st.session_state.confirmation_results.items():
                    cols = st.columns(4)
                    cols[0].metric(f"{response} — moyenne mesurée", f"{assessment.observed_mean:.5g}")
                    cols[1].metric("Prévision", f"{assessment.predicted_mean:.5g}")
                    cols[2].metric("Écart", f"{assessment.absolute_error:+.5g}")
                    cols[3].metric("Statut", assessment.status)
                    if assessment.status == "Confirmé":
                        st.success(assessment.message)
                    elif assessment.status == "À investiguer":
                        st.warning(assessment.message)
                    else:
                        st.info(assessment.message)


# -----------------------------------------------------------------------------
# Onglet 5 : rapport
# -----------------------------------------------------------------------------

with report_tab:
    st.subheader("Rapport et export")
    if st.session_state.design_result is None:
        st.info("Aucun plan actif.")
    else:
        models = st.session_state.models
        diagnostics = st.session_state.diagnostics
        if not models:
            st.warning("Le rapport peut être exporté, mais aucune analyse n'a encore été calculée.")
        general_recommendations = [
            "Vérifier la stabilité du procédé et du système de mesure avant de conclure.",
            "Conserver la randomisation ou justifier toute restriction d'ordre.",
            "Réaliser au moins un essai de confirmation au réglage recommandé.",
        ]
        pdf = build_pdf_report(
            project_name=st.session_state.project_name,
            design=st.session_state.experiment_data,
            models=models,
            diagnostics=diagnostics,
            design_metadata=st.session_state.design_result.metadata,
            recommendations=[
                f"{response} : {conclusion.confidence}. " + " ".join(conclusion.sentences())
                for response, conclusion in st.session_state.conclusions.items()
            ]
            + general_recommendations,
            optimization=st.session_state.optimization_results
            if isinstance(st.session_state.optimization_results, pd.DataFrame)
            else None,
            confirmation=st.session_state.confirmation_results,
        )
        st.download_button(
            "Télécharger le rapport PDF",
            pdf,
            file_name="rapport_doe_v12_final.pdf",
            mime="application/pdf",
            type="primary",
        )
        sheets: dict[str, pd.DataFrame] = {
            "Essais": st.session_state.experiment_data,
            "Plan codé": st.session_state.design_result.coded_design,
            "Facteurs": st.session_state.factor_table,
            "Réponses": st.session_state.response_table,
        }
        for response, model in models.items():
            safe = response[:18]
            sheets[f"ANOVA {safe}"] = model.anova
            sheets[f"Coefficients {safe}"] = model.coefficients
            sheets[f"Influence {safe}"] = diagnostics[response].influence
        if isinstance(st.session_state.optimization_results, pd.DataFrame) and not st.session_state.optimization_results.empty:
            sheets["Optimisation"] = st.session_state.optimization_results
        if st.session_state.confirmation_results:
            sheets["Confirmation"] = pd.DataFrame(
                [
                    {
                        "Réponse": response,
                        "Moyenne mesurée": assessment.observed_mean,
                        "Prévision": assessment.predicted_mean,
                        "Écart": assessment.absolute_error,
                        "Statut": assessment.status,
                    }
                    for response, assessment in st.session_state.confirmation_results.items()
                ]
            )
        st.download_button(
            "Télécharger le dossier statistique Excel",
            dataframe_to_excel_bytes(sheets),
            file_name="dossier_statistique_doe_v12_final.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
