"""
Page 8: Interactive Placement Prediction Interface.
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.data_loader import load_model_metadata
from dashboard.components.theme import render_kpi_card, render_page_header
from src.ml.predict import PredictionInputError, predict_placement
from src.ml.train_models import MODEL_DISPLAY_NAMES
from src.preprocessing.validation import EXPECTED_CATEGORIES


def render(metadata: dict | None = None) -> None:
    """Render the interactive student placement prediction form."""
    meta = metadata if metadata is not None else load_model_metadata()
    default_key = meta.get("best_model_key", "logistic_regression")
    model_keys = list(MODEL_DISPLAY_NAMES.keys())
    default_index = model_keys.index(default_key) if default_key in model_keys else 0

    render_page_header(
        title="Placement Prediction",
        subtitle="Estimate campus placement probability using the persisted, leak-free Scikit-learn pipelines.",
        badge="ML Inference",
    )

    st.warning(
        "**Disclaimer:** Predictions are statistical estimates derived from a small historical dataset "
        "(215 student records) and do **not** guarantee actual placement outcomes. "
        "Salary and student IDs are never accepted as prediction inputs."
    )

    selected_model = st.selectbox(
        "Select Trained Classification Model",
        options=model_keys,
        index=default_index,
        format_func=lambda k: (
            f"{MODEL_DISPLAY_NAMES[k]} (Recommended Default)"
            if k == default_key
            else MODEL_DISPLAY_NAMES[k]
        ),
        help="Logistic Regression is the default based on highest 5-fold Train CV ROC-AUC and lowest overfitting gap.",
    )

    with st.form("placement_prediction_form"):
        st.subheader("Student Profile Inputs (12 Predictors)")
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", options=sorted(EXPECTED_CATEGORIES["gender"]))
            ssc_p = st.number_input(
                "SSC (10th) Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=72.0,
                step=0.5,
            )
            ssc_b = st.selectbox("SSC Board", options=sorted(EXPECTED_CATEGORIES["ssc_b"]))
            hsc_p = st.number_input(
                "HSC (12th) Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=70.0,
                step=0.5,
            )

        with col2:
            hsc_b = st.selectbox("HSC Board", options=sorted(EXPECTED_CATEGORIES["hsc_b"]))
            hsc_s = st.selectbox("HSC Stream", options=sorted(EXPECTED_CATEGORIES["hsc_s"]))
            degree_t = st.selectbox(
                "Undergraduate Degree Type",
                options=sorted(EXPECTED_CATEGORIES["degree_t"]),
            )
            degree_p = st.number_input(
                "Degree Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=68.0,
                step=0.5,
            )

        with col3:
            workex = st.selectbox(
                "Prior Work Experience",
                options=sorted(EXPECTED_CATEGORIES["workex"]),
                help="Indicates prior work experience (not specifically internship count).",
            )
            etest_p = st.number_input(
                "Employability Test Score (%)",
                min_value=0.0,
                max_value=100.0,
                value=75.0,
                step=0.5,
                help="Employability test score (not a direct technical skills list).",
            )
            specialisation = st.selectbox(
                "MBA Specialisation",
                options=sorted(EXPECTED_CATEGORIES["specialisation"]),
            )
            mba_p = st.number_input(
                "MBA Percentage (%)",
                min_value=0.0,
                max_value=100.0,
                value=63.0,
                step=0.5,
            )

        submitted = st.form_submit_button("Predict Placement Outcome", type="primary")

    if submitted:
        student_payload = {
            "ssc_p": float(ssc_p),
            "hsc_p": float(hsc_p),
            "degree_p": float(degree_p),
            "etest_p": float(etest_p),
            "mba_p": float(mba_p),
            "gender": gender,
            "ssc_b": ssc_b,
            "hsc_b": hsc_b,
            "hsc_s": hsc_s,
            "degree_t": degree_t,
            "workex": workex,
            "specialisation": specialisation,
        }
        try:
            prediction = predict_placement(student_payload, model_name=selected_model)[0]
        except (PredictionInputError, FileNotFoundError) as exc:
            st.error(f"Prediction failed: {exc}")
            return

        status = prediction["predicted_status"]
        prob_placed = prediction["probability_placed"]
        prob_not_placed = prediction["probability_not_placed"]

        st.markdown("---")
        st.subheader("Prediction Result")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card(
                "Predicted Status",
                status,
                "Classification output",
                variant="placed" if status == "Placed" else "not-placed",
            )
        with r2:
            render_kpi_card(
                "Probability of Placed",
                f"{prob_placed * 100:.2f}%" if prob_placed is not None else "N/A",
                "Positive class (1)",
                variant="placed",
            )
        with r3:
            render_kpi_card(
                "Probability of Not Placed",
                f"{prob_not_placed * 100:.2f}%" if prob_not_placed is not None else "N/A",
                "Negative class (0)",
                variant="not-placed",
            )
        with r4:
            render_kpi_card(
                "Model Used",
                prediction["model_name"],
                "Persisted pipeline",
                variant="accent",
            )

        if prob_placed is not None:
            st.progress(min(max(float(prob_placed), 0.0), 1.0), text=f"Estimated Placement Probability: {prob_placed * 100:.1f}%")
