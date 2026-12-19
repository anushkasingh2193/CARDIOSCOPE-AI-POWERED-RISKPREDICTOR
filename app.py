"""Streamlit entry point for the Cardioscope demonstration app."""

import streamlit as st

from cardioscope.core import (
    COUNTRY_GEOGRAPHY,
    ModelIntegrityError,
    load_model,
    load_model_metrics,
    preprocess_input,
)


@st.cache_resource
def get_model():
    """Load the checksum-verified model once per Streamlit process."""
    return load_model()


def yes_no(label: str) -> int:
    return st.selectbox(label, [0, 1], format_func=lambda value: "Yes" if value else "No")


def main() -> None:
    st.set_page_config(page_title="Cardioscope", page_icon="❤️", layout="wide")
    st.title("Cardioscope Heart Attack Risk Predictor")
    st.warning(
        "Educational demonstration only — this model is not a medical device, diagnosis, "
        "or substitute for advice from a qualified clinician. If you have chest pain or "
        "other urgent symptoms, contact your local emergency service."
    )
    st.write(
        "Enter health and lifestyle information to see the model's experimental risk estimate."
    )

    try:
        metrics = load_model_metrics()
        model = get_model()
    except (ModelIntegrityError, OSError, ValueError) as error:
        st.error(f"The verified prediction model could not be loaded: {error}")
        st.stop()

    st.error(
        f"Validation warning: untouched-holdout ROC-AUC is {metrics['roc_auc']:.3f} and "
        f"recall is {metrics['recall']:.1%}. This is approximately random performance. "
        "Results below are retained only to demonstrate the software pipeline and are not "
        "reliable health-risk estimates."
    )

    with st.form("patient_info"):
        st.header("Personal information")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=50)
            sex = st.selectbox("Sex", ["Female", "Male"])
            country = st.selectbox("Country", list(COUNTRY_GEOGRAPHY))
            diet = st.selectbox("Diet", ["Average", "Healthy", "Unhealthy"])
        with col2:
            systolic_bp = st.number_input(
                "Systolic blood pressure", min_value=90, max_value=200, value=120
            )
            diastolic_bp = st.number_input(
                "Diastolic blood pressure", min_value=60, max_value=120, value=80
            )
            cholesterol = st.number_input(
                "Cholesterol (mg/dL)", min_value=100, max_value=400, value=200
            )
            triglycerides = st.number_input(
                "Triglycerides (mg/dL)", min_value=30, max_value=800, value=150
            )
            bmi = st.number_input("BMI", min_value=15.0, max_value=50.0, value=25.0, step=0.1)
            heart_rate = st.number_input(
                "Resting heart rate (bpm)", min_value=40, max_value=120, value=72
            )

        st.header("Medical history")
        col1, col2, col3 = st.columns(3)
        with col1:
            diabetes = yes_no("Diabetes")
            family_history = yes_no("Family history of heart disease")
            previous_heart_problems = yes_no("Previous heart problems")
        with col2:
            smoking = yes_no("Smoking")
            obesity = yes_no("Obesity")
            medication_use = yes_no("Medication use")
        with col3:
            alcohol_consumption = yes_no("Alcohol consumption")
            stress_level = st.slider("Stress level", 1, 10, 5)
            physical_activity = st.slider("Physical activity days per week", 0, 7, 3)

        st.header("Lifestyle factors")
        col1, col2 = st.columns(2)
        with col1:
            exercise_hours = st.number_input(
                "Exercise hours per week", min_value=0.0, max_value=40.0, value=5.0, step=0.5
            )
            sedentary_hours = st.number_input(
                "Sedentary hours per day", min_value=0.0, max_value=16.0, value=6.0, step=0.5
            )
        with col2:
            sleep_hours = st.number_input("Sleep hours per day", min_value=4, max_value=12, value=7)
            income = st.number_input(
                "Annual income (USD)",
                min_value=10000,
                max_value=300000,
                value=100000,
                step=1000,
            )

        submitted = st.form_submit_button("Estimate risk")

    if not submitted:
        return

    patient = {
        "Age": age,
        "Sex": sex,
        "Cholesterol": cholesterol,
        "Heart Rate": heart_rate,
        "Diabetes": diabetes,
        "Family History": family_history,
        "Smoking": smoking,
        "Obesity": obesity,
        "Alcohol Consumption": alcohol_consumption,
        "Exercise Hours Per Week": exercise_hours,
        "Diet": diet,
        "Previous Heart Problems": previous_heart_problems,
        "Medication Use": medication_use,
        "Stress Level": stress_level,
        "Sedentary Hours Per Day": sedentary_hours,
        "Income": income,
        "BMI": bmi,
        "Triglycerides": triglycerides,
        "Physical Activity Days Per Week": physical_activity,
        "Sleep Hours Per Day": sleep_hours,
        "Country": country,
        "Systolic_BP": systolic_bp,
        "Diastolic_BP": diastolic_bp,
    }

    try:
        features = preprocess_input(patient)
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Prediction could not be calculated: {error}")
        return

    st.subheader("Experimental model result")
    if prediction == 1:
        st.error(f"Elevated model estimate ({probability:.2%} probability)")
        st.write(
            "Consider discussing your cardiovascular health and risk factors with a qualified "
            "healthcare professional. This result alone does not establish your medical risk."
        )
    else:
        st.success(f"Lower model estimate ({probability:.2%} probability)")
        st.write(
            "Continue evidence-based preventive care and regular check-ups. A lower model "
            "estimate does not rule out cardiovascular disease."
        )

    st.caption(
        "Limitations: this model was trained on a public tabular dataset and has not been "
        "prospectively or clinically validated. Do not use it to make treatment decisions."
    )


if __name__ == "__main__":
    main()
