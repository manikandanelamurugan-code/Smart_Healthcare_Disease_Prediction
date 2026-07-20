# ==========================================================
# Smart Healthcare Disease Prediction
# Home Page
# ==========================================================

import streamlit as st
import os
from src.disease_info import disease_information
import plotly.express as px
# ==========================================================
# Page Configuration
# ==========================================================

st.set_page_config(
    page_title="Smart Healthcare Disease Prediction",
    page_icon="🏥",
    layout="wide"
)

# ==========================================================
# Session State
# ==========================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

# ==========================================================
# HOME PAGE
# ==========================================================

if st.session_state.page == "home":

    st.markdown(
        """
        <h1 style="text-align:center;
                   color:#0080FF;
                   font-size:50px;">
        🏥 Smart Healthcare Disease Prediction
        </h1>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================
    # Center Logo
    # ==========================

    col1, col2, col3 = st.columns([1,2,1])

    with col2:

        logo_path = os.path.join("images", "logo.png")

        if os.path.exists(logo_path):
            st.image(logo_path, width=350)
        else:
            st.warning("Place logo.png inside the images folder.")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        """
        <h2 style="text-align:center;color:#222;">
        Welcome to Smart Healthcare Disease Prediction
        </h2>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div style="text-align:center;font-size:20px;">

        This project predicts diseases based on the symptoms
        selected by the user using Machine Learning.

        <br>

        ✔ Machine Learning Based Prediction

        ✔ Accurate Disease Prediction

        ✔ Fast & User Friendly

        ✔ Educational Purpose Only

        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # ==========================
    # Features
    # ==========================

    st.subheader("✨ Features")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.success("🤖 Machine Learning")

    with c2:
        st.info("🩺 Disease Prediction")

    with c3:
        st.warning("⚡ Fast Results")

    st.markdown("---")

    st.subheader("📌 Project Information")

    st.write("**Project Name :** Smart Healthcare Disease Prediction")
    st.write("**Technology :** Python, Machine Learning, Streamlit")
    st.write("**Algorithms :** Decision Tree, Random Forest, KNN")
    st.write("**Dataset :** Disease Prediction Dataset")
    st.write("**Developer :** santhiya")

    st.markdown("---")

    # ==========================
    # Start Button
    # ==========================

    left, center, right = st.columns([2,2,2])

    with center:

        if st.button(
            "🚀 Start Prediction",
            use_container_width=True
        ):

            st.session_state.page = "prediction"
            st.rerun()

             # ==========================================================
# Prediction Page
# ==========================================================

elif st.session_state.page == "prediction":

    import pandas as pd
    import joblib

    # ----------------------------
    # Load Model
    # ----------------------------

    model = joblib.load("models/disease_prediction_model.pkl")
    label_encoder = joblib.load("models/label_encoder.pkl")
    feature_names = joblib.load("models/feature_names.pkl")

    # ----------------------------
    # Back Button
    # ----------------------------

    if st.button("⬅ Back to Home"):
        st.session_state.page = "home"
        st.rerun()

    st.title("🩺 Smart Healthcare Disease Prediction")

    st.markdown(
        """
        Select the symptoms experienced by the patient and click
        **Predict Disease**.
        """
    )

    st.markdown("---")

    # ----------------------------
    # Sidebar
    # ----------------------------

    st.sidebar.title("🏥 Project Details")

    st.sidebar.write("**Project**")
    st.sidebar.write("Smart Healthcare Disease Prediction")

    st.sidebar.write("**Algorithm**")
    st.sidebar.success("Random Forest")

    st.sidebar.write("**Developer**")
    st.sidebar.write("Manikandan")

    st.sidebar.write("**Diseases**")
    st.sidebar.info("41")

    st.sidebar.write("**Symptoms**")
    st.sidebar.info(len(feature_names))

    # ----------------------------
    # Symptom Selection
    # ----------------------------

    selected_symptoms = st.multiselect(
        "Select Symptoms",
        feature_names,
        placeholder="Choose Symptoms..."
    )

    st.write(
        f"### Selected Symptoms : {len(selected_symptoms)}"
    )

    st.markdown("---")

    # ----------------------------
    # Prediction Button
    # ----------------------------

    if st.button(
        "🔍 Predict Disease",
        use_container_width=True
    ):

        if len(selected_symptoms) < 3:

            st.error(
                "Please select at least 3 symptoms."
            )

        else:

            # ----------------------------
            # Create Input
            # ----------------------------

            input_data = {
                symptom: 0
                for symptom in feature_names
            }

            for symptom in selected_symptoms:
                input_data[symptom] = 1

            input_df = pd.DataFrame([input_data])

            # ----------------------------
            # Prediction
            # ----------------------------

            prediction = model.predict(input_df)

            disease = label_encoder.inverse_transform(
                prediction
            )[0]

            st.success(
                "Prediction Completed Successfully"
            )

            st.markdown("## 🩺 Prediction Result")

            st.success(disease)

                        # ===========================================
            # Disease Information
            # ===========================================

            info = disease_information.get(
                disease,
                {
                    "description": "No information available.",

                    "medicines": [
                        "Consult your doctor"
                    ],

                    "diet": [
                        "Healthy balanced diet"
                    ],

                    "precautions": [
                        "Consult your doctor"
                    ],

                    "doctor": "General Physician"
                }
            )

            st.markdown("---")

            st.subheader("📖 Disease Description")
            st.info(info["description"])

            st.subheader("💊 Recommended Medicines")

            for medicine in info["medicines"]:
                st.write("✔", medicine)

            st.subheader("🥗 Recommended Diet")

            for item in info["diet"]:
                st.write("✔", item)

            st.subheader("🛡️ Precautions")

            for item in info["precautions"]:
                st.write("✔", item)

            st.subheader("👨‍⚕️ Recommended Doctor")
            st.success(info["doctor"])

           

            # ----------------------------
            # Confidence
            # ----------------------------

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                confidence = max(probabilities) * 100

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                top3 = probabilities.argsort()[-3:][::-1]

                st.markdown("---")

                st.subheader(
                    "📈 Top 3 Predicted Diseases"
                )
                 # ==========================================
                # Prediction Confidence Chart
            # ==========================================

            chart_data = pd.DataFrame({
                "Disease": [
                    label_encoder.classes_[i]
                    for i in top3
                ],
                "Confidence": [
                    round(probabilities[i] * 100, 2)
                    for i in top3
                ]
            })

            st.markdown("---")
            st.subheader("📊 Disease Prediction Confidence")

            fig = px.bar(
                chart_data,
                x="Disease",
                y="Confidence",
                color="Confidence",
                text="Confidence",
                title="Top 3 Predicted Diseases"
            )

            fig.update_traces(
                texttemplate="%{text:.2f}%",
                textposition="outside"
            )

            fig.update_layout(
                xaxis_title="Disease",
                yaxis_title="Confidence (%)",
                showlegend=False,
                height=450
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )
                

                

            result = pd.DataFrame({

                    "Disease":[
                        label_encoder.classes_[i]
                        for i in top3
                    ],

                    "Confidence (%)":[
                        round(
                            probabilities[i]*100,
                            2
                        )
                        for i in top3
                    ]

                })

            st.table(result)

            st.markdown("---")

            st.subheader("🤒 Selected Symptoms")

            for symptom in selected_symptoms:

                st.write(
                    "✔",
                    symptom.replace(
                        "_",
                        " "
                    ).title()
                )

            st.markdown("---")

            st.warning(
                """
                This prediction is generated using
                Machine Learning and is intended
                for educational purposes only.

                Please consult a qualified doctor
                for medical advice.
                """
            )





   