import streamlit as st
#python version 3.11
from PIL import Image
from src.main import *
from src.report import chat_with_report,generate_report
# =========================
# UI
# =========================
st.title("Reliable Chest X-ray Report Generator")

uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("L")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if st.button("Generate Report"):

        # NEW: updated return format
        data, error = process_image(image)

        # =========================
        # ERROR HANDLING
        # =========================
        if error:
            st.error(error)

        else:
            # =========================
            # SHOW CNN OUTPUT
            # =========================
            st.write(f"### CNN Prediction: {data['prediction']} ({data['confidence']:.2f})")

            # =========================
            # DISAGREEMENT WARNING
            # =========================
            if data["disagreement"]:
                st.warning("⚠️ Disagreement detected among retrieved reports")

            # =========================
            # GENERATE REPORT
            # =========================
            report = generate_report(client, data)

            st.session_state["report"] = report

            st.subheader("Generated Report")
            st.write(report)


# =========================
# CHAT SECTION
# =========================
if "report" in st.session_state:
    st.subheader("Ask Questions")

    user_input = st.text_input("Ask about the report")

    if st.button("Ask"):
        answer = chat_with_report(client, st.session_state["report"], user_input)

        st.write("### Answer:")
        st.write(answer)