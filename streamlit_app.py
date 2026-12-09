"""Streamlit interface for ClaimLens evidence review."""

import httpx
import streamlit as st


st.set_page_config(page_title="ClaimLens", page_icon="🔎", layout="wide")
st.title("ClaimLens")
st.caption("Evidence analysis for investigator review")

if "access_token" not in st.session_state:
    st.session_state.access_token = ""
if "investigation_result" not in st.session_state:
    st.session_state.investigation_result = None

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("FastAPI address", value="http://127.0.0.1:8000").rstrip("/")
    if st.session_state.access_token:
        st.success("Signed in")
        if st.button("Log out"):
            st.session_state.access_token = ""
            st.session_state.investigation_result = None
            st.rerun()
    else:
        st.subheader("Investigator login")
        with st.form("login_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            login_clicked = st.form_submit_button("Log in", use_container_width=True)
        if login_clicked:
            try:
                response = httpx.post(
                    f"{api_url}/auth/login",
                    json={"email": email, "password": password},
                    timeout=30,
                )
                if response.is_success:
                    st.session_state.access_token = response.json()["access_token"]
                    st.rerun()
                else:
                    st.error(response.json().get("detail", "Login failed."))
            except httpx.HTTPError:
                st.error("Could not connect to the API. Check that FastAPI is running.")

if not st.session_state.access_token:
    st.info("Log in with your ClaimLens account to review a claim.")
    st.stop()

st.header("Submit evidence")
with st.form("investigation_form"):
    claim_reference = st.text_input("Claim reference (optional)")
    insurance_type = st.text_input("Insurance type", placeholder="For example: motor")
    required_text = st.text_area(
        "Evidence required (one item per line)",
        help="For now, enter evidence labels that match the evidence types you provide below.",
    )
    submitted_text = st.text_area(
        "Evidence types included (one item per line)",
        help="Enter the type of each uploaded file, such as repair estimate or accident report.",
    )
    uploads = st.file_uploader(
        "Choose PDF, JPEG, or PNG evidence files",
        type=["pdf", "jpg", "jpeg", "png"],
        accept_multiple_files=True,
        max_upload_size=20,
    )
    submit_clicked = st.form_submit_button("Analyze claim", type="primary")

if submit_clicked:
    if not insurance_type.strip():
        st.error("Enter the insurance type.")
    elif not uploads:
        st.error("Upload at least one evidence file.")
    else:
        data = [("insurance_type", insurance_type.strip())]
        if claim_reference.strip():
            data.append(("claim_reference", claim_reference.strip()))
        data.extend(("required_evidence", item.strip()) for item in required_text.splitlines() if item.strip())
        data.extend(("submitted_evidence", item.strip()) for item in submitted_text.splitlines() if item.strip())
        files = [
            ("files", (upload.name, upload.getvalue(), upload.type or "application/octet-stream"))
            for upload in uploads
        ]
        headers = {"Authorization": f"Bearer {st.session_state.access_token}"}
        try:
            with st.spinner("Reading and analyzing evidence. This may take a few minutes..."):
                response = httpx.post(
                    f"{api_url}/evidence/investigate",
                    data=data,
                    files=files,
                    headers=headers,
                    timeout=900,
                )
            if response.is_success:
                st.session_state.investigation_result = response.json()
                st.success("Analysis complete. Review the findings below.")
            else:
                detail = response.json().get("detail", "Analysis failed.")
                st.error(detail)
        except httpx.TimeoutException:
            st.error("The analysis took too long. Please try again.")
        except httpx.HTTPError:
            st.error("Could not connect to the API. Check that FastAPI is running.")

result = st.session_state.investigation_result
if result:
    st.header("Investigation findings")
    if result.get("claim_id"):
        st.caption(f"Saved claim record: {result['claim_id']}")
    if result.get("processing_errors"):
        st.warning("Some files could not be fully analyzed.")
        for error in result["processing_errors"]:
            st.write(f"- {error}")
    if result.get("missing_evidence"):
        st.warning("More evidence may be needed:")
        for item in result["missing_evidence"]:
            st.write(f"- {item}")
    else:
        st.info("No missing evidence was reported for the supplied checklist.")

    if result.get("damage_analysis_completed"):
        st.subheader("Possible vehicle damage")
        if result.get("damage_detections"):
            st.json(result["damage_detections"])
        else:
            st.write("The image model returned no damage detections.")
    else:
        st.write("Image damage analysis was not completed or no image was uploaded.")

    st.subheader("Report for investigator review")
    st.markdown(result.get("report", "No report was returned."))
    st.download_button(
        "Download report",
        data=result.get("report", ""),
        file_name="claimlens_investigation_report.txt",
        mime="text/plain",
    )
    st.caption("The investigator reviews the findings and makes the final claim decision.")
