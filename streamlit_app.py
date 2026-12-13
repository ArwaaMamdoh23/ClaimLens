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
            st.session_state.saved_claims = []
            st.session_state.opened_claim = None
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


st.divider()
st.header("Saved claims")
st.caption("Reopen a claim saved to Supabase and review its latest results.")

if st.button("Refresh saved claims"):
    try:
        response = httpx.get(
            f"{api_url}/evidence/claims",
            headers={"Authorization": f"Bearer {st.session_state.access_token}"},
            timeout=30,
        )
        if response.is_success:
            st.session_state.saved_claims = response.json().get("claims", [])
        else:
            st.error(response.json().get("detail", "Could not load saved claims."))
    except httpx.HTTPError:
        st.error("Could not connect to the API. Check that FastAPI is running.")

saved_claims = st.session_state.get("saved_claims", [])
if saved_claims:
    claim_labels = {
        f"{claim.get('claim_reference') or claim['id']} · {claim['insurance_type']} · {claim['status']} · {claim['created_at']}": claim["id"]
        for claim in saved_claims
    }
    selected_label = st.selectbox("Choose a saved claim", list(claim_labels))
    if st.button("Open claim"):
        try:
            response = httpx.get(
                f"{api_url}/evidence/claims/{claim_labels[selected_label]}",
                headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                timeout=30,
            )
            if response.is_success:
                st.session_state.opened_claim = response.json()
            else:
                st.error(response.json().get("detail", "Could not open this claim."))
        except httpx.HTTPError:
            st.error("Could not connect to the API. Check that FastAPI is running.")

opened_claim = st.session_state.get("opened_claim")
if opened_claim:
    st.subheader("Saved claim details")
    st.json(opened_claim["claim"])
    st.write("Evidence files")
    st.json(opened_claim.get("evidence", []))
    analysis = opened_claim.get("analysis")
    if analysis:
        st.write("Latest analysis findings")
        st.json({
            "extracted_findings": analysis.get("extracted_findings", []),
            "validation_findings": analysis.get("validation_findings", {}),
            "damage_findings": analysis.get("damage_findings", {}),
        })
        if analysis.get("report_text"):
            st.subheader("Investigation report")
            st.markdown(analysis["report_text"])
            st.download_button(
                "Download saved report",
                data=analysis["report_text"],
                file_name="claimlens_investigation_report.txt",
                mime="text/plain",
                key=f"download_{opened_claim['claim']['id']}",
            )
    else:
        st.info("This claim does not have a saved analysis yet.")

    st.subheader("Investigator review")
    previous_actions = opened_claim.get("review_actions", [])
    evidence_requests = [
        action.get("amended_value", {}).get("requested_evidence", [])
        for action in previous_actions
        if action.get("action") == "requested_more_evidence"
        and isinstance(action.get("amended_value"), dict)
    ]
    if evidence_requests:
        st.info("Requested evidence: " + ", ".join(evidence_requests[0]))
    if previous_actions:
        st.write("Previous review actions")
        st.json(previous_actions)
    else:
        st.caption("No review actions have been recorded for this claim.")

    if opened_claim["claim"].get("status") == "awaiting_more_evidence":
        st.subheader("Add requested evidence")
        with st.form(f"add_evidence_{opened_claim['claim']['id']}"):
            additional_uploads = st.file_uploader(
                "Upload the additional PDF, JPEG, or PNG files",
                type=["pdf", "jpg", "jpeg", "png"],
                accept_multiple_files=True,
                max_upload_size=20,
                key=f"additional_files_{opened_claim['claim']['id']}",
            )
            additional_types_text = st.text_area(
                "Evidence types added (one item per line)",
                help="For example: repair estimate or police report.",
            )
            add_evidence_clicked = st.form_submit_button("Add files and reanalyze")

        if add_evidence_clicked:
            if not additional_uploads:
                st.error("Upload at least one additional file.")
            else:
                upload_files = [
                    ("files", (item.name, item.getvalue(), item.type or "application/octet-stream"))
                    for item in additional_uploads
                ]
                form_data = [
                    ("evidence_types", item.strip())
                    for item in additional_types_text.splitlines()
                    if item.strip()
                ]
                try:
                    with st.spinner("Adding evidence and rerunning the analysis..."):
                        response = httpx.post(
                            f"{api_url}/evidence/claims/{opened_claim['claim']['id']}/add-evidence",
                            data=form_data,
                            files=upload_files,
                            headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                            timeout=900,
                        )
                    if response.is_success:
                        st.success("New evidence was saved and the claim was reanalyzed.")
                        refreshed = httpx.get(
                            f"{api_url}/evidence/claims/{opened_claim['claim']['id']}",
                            headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                            timeout=30,
                        )
                        if refreshed.is_success:
                            st.session_state.opened_claim = refreshed.json()
                        claims_response = httpx.get(
                            f"{api_url}/evidence/claims",
                            headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                            timeout=30,
                        )
                        if claims_response.is_success:
                            st.session_state.saved_claims = claims_response.json().get("claims", [])
                        st.rerun()
                    else:
                        st.error(response.json().get("detail", "Could not add evidence."))
                except httpx.TimeoutException:
                    st.error("The analysis took too long. Check the saved claim before retrying.")
                except httpx.HTTPError:
                    st.error("Could not connect to the API. Check that FastAPI is running.")

    with st.form(f"review_action_{opened_claim['claim']['id']}"):
        review_action = st.selectbox(
            "Action",
            ["confirmed", "dismissed", "amended", "requested_more_evidence", "no_more_evidence", "completed"],
        )
        finding_reference = st.text_input("Finding to review (if applicable)")
        review_note = st.text_area("Investigator note")
        amendment = st.text_input("Corrected value (for an amended finding)")
        requested_evidence_text = st.text_area(
            "Additional evidence requested (one item per line)",
            help="Required when you choose requested_more_evidence.",
        )
        save_review = st.form_submit_button("Save review action")

    if save_review:
        payload = {
            "action": review_action,
            "finding_reference": finding_reference.strip() or None,
            "note": review_note.strip() or None,
            "requested_evidence": [
                item.strip() for item in requested_evidence_text.splitlines() if item.strip()
            ],
            "amended_value": {"corrected_value": amendment.strip()} if amendment.strip() else None,
        }
        try:
            response = httpx.post(
                f"{api_url}/evidence/claims/{opened_claim['claim']['id']}/review-actions",
                json=payload,
                headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                timeout=30,
            )
            if response.is_success:
                st.success("Review action saved.")
                refreshed = httpx.get(
                    f"{api_url}/evidence/claims/{opened_claim['claim']['id']}",
                    headers={"Authorization": f"Bearer {st.session_state.access_token}"},
                    timeout=30,
                )
                if refreshed.is_success:
                    st.session_state.opened_claim = refreshed.json()
                st.rerun()
            else:
                st.error(response.json().get("detail", "Could not save the review action."))
        except httpx.HTTPError:
            st.error("Could not connect to the API. Check that FastAPI is running.")
