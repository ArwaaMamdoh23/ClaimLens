"""Streamlit interface for ClaimLens evidence review."""

import httpx
import pymupdf
import streamlit as st


def response_error_message(response: httpx.Response, fallback: str) -> str:
    """Read API errors whether the server returned JSON or plain text."""
    try:
        payload = response.json()
    except ValueError:
        body = response.text.strip()
        return body[:1000] if body else f"{fallback} (HTTP {response.status_code})"
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message")
        if isinstance(detail, str) and detail.strip():
            return detail
    return f"{fallback} (HTTP {response.status_code})"


def render_evidence_sufficiency_gate(api_url: str, claim_id: str, key: str, state_key: str | None = None) -> None:
    """Ask the investigator whether to request evidence or proceed with limitations."""
    st.info(
        "Review the findings before a report is drafted. You can request more evidence, "
        "or confirm that the submitter has no more. Missing items alone do not imply fraud."
    )
    with st.form(f"evidence_sufficiency_{key}"):
        requested_text = st.text_area(
            "Evidence to request (one item per line)",
            key=f"requested_evidence_{key}",
        )
        request_more = st.form_submit_button("Request more evidence")
        confirm_complete = st.form_submit_button("No more evidence; generate report", type="primary")

    if not request_more and not confirm_complete:
        return

    action = "requested_more_evidence" if request_more else "no_more_evidence"
    payload = {
        "action": action,
        "requested_evidence": [
            item.strip() for item in requested_text.splitlines() if item.strip()
        ],
    }
    try:
        response = httpx.post(
            f"{api_url}/evidence/claims/{claim_id}/review-actions",
            json=payload,
            timeout=900,
        )
        if not response.is_success:
            st.error(response_error_message(response, "Could not save the evidence review."))
            return
        response_data = response.json()
        if state_key:
            current = st.session_state.get(state_key) or {}
            current["review_gate_required"] = False
            current["claim_status"] = response_data.get("claim_status")
            if action == "no_more_evidence":
                current["report"] = response_data.get("report", "")
            st.session_state[state_key] = current
        try:
            refreshed = httpx.get(f"{api_url}/evidence/claims/{claim_id}", timeout=30)
            if refreshed.is_success:
                st.session_state.opened_claim = refreshed.json()
            claims_response = httpx.get(f"{api_url}/evidence/claims", timeout=30)
            if claims_response.is_success:
                st.session_state.saved_claims = claims_response.json().get("claims", [])
        except httpx.HTTPError:
            pass
        st.rerun()
    except httpx.TimeoutException:
        st.error("The review action took too long. Refresh the saved claim before retrying.")
    except httpx.HTTPError:
        st.error("Could not connect to the API. Check that FastAPI is running.")


st.set_page_config(page_title="ClaimLens", page_icon="🔎", layout="wide")
st.title("ClaimLens")
st.caption("Evidence analysis for investigator review")

if "investigation_result" not in st.session_state:
    st.session_state.investigation_result = None

with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("FastAPI address", value="http://127.0.0.1:8000").rstrip("/")
    st.caption("Local development mode: sign-in is disabled.")

st.header("Submit evidence")
with st.form("investigation_form"):
    incident_description = st.text_area("Incident description (optional)", max_chars=2000)
    insurance_type = st.text_input("Insurance type")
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
        data = {"insurance_type": insurance_type.strip()}
        if incident_description.strip():
            data["incident_description"] = incident_description.strip()
        files = [
            ("files", (upload.name, upload.getvalue(), upload.type or "application/octet-stream"))
            for upload in uploads
        ]
        try:
            with st.spinner("Reading and analyzing evidence. This may take a few minutes..."):
                response = httpx.post(
                    f"{api_url}/evidence/investigate",
                    data=data,
                    files=files,
                    timeout=900,
                )
            if response.is_success:
                st.session_state.investigation_result = response.json()
                st.success("Analysis complete. Review the findings below.")
            else:
                detail = response_error_message(response, "Analysis failed.")
                st.error(detail)
        except httpx.TimeoutException:
            st.error("The analysis took too long. Please try again.")
        except httpx.HTTPError:
            st.error("Could not connect to the API. Check that FastAPI is running.")

result = st.session_state.investigation_result
if result:
    st.header("Investigation report")
    if result.get("review_gate_required") and result.get("claim_id"):
        render_evidence_sufficiency_gate(
            api_url,
            result["claim_id"],
            "new_claim",
            state_key="investigation_result",
        )

    report = result.get("report", "")
    if report:
        st.markdown("**Findings for review**")
        conflict_count = len(result.get("date_conflicts", [])) + len(result.get("field_conflicts", []))
        if conflict_count:
            st.warning(f"Possible inconsistencies found: {conflict_count}")
        else:
            st.write("No conflicting dates or claim fields were found.")
        for item in result.get("damage_detections", []):
            st.write(
                f"Possible {item['damage_type']} in {item.get('source_file', 'uploaded image')} "
                f"({item['confidence']:.0%} model confidence)"
            )
        missing_items = list(result.get("missing_information", [])) + list(result.get("missing_evidence", []))
        if missing_items:
            st.markdown("**Missing information or evidence**")
            for item in missing_items:
                st.write(f"- {item}")
        try:
            pdf_response = httpx.get(
                f"{api_url}/evidence/claims/{result['claim_id']}/report.pdf",
                timeout=60,
            )
            if pdf_response.is_success:
                st.download_button(
                    "Download investigation report (PDF)",
                    data=pdf_response.content,
                    file_name=f"ClaimLens_{result['claim_id'][:8]}.pdf",
                    mime="application/pdf",
                )
            else:
                st.error(response_error_message(pdf_response, "Could not create the PDF report."))
        except httpx.HTTPError:
            st.error("Could not connect to FastAPI to create the PDF report.")
    elif result.get("review_gate_required"):
        st.info("Review the findings below. The report will appear after this review.")
    else:
        st.info("No report was generated.")

    with st.expander("Analysis details", expanded=False):
        if result.get("incident_description"):
            st.markdown("**Incident description**")
            st.write(result["incident_description"])

        if result.get("evidence_files"):
            st.markdown("**Files reviewed**")
            for filename in result["evidence_files"]:
                st.write(f"- {filename}")

        if result.get("processing_errors"):
            st.markdown("**Files that could not be fully analyzed**")
            for message in result["processing_errors"]:
                st.write(f"- {message}")

        missing_information = result.get("missing_information", [])
        if missing_information:
            st.markdown("**Information not found**")
            for item in missing_information:
                st.write(f"- {item}")

        requirements_check = result.get("requirements_check") or {}
        if requirements_check.get("configured"):
            if requirements_check.get("checklist_kind") == "demo":
                st.caption("Starter checklist for motor claims. Confirm the required items with the insurer.")
            st.markdown("**Evidence checklist**")
            for item in requirements_check.get("items", []):
                state = "Possible match found" if item.get("present") else "No match found"
                sources = ", ".join(dict.fromkeys(
                    source["filename"] + (
                        f", page {source['page_number']}" if source.get("page_number") else ""
                    )
                    for source in item.get("sources", [])
                ))
                st.write(f"- {item['label']}: {state}" + (f" ({sources})" if sources else ""))
        else:
            st.write(requirements_check.get(
                "notice",
                "No evidence checklist is set up for this insurance type.",
            ))

        if result.get("damage_analysis_completed"):
            st.markdown("**Possible vehicle damage**")
            detections = result.get("damage_detections", [])
            if detections:
                for item in detections:
                    st.write(
                        f"- Possible {item['damage_type']} in {item.get('source_file', 'uploaded image')} "
                        f"({item['confidence']:.0%} model confidence)"
                    )
            else:
                st.write("The image model found no possible damage.")
        else:
            st.write("Vehicle image analysis was not completed.")

with st.expander("Saved claims", expanded=False):
    st.caption("Reopen a saved claim and review its findings.")

    if st.button("Refresh saved claims"):
        try:
            response = httpx.get(
                f"{api_url}/evidence/claims",
                timeout=30,
            )
            if response.is_success:
                st.session_state.saved_claims = response.json().get("claims", [])
            else:
                st.error(response_error_message(response, "Could not load saved claims."))
        except httpx.HTTPError:
            st.error("Could not connect to the API. Check that FastAPI is running.")

    saved_claims = st.session_state.get("saved_claims", [])
    if saved_claims:
        claim_labels = {
            f"{' '.join((claim.get('incident_description') or '').split())[:60] or claim['id']} · {claim['insurance_type']} · {claim['status']} · {claim['created_at']}": claim["id"]
            for claim in saved_claims
        }
        selected_label = st.selectbox("Choose a saved claim", list(claim_labels))
        if st.button("Open claim"):
            try:
                response = httpx.get(
                    f"{api_url}/evidence/claims/{claim_labels[selected_label]}",
                    timeout=30,
                )
                if response.is_success:
                    st.session_state.opened_claim = response.json()
                else:
                    st.error(response_error_message(response, "Could not open this claim."))
            except httpx.HTTPError:
                st.error("Could not connect to the API. Check that FastAPI is running.")

    opened_claim = st.session_state.get("opened_claim")
    if opened_claim:
        st.subheader("Saved claim")
        claim = opened_claim["claim"]
        if claim.get("incident_description"):
            st.write(claim["incident_description"])
        st.caption(f"{claim['insurance_type']} · {claim['status']} · {claim['created_at']}")
        evidence_files = opened_claim.get("evidence", [])
        if evidence_files:
            st.markdown("**Uploaded files**")
            for item in evidence_files:
                st.write(f"- {item['original_filename']}")
        analysis = opened_claim.get("analysis")
        if analysis:
            st.write("Latest analysis findings")
            validation = analysis.get("validation_findings", {})
            missing = validation.get("missing_evidence", [])
            if missing:
                st.warning("Possible missing evidence: " + ", ".join(missing))
            if validation.get("missing_information"):
                st.info("Information not found: " + ", ".join(validation["missing_information"]))
            damage = analysis.get("damage_findings", {})
            if damage.get("detections"):
                for item in damage["detections"]:
                    st.write(
                        f"Possible {item.get('damage_type', 'damage')} in "
                        f"{item.get('source_file', 'uploaded image')} "
                        f"({item.get('confidence', 0):.0%} model confidence)"
                    )
            if analysis.get("report_text"):
                with st.expander("Full saved report"):
                    st.markdown(analysis["report_text"])
                try:
                    pdf_response = httpx.get(
                        f"{api_url}/evidence/claims/{opened_claim['claim']['id']}/report.pdf",
                        timeout=60,
                    )
                    if pdf_response.is_success:
                        st.download_button(
                            "Download investigation report (PDF)",
                            data=pdf_response.content,
                            file_name=f"ClaimLens_{opened_claim['claim']['id'][:8]}.pdf",
                            mime="application/pdf",
                            key=f"download_{opened_claim['claim']['id']}",
                        )
                    else:
                        st.error(response_error_message(pdf_response, "Could not create the PDF report."))
                except httpx.HTTPError:
                    st.error("Could not connect to FastAPI to create the PDF report.")
        else:
            st.info("This claim does not have a saved analysis yet.")

        if opened_claim["claim"].get("status") == "awaiting_human_review":
            render_evidence_sufficiency_gate(
                api_url,
                opened_claim["claim"]["id"],
                f"saved_{opened_claim['claim']['id']}",
            )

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
            for action in previous_actions:
                description = action.get("action", "reviewed")
                if action.get("finding_reference"):
                    description += f" · {action['finding_reference']}"
                if action.get("note"):
                    description += f" · {action['note']}"
                st.write(f"- {description}")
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
                add_evidence_clicked = st.form_submit_button("Add files and reanalyze")

            if add_evidence_clicked:
                if not additional_uploads:
                    st.error("Upload at least one additional file.")
                else:
                    upload_files = [
                        ("files", (item.name, item.getvalue(), item.type or "application/octet-stream"))
                        for item in additional_uploads
                    ]
                    form_data = []
                    try:
                        with st.spinner("Adding evidence and rerunning the analysis..."):
                            response = httpx.post(
                                f"{api_url}/evidence/claims/{opened_claim['claim']['id']}/add-evidence",
                                data=form_data,
                                files=upload_files,
                                timeout=900,
                            )
                        if response.is_success:
                            st.success("New evidence was saved and the claim was reanalyzed.")
                            refreshed = httpx.get(
                                f"{api_url}/evidence/claims/{opened_claim['claim']['id']}",
                                timeout=30,
                            )
                            if refreshed.is_success:
                                st.session_state.opened_claim = refreshed.json()
                            claims_response = httpx.get(
                                f"{api_url}/evidence/claims",
                                timeout=30,
                            )
                            if claims_response.is_success:
                                st.session_state.saved_claims = claims_response.json().get("claims", [])
                            st.rerun()
                        else:
                            st.error(response_error_message(response, "Could not add evidence."))
                    except httpx.TimeoutException:
                        st.error("The analysis took too long. Check the saved claim before retrying.")
                    except httpx.HTTPError:
                        st.error("Could not connect to the API. Check that FastAPI is running.")

        if opened_claim["claim"].get("status") != "awaiting_human_review":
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
                        timeout=30,
                    )
                    if response.is_success:
                        st.success("Review action saved.")
                        refreshed = httpx.get(
                            f"{api_url}/evidence/claims/{opened_claim['claim']['id']}",
                            timeout=30,
                        )
                        if refreshed.is_success:
                            st.session_state.opened_claim = refreshed.json()
                        st.rerun()
                    else:
                        st.error(response_error_message(response, "Could not save the review action."))
                except httpx.HTTPError:
                    st.error("Could not connect to the API. Check that FastAPI is running.")
