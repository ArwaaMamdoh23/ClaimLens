# ClaimLens

ClaimLens is an AI-assisted workspace for reviewing insurance claim evidence. It extracts information from submitted files, flags possible gaps and inconsistencies, analyzes car-damage images, and prepares findings for an investigator.

**ClaimLens does not approve or reject claims. The investigator makes the final decision.**

## Current scope

The workflow is designed to accept different insurance types. The current computer-vision work focuses on car insurance and the CarDD vehicle-damage dataset. Evidence files can be PDF, JPEG, or PNG.

## Features

- Upload and validate PDF, JPEG, and PNG evidence
- Store claim records and evidence files using Supabase Database and Storage
- Extract selectable PDF text and use OCR for scanned pages and images
- Extract and compare dates and labeled claim fields across documents
- Check evidence against configured requirements
- Detect possible vehicle damage with a YOLO11n model fine-tuned on CarDD
- Use LangGraph to coordinate extraction, comparison, completeness checks, image analysis, human review, and report generation
- Use Gemini through an LLM gateway to generate an evidence-grounded investigation summary
- Generate a downloadable investigation findings PDF
- Record investigator review actions, opinions, comments, and final decisions
- Use a Streamlit interface for evidence submission, findings, investigator review, and report download

## Authentication status

The current app is in local-development mode. Streamlit login is disabled, and the backend uses a configured local development identity. Supabase Auth login is not yet connected to the user interface.

## Evidence checklist note

Completeness checks depend on the requirements configured in `insurance_requirements.json`. Those rules are development configuration and should be confirmed with the relevant insurer before operational use. Missing evidence is not treated as proof of fraud.

## Technology

- Python, FastAPI, and Streamlit
- Supabase Database and Storage
- PyPDF, PyMuPDF, and PaddleOCR
- Ultralytics YOLO11n
## Project files
```text

ClaimLens/
├── main.py
├── routes.py
├── claim_workflow.py
├── llm_gateway.py
├── report_generator.py
├── report_pdf.py
├── supabase_manager.py
├── streamlit_app.py
├── insurance_requirements.json
├── requirements.txt
├── supabase/
│   └── schema.sql
└── training/
    ├── prepare_cardd.py
    ├── finetuning.py
    └── testing_the_model.py
