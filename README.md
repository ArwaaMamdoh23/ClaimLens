# ClaimLens

ClaimLens is an AI-assisted workspace for reviewing insurance claim evidence. It extracts information, flags possible gaps and inconsistencies, analyzes car damage images, and prepares a report for an investigator.

**ClaimLens does not approve or reject claims. The investigator makes the final decision.**

## Current scope

The system is designed for different insurance types. The first implementation focuses on car insurance and the CarDD vehicle damage dataset.

Supported evidence files: PDF, JPEG, and PNG.

## Features

- Supabase login and private file storage
- PDF text extraction and OCR for scanned documents and images
- Date and labeled-field comparison
- Evidence completeness checks using supplied evidence labels
- YOLO11n car damage detection
- LangGraph workflow for evidence analysis and report generation
- Gemini LLM gateway for evidence-grounded report writing
- Streamlit interface for login, uploads, results, and report download

## Technology

- Python, FastAPI, Streamlit
- Supabase Auth, Storage, and PostgreSQL
- PyPDF, PyMuPDF, PaddleOCR
- Ultralytics YOLO11n
- LangGraph, LangChain, and Google Gemini

## Project files

```text
ClaimLens/
├── main.py
├── routes.py
├── claim_workflow.py
├── llm_gateway.py
├── report_generator.py
├── supabase_manager.py
├── streamlit_app.py
├── requirements.txt
├── supabase/
│   └── schema.sql
└── training/
    ├── prepare_cardd.py
    ├── finetuning.py
    └── testing_the_model.py
