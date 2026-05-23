from fastapi import APIRouter, UploadFile, File, Form
import os

from app.services.extractor import extract_text_from_pdf
from app.services.embeddings import calculate_similarity

router = APIRouter()

UPLOAD_FOLDER = "uploads"

@router.post("/analyze-resume")
async def analyze_resume(
    file: UploadFile = File(...),
    job_description: str = Form(...)
):

    file_path = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    resume_text = extract_text_from_pdf(file_path)

    match_score = calculate_similarity(
        resume_text,
        job_description
    )

    return {
        "filename": file.filename,
        "match_score": match_score
    }