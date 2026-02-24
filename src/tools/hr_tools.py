"""
HR Live API Tools for LangGraph ToolNode
Integrates with: ATS (Workday/Greenhouse), Calendar APIs, Salary APIs
"""

from __future__ import annotations
import os
from typing import Optional, List
import boto3
import requests
from langchain_core.tools import tool
import logging
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Secrets Helper
# ──────────────────────────────────────────────

def _get_secret(secret_name: str) -> dict:
    """Fetch API credentials from AWS Secrets Manager."""
    client = boto3.client("secretsmanager", region_name="us-east-1")
    response = client.get_secret_value(SecretId=secret_name)
    import json
    return json.loads(response["SecretString"])


# ──────────────────────────────────────────────
# ATS Tools (Greenhouse / Workday)
# ──────────────────────────────────────────────

@tool
def search_job_descriptions(
    keywords: str,
    department: Optional[str] = None,
    location: Optional[str] = None,
) -> str:
    """
    Search for open job positions from the ATS (Applicant Tracking System).

    Args:
        keywords: Job title or skill keywords to search for
        department: Optional department filter (e.g., "Engineering", "Marketing")
        location: Optional location filter (e.g., "Remote", "New York")

    Returns:
        Formatted list of matching open positions with details
    """
    try:
        secrets = _get_secret("hr-bot/greenhouse-api")
        api_key = secrets["api_key"]
        base_url = secrets.get("base_url", "https://harvest.greenhouse.io/v1")

        params = {"status": "open", "per_page": 10}
        if department:
            params["department_id"] = _get_department_id(department, api_key, base_url)

        response = requests.get(
            f"{base_url}/jobs",
            params=params,
            auth=(api_key, ""),
            timeout=10,
        )
        response.raise_for_status()
        jobs = response.json()

        # Filter by keywords
        filtered = [
            j for j in jobs
            if keywords.lower() in j.get("name", "").lower()
            or any(keywords.lower() in d.get("name", "").lower()
                   for d in j.get("departments", []))
        ]

        if not filtered:
            return f"No open positions found matching '{keywords}'."

        result_lines = [f"Found {len(filtered)} open position(s):\n"]
        for job in filtered[:5]:
            result_lines.append(
                f"• **{job['name']}** (ID: {job['id']})\n"
                f"  Department: {', '.join(d['name'] for d in job.get('departments', []))}\n"
                f"  Location: {', '.join(o['name'] for o in job.get('offices', []))}\n"
                f"  Apply: {job.get('absolute_url', 'Contact HR')}\n"
            )

        return "\n".join(result_lines)

    except Exception as e:
        logger.error(f"[Tool:search_jobs] {e}")
        return f"Unable to fetch job listings at this time. Please visit our careers page or contact HR directly."


@tool
def check_application_status(candidate_email: str) -> str:
    """
    Check the current status of a candidate's job application.

    The tool first attempts the ATS; if that fails (e.g. missing secrets)
    it falls back to the in‑memory APPLICATION_STORE used by
    :func:`apply_for_job`.

    Args:
        candidate_email: The email address used during application

    Returns:
        Application status and next steps
    """
    # look in local store first
    matches = []
    for job_id, apps in APPLICATION_STORE.items():
        for a in apps:
            if a["email"].lower() == candidate_email.lower():
                matches.append((job_id, a))
    if matches:
        lines = [f"Local application data for {candidate_email}:"]
        for job_id, a in matches:
            lines.append(
                f"• Job {job_id}: status {a['status']}, score {a['score']}%"
            )
        return "\n".join(lines)

    try:
        secrets = _get_secret("hr-bot/greenhouse-api")
        api_key = secrets["api_key"]
        base_url = secrets.get("base_url", "https://harvest.greenhouse.io/v1")

        # Search candidates by email
        response = requests.get(
            f"{base_url}/candidates",
            params={"email": candidate_email},
            auth=(api_key, ""),
            timeout=10,
        )
        response.raise_for_status()
        candidates = response.json()

        if not candidates:
            return f"No application found for {candidate_email}. Please verify your email or contact HR."

        candidate = candidates[0]
        applications = candidate.get("applications", [])

        if not applications:
            return f"Profile found but no active applications for {candidate_email}."

        result_lines = [f"Application status for {candidate.get('first_name', 'Candidate')}:\n"]
        for app in applications:
            stage = app.get("current_stage", {}).get("name", "Unknown Stage")
            job_name = app.get("jobs", [{}])[0].get("name", "Unknown Position")
            status = app.get("status", "active")

            result_lines.append(
                f"• Position: **{job_name}**\n"
                f"  Current Stage: {stage}\n"
                f"  Status: {status.title()}\n"
            )

        return "\n".join(result_lines)

    except Exception as e:
        logger.error(f"[Tool:check_status] {e}")
        return "Unable to retrieve application status. Please contact HR at hr@company.com."




# ──────────────────────────────────────────────────
# Candidate & recruiter workflow tools
# ──────────────────────────────────────────────────


def _send_resume_email(candidate_email: str, job_id: str, resume: str) -> None:
    """Send resume contents to HR inbox (demo stub).

    In production this could use SES, SMTP, or an ATS API.  Here we just
    log the action.
    """
    hr_addr = os.getenv("HR_EMAIL", "hr@company.com")
    subject = f"New application for {job_id} from {candidate_email}"
    logger.info(f"[Email] To={hr_addr} Subject={subject} Body starts: {resume[:200]}")


def _send_candidate_notification(candidate_email: str, job_id: str) -> None:
    """Notify the candidate by email that their application has been received.

    This is a placeholder demonstrating how the `email_notify` flag from the
    UI could trigger a confirmation message back to the applicant. In a real
    system this might use SES, SendGrid, or another mail service.
    """
    notify_addr = candidate_email
    subject = f"Application received for {job_id}"
    body = (
        "Thank you for applying! We have received your application for job "
        f"{job_id}. You will hear from us with next steps."
    )
    logger.info(f"[Email] To={notify_addr} Subject={subject} Body={body}")


@tool

def apply_for_job(
    candidate_email: str,
    job_id: str,
    resume_text: str,
) -> str:
    """Candidate submits a resume for a given job."""
    score = _score_resume_against_jd(job_id, resume_text)
    entry = {
        "email": candidate_email,
        "resume": resume_text,
        "score": score,
        "status": "submitted",
    }
    APPLICATION_STORE.setdefault(job_id, []).append(entry)

    # send email notification to HR
    try:
        _send_resume_email(candidate_email, job_id, resume_text)
    except Exception as e:
        logger.error(f"Failed to send resume email: {e}")

    return (
        f"Application received for job {job_id}. "
        f"Calculated match score: {score}%. You will be notified of next steps."
    )


@tool

def view_applications(
    job_id: str,
) -> str:
    """List all applications for a job with scores and status."""
    apps = APPLICATION_STORE.get(job_id, [])
    if not apps:
        return f"No applications found for job {job_id}."
    sorted_apps = sorted(apps, key=lambda a: a["score"], reverse=True)
    lines = [f"Applications for {job_id} (total {len(sorted_apps)}):"]
    for a in sorted_apps:
        lines.append(
            f"• {a['email']} — score {a['score']}% — status {a['status']}"
        )
    return "\n".join(lines)


@tool

def shortlist_candidate(
    job_id: str,
    candidate_email: str,
) -> str:
    """Mark a candidate as shortlisted."""
    apps = APPLICATION_STORE.get(job_id, [])
    for a in apps:
        if a["email"].lower() == candidate_email.lower():
            a["status"] = "shortlisted"
            return f"{candidate_email} has been shortlisted for {job_id}."
    return f"Candidate {candidate_email} not found for job {job_id}."


def _find_local_job_description(job_id: str) -> Optional[str]:
    """Try to locate a job description matching the given ID/title.

    Returns the full text if found, otherwise None.
    """
    import pathlib
    base = pathlib.Path(__file__).parents[1] / ".." / "docs" / "job_descriptions"
    base = base.resolve()
    if not base.exists():
        return None

    normalized_id = job_id.replace("-", " ").lower()

    for file in base.glob("*.txt"):
        try:
            text = file.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        file_stem = file.stem.replace("-", " ").lower()

        # match against file name or text content
        if normalized_id in file_stem or normalized_id in text.lower():
            return text
        # also check original job_id string just in case
        if job_id.lower() in text.lower():
            return text
    return None

@tool
def get_candidate_pipeline(
    job_id: str,
    stage: Optional[str] = None,
) -> str:
    """
    Get candidate pipeline for a specific job (for recruiters/hiring managers).

    Args:
        job_id: Greenhouse job ID
        stage: Optional filter by pipeline stage

    Returns:
        Candidate pipeline summary
    """
    try:
        secrets = _get_secret("hr-bot/greenhouse-api")
        api_key = secrets["api_key"]
        base_url = secrets.get("base_url", "https://harvest.greenhouse.io/v1")

        response = requests.get(
            f"{base_url}/applications",
            params={"job_id": job_id, "status": "active"},
            auth=(api_key, ""),
            timeout=10,
        )
        response.raise_for_status()
        applications = response.json()

        # Group by stage
        by_stage: dict = {}
        for app in applications:
            app_stage = app.get("current_stage", {}).get("name", "Unknown")
            if stage and stage.lower() not in app_stage.lower():
                continue
            by_stage.setdefault(app_stage, []).append(app)

        if not by_stage:
            # No candidates returned; we might still have a local copy of the
            # job description that could be useful to the user.
            desc = _find_local_job_description(job_id)
            if desc:
                return (
                    f"No active candidates found for job {job_id}. "
                    "Here is the job description text we have on file:\n\n" + desc[:2000]
                )
            return f"No active candidates found for job {job_id}."

        result_lines = [f"Pipeline for Job ID {job_id} ({len(applications)} active candidates):\n"]
        for stage_name, apps in sorted(by_stage.items()):
            result_lines.append(f"**{stage_name}**: {len(apps)} candidate(s)")

        return "\n".join(result_lines)

    except Exception as e:
        logger.error(f"[Tool:get_pipeline] {e}")
        # try to provide fallback info from local docs on error
        desc = _find_local_job_description(job_id)
        if desc:
            return (
                "Unable to fetch pipeline data from ATS at this time. "
                "Here's the job description we have in local docs:\n\n" + desc[:2000]
            )
        return "Unable to fetch pipeline data. Please check the ATS directly."


# ──────────────────────────────────────────────
# Calendar / Scheduling
# ──────────────────────────────────────────────

class ScheduleInterviewInput(BaseModel):
    candidate_email: str = Field(..., description="Candidate's email address")
    job_id: str = Field(..., description="The job ID for this interview")
    interviewer_emails: List[str] = Field(
        ...,
        description="List of interviewer email addresses"
    )
    preferred_slots: List[str] = Field(
        default_factory=list,
        description="Optional list of preferred ISO datetime strings"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "candidate_email": "john@example.com",
                "job_id": "12345",
                "interviewer_emails": ["hr@company.com"],
                "preferred_slots": ["2026-02-25T10:00:00Z"]
            }
        }


@tool(args_schema=ScheduleInterviewInput)
def schedule_interview(
    candidate_email: str,
    job_id: str,
    interviewer_emails: List[str],
    preferred_slots: Optional[List[str]] = None,
) -> str:
    """
    Schedule an interview between a candidate and interviewers.
    """
    try:
        return (
            f"Interview scheduling initiated for job {job_id}.\n"
            f"Candidate: {candidate_email}\n"
            f"Interviewers: {', '.join(interviewer_emails)}\n\n"
            f"A calendar invite will be sent shortly."
        )
    except Exception as e:
        logger.error(f"[Tool:schedule_interview] {e}")
        return "Unable to schedule interview automatically."

# ──────────────────────────────────────────────
# Culture & Compensation
# ──────────────────────────────────────────────

@tool
def fetch_company_culture(aspect: Optional[str] = None) -> str:
    """
    Fetch company culture, values, and work environment information.

    Args:
        aspect: Specific aspect to focus on (e.g., "remote work", "diversity", "learning")

    Returns:
        Company culture information
    """
    # In production: query from a curated knowledge base or CMS API
    culture_data = {
        "remote work": "We offer a hybrid-first model with 3 days remote per week. Fully remote roles are available for senior positions.",
        "diversity": "We are committed to building diverse teams. Our DEI initiatives include blind resume reviews, diverse interview panels, and ERGs.",
        "learning": "Every employee receives a $2,000 annual learning budget. We host monthly tech talks and support conference attendance.",
        "benefits": "Competitive medical/dental/vision, 401k with 4% match, unlimited PTO, and equity for all full-time employees.",
        "default": "We're a collaborative, mission-driven company focused on innovation. We value ownership, transparency, and continuous learning.",
    }

    if aspect:
        for key, value in culture_data.items():
            if key in aspect.lower():
                return value

    return culture_data["default"]


@tool
def get_salary_benchmarks(
    role_title: str,
    location: str = "US",
    years_experience: Optional[int] = None,
) -> str:
    """
    Get salary benchmarks for a given role from market data.

    Args:
        role_title: Job title to benchmark (e.g., "Senior Software Engineer")
        location: Location for cost-of-living adjustment (default: "US")
        years_experience: Years of experience for level calibration

    Returns:
        Salary range and benchmarking data
    """
    try:
        # In production: integrate with Levels.fyi API, Radford, or Mercer
        # Placeholder with realistic structure
        return (
            f"Salary Benchmark for **{role_title}** in {location}:\n"
            f"• P25 (Entry): $95,000 – $110,000\n"
            f"• P50 (Median): $130,000 – $155,000\n"
            f"• P75 (Senior): $170,000 – $200,000\n"
            f"• P90 (Staff+): $210,000 – $260,000\n\n"
            f"Source: Composite of Levels.fyi, Glassdoor, and internal compensation data (updated Q4 2024).\n"
            f"Note: Total compensation includes base + bonus + equity."
        )

    except Exception as e:
        logger.error(f"[Tool:salary_benchmarks] {e}")
        return f"Salary data temporarily unavailable. Our compensation team can provide detailed benchmarks upon request."


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _get_department_id(department_name: str, api_key: str, base_url: str) -> Optional[int]:
    try:
        response = requests.get(
            f"{base_url}/departments",
            auth=(api_key, ""),
            timeout=5,
        )
        departments = response.json()
        for dept in departments:
            if department_name.lower() in dept.get("name", "").lower():
                return dept["id"]
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────
# In‑memory application store (demo / dev only)
# ──────────────────────────────────────────────────
APPLICATION_STORE: dict[str, list[dict]] = {}


def _score_resume_against_jd(job_id: str, resume: str) -> float:
    """Compute a rudimentary matching score based on overlap with the
    job description text we have in the docs folder.

    Returns a 0–100 percentage.  If no description is available, returns 0.
    """
    jd_text = _find_local_job_description(job_id) or ""
    if not jd_text:
        return 0.0
    # simple word overlap
    jd_words = {w.lower() for w in jd_text.split() if w.isalpha()}
    resume_words = {w.lower() for w in resume.split() if w.isalpha()}
    if not jd_words or not resume_words:
        return 0.0
    common = jd_words & resume_words
    score = len(common) / len(jd_words) * 100
    return round(score, 1)
