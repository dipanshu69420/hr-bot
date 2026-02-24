"""
Production Context Manager
- Token budget tracking
- Progressive summarization
- Entity memory (names, roles, requirements)
- Short-term: in-graph state
- Long-term: DynamoDB
"""

from __future__ import annotations
import json
import time
import re
import requests
from typing import Optional
import tiktoken
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
import logging
from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(messages: list[BaseMessage]) -> int:
    """Approximate token count for a list of messages."""
    total = 0
    for msg in messages:
        if isinstance(msg.content, str):
            total += len(_enc.encode(msg.content))
        total += 4
    return total


def compress_context(text: str, max_tokens: int = 2000) -> str:
    """Truncate text to max_tokens, preserving end (most recent info)."""
    tokens = _enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _enc.decode(tokens[-max_tokens:])


class ContextManager:
    """
    Manages conversation context to stay within LLM token limits.
    """

    def __init__(
        self,
        llm,
        max_tokens: int = 6000,
        dynamodb_table: str = "hr-bot-memory",
    ):
        self.max_tokens = max_tokens
        self.summary_llm = llm

        # FIX 4: DynamoDB was initialized TWICE in the original code.
        # The second init (outside the try/except) overwrote self.table = None,
        # meaning the except safety net was silently bypassed. If boto3 isn't
        # configured (no AWS creds, running locally), every DynamoDB call crashed.
        # Fix: single try/except block, self.table stays None if unavailable.
        self._dynamodb_enabled = False
        self.table = None
        try:
            import boto3
            dynamodb = boto3.resource("dynamodb", region_name="us-east-1")
            self.table = dynamodb.Table(dynamodb_table)
            # Probe the table to confirm credentials work
            self.table.load()
            self._dynamodb_enabled = True
            logger.info(f"[Memory] DynamoDB connected: {dynamodb_table}")
        except Exception as e:
            logger.warning(f"[Memory] DynamoDB unavailable — long-term memory disabled: {e}")
            logger.warning("[Memory] To enable: configure AWS credentials (aws configure) or set AWS_ACCESS_KEY_ID env var")
            self.table = None

    # ──────────────────────────────────────────
    # Summarization
    # ──────────────────────────────────────────

    def summarize(
        self,
        messages: list[BaseMessage],
        existing_summary: str = "",
    ) -> str:
        """Progressively summarize conversation history."""
        conversation_text = self._messages_to_text(messages)

        if existing_summary:
            prompt = f"""You are summarizing an HR recruitment conversation.

Existing summary:
{existing_summary}

New conversation to incorporate:
{conversation_text}

Create an updated summary that captures:
1. Who the user is (candidate/recruiter/hiring manager)
2. What roles or positions were discussed
3. Key requirements or preferences mentioned
4. Any decisions or next steps agreed upon
5. Important facts about the candidate (if applicable)

Be concise (max 200 words). Keep specific details like job titles, requirements, and names."""
        else:
            prompt = f"""Summarize this HR recruitment conversation concisely (max 200 words).

Conversation:
{conversation_text}

Capture: user type, roles discussed, key requirements, decisions made, candidate details."""

        response = self.summary_llm.invoke([HumanMessage(content=prompt)])
        summary = response.content.strip()
        logger.info(f"[Memory] Generated summary ({len(summary)} chars)")
        return summary

    # ──────────────────────────────────────────
    # Entity Extraction & Long-Term Memory
    # ──────────────────────────────────────────

    def extract_and_save_entities(
        self,
        session_id: str,
        messages: list[BaseMessage],
        existing_profile: dict,
    ) -> dict:
        """Extract structured entities and persist to DynamoDB (if available)."""
        # Build a safe conversation snippet: redact, summarise, or fetch linked files
        recent = messages[-6:]
        safe_parts = []
        for msg in recent:
            content = msg.content if isinstance(msg.content, str) else ""
            # estimate tokens; fall back to length if encoding fails
            try:
                token_count = len(_enc.encode(content)) if content else 0
            except Exception:
                token_count = len(content)

            if token_count > 2000:
                logger.info("[Memory] Large message detected; preparing content for entity extraction")
                # If the content includes a public Google Drive/Docs link, try to fetch it
                gdrive_match = re.search(r"https?://[^\s]+(drive\.google\.com|docs\.google\.com|drive\.googleusercontent\.com)[^\s]*", content)
                if gdrive_match:
                    url = gdrive_match.group(0)
                    try:
                        fetched = self._fetch_public_gdrive_text(url)
                        if fetched:
                            content = fetched
                    except Exception as e:
                        logger.warning(f"[Memory] Failed to fetch Google Drive file: {e}")

                summary = self._summarize_large_text(content)
                safe_parts.append(f"User: {summary} [original content redacted]")
            else:
                if isinstance(msg, HumanMessage):
                    safe_parts.append(f"User: {content}")
                elif isinstance(msg, AIMessage):
                    safe_parts.append(f"Assistant: {content}")

        conversation_text = "\n".join(safe_parts)

        extraction_prompt = f"""Extract structured information from this HR conversation.
Return ONLY valid JSON, no explanation.

Conversation:
{conversation_text}

Extract this JSON structure (use null for unknown fields):
{{
  "candidate_name": null,
  "target_role": null,
  "years_experience": null,
  "skills": [],
  "location_preference": null,
  "salary_expectation": null,
  "availability": null,
  "applied_jobs": [],
  "interview_scheduled": null
}}"""

        try:
            response = self.summary_llm.invoke([HumanMessage(content=extraction_prompt)])
            raw = response.content.strip()
            # Strip markdown code fences if present and normalize
            if raw.startswith("```"):
                parts = raw.split("```")
                if len(parts) >= 2:
                    raw = parts[1]
                    if raw.lstrip().startswith("json"):
                        raw = raw.lstrip()[4:]

            # Try parsing JSON; if it fails, try to extract the first JSON object
            try:
                extracted = json.loads(raw.strip())
            except Exception:
                m = re.search(r"\{[\s\S]*\}", raw)
                if m:
                    try:
                        extracted = json.loads(m.group(0))
                    except Exception as e:
                        logger.warning(f"[Memory] Failed to parse JSON from LLM output: {e}")
                        return existing_profile
                else:
                    logger.warning("[Memory] No JSON found in LLM output for entity extraction")
                    return existing_profile

            merged = {**existing_profile}
            for k, v in extracted.items():
                if v is not None and v != [] and v != "":
                    merged[k] = v

            self._save_to_dynamodb(session_id, merged)
            return merged

        except Exception as e:
            logger.warning(f"[Memory] Entity extraction failed: {e}")
            return existing_profile

    def _summarize_large_text(self, text: str, max_words: int = 200) -> str:
        """Summarise very long free-text (like resumes) into a short paragraph.

        This reduces LLM prompt size and avoids JSON parse issues when the
        raw resume contains unescaped quotes or binary content.
        """
        # Try using the LLM first, but gracefully fall back on local summarization
        try:
            prompt = f"Summarize the following resume into a concise paragraph (max {max_words} words):\n\n{text}"
            resp = self.summary_llm.invoke([HumanMessage(content=prompt)])
            return resp.content.strip()
        except Exception as e:
            # Detect quota/rate-limit-like errors and fallback
            logger.warning(f"[Memory] LLM summarization failed; falling back to local summarizer: {e}")
            return self._local_summarize(text, max_words=max_words)

    def _local_summarize(self, text: str, max_words: int = 200) -> str:
        """A lightweight, LLM-free summarizer for large resume text.

        This extracts the top lines and any lines containing common resume
        keywords (Experience, Skills, Education, Projects) and returns a
        brief concatenation limited to max_words.
        """
        if not text:
            return ""
        # prefer paragraph splits
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks = []
        keywords = [r"experience", r"skills", r"education", r"project", r"summary", r"objective"]
        for p in paragraphs:
            lower = p.lower()
            if any(k in lower for k in keywords):
                chunks.append(p)
            if len(chunks) >= 3:
                break

        if not chunks:
            # fallback to first N words from the whole text
            words = re.findall(r"\w+", text)
            return " ".join(words[:max_words])

        combined = " \n ".join(chunks)
        words = re.findall(r"\w+", combined)
        return " ".join(words[:max_words])

    def load_long_term_memory(self, session_id: str) -> dict:
        """Load persisted memory from DynamoDB."""
        if not self._dynamodb_enabled or self.table is None:
            return {}
        try:
            response = self.table.get_item(Key={"session_id": session_id})
            return response.get("Item", {}).get("profile", {})
        except Exception as e:
            logger.warning(f"[Memory] DynamoDB load failed: {e}")
            return {}

    def _save_to_dynamodb(self, session_id: str, profile: dict):
        if not self._dynamodb_enabled or self.table is None:
            logger.debug("[Memory] DynamoDB not available, skipping save")
            return
        try:
            self.table.put_item(Item={
                "session_id": session_id,
                "profile": profile,
                "updated_at": int(time.time()),
                "ttl": int(time.time()) + (90 * 24 * 3600),
            })
        except Exception as e:
            logger.error(f"[Memory] DynamoDB save failed: {e}")

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────

    def _messages_to_text(self, messages: list[BaseMessage]) -> str:
        parts = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                parts.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage):
                content = msg.content if isinstance(msg.content, str) else ""
                if content:
                    parts.append(f"Assistant: {content}")
        return "\n".join(parts)

    def _fetch_public_gdrive_text(self, url: str) -> str:
        """Attempt to download a publicly-shared Google Drive/Docs file as text.

        Supports common share links like:
        - https://drive.google.com/file/d/<id>/view?usp=sharing
        - https://drive.google.com/uc?export=download&id=<id>
        - https://docs.google.com/document/d/<id>/export?format=txt

        Returns decoded text when possible, or an empty string on failure.
        """
        try:
            # try docs.google.com/document export first
            m = re.search(r"/document/d/([A-Za-z0-9_-]+)", url)
            if m:
                file_id = m.group(1)
                export_url = f"https://docs.google.com/document/d/{file_id}/export?format=txt"
                r = requests.get(export_url, timeout=15)
                if r.ok and r.headers.get("content-type", "").startswith("text"):
                    return r.text

            # try drive file id pattern
            m2 = re.search(r"/file/d/([A-Za-z0-9_-]+)", url)
            if m2:
                file_id = m2.group(1)
                download_url = f"https://drive.google.com/uc?export=download&id={file_id}"
                r = requests.get(download_url, timeout=15)
                if r.ok:
                    ctype = r.headers.get("content-type", "")
                    if ctype.startswith("text"):
                        return r.text
                    if "pdf" in ctype:
                        # try to extract text if PyPDF2 is available
                        try:
                            from PyPDF2 import PdfReader
                            import io
                            reader = PdfReader(io.BytesIO(r.content))
                            pages = []
                            for p in reader.pages:
                                pages.append(p.extract_text() or "")
                            return "\n\n".join(pages)
                        except Exception:
                            return f"[PDF file downloaded from Google Drive: {url}]"

            # last resort: fetch raw URL
            r = requests.get(url, timeout=15)
            if r.ok and r.headers.get("content-type", "").startswith("text"):
                return r.text
        except Exception as e:
            logger.warning(f"[Memory] Error fetching Google Drive URL {url}: {e}")
        return ""

    def should_compress(self, messages: list[BaseMessage]) -> bool:
        return count_tokens(messages) > self.max_tokens
