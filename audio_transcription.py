# -*- coding: utf-8 -*-
"""Speech to text for uploaded audio, with Amazon Transcribe as the backup for Whisper.

OpenAI's Whisper (whisper-1) transcribes uploaded audio first, as before. When OpenAI answers that
the account is out of credits, the same file is transcribed by Amazon Transcribe instead. Bedrock
has no speech-to-text model, so this backup is Transcribe, not Bedrock. It uses the same switch as
the Bedrock backup (bedrock_fallback): the same out-of-credits test, the same 5-minute stay on the
backup once OpenAI has said so, and BEDROCK_FALLBACK_FORCE for testing.

Every caller already has the file in S3 (it downloaded it from there), so Transcribe reads it from
the same object: a batch job on s3://<LEGAL_S3_BUCKET_NAME>/<s3_key>, with the language picked from
TRANSCRIBE_LANGUAGE_OPTIONS (the same three ilovelawyer-api uses). The transcript is read from the
link Transcribe gives back, and the job is deleted afterwards, which also deletes its transcript at
AWS. Nothing is written to our buckets.

Used by the three places that took audio to Whisper: POST /api/legal/analyze-document, and the
analyze_document (PH) and analyze_document_uk / analyze_document_kr tools.

Configuration (environment):

    LEGAL_S3_BUCKET_NAME          The bucket the audio is in (already set wherever these work).
    TRANSCRIBE_REGION             Region of the Transcribe job. Must be the bucket's region.
                                  Default AWS_REGION, then ap-southeast-1.
    TRANSCRIBE_LANGUAGE_OPTIONS   Comma-separated languages for Transcribe to pick from (one
                                  dialect per language). Default en-US,tl-PH,ko-KR. One value
                                  means that language is used without identification.
    TRANSCRIBE_TIMEOUT_S          How long to wait for a job. Default 600.
    TRANSCRIBE_POLL_S             Seconds between checks on a job. Default 3.
    TRANSCRIBE_FALLBACK_ENABLED   Set to false to switch this backup off. Default on.

The AWS identity chat-wonder runs as needs transcribe:StartTranscriptionJob,
transcribe:GetTranscriptionJob and transcribe:DeleteTranscriptionJob, plus s3:GetObject on the
bucket (which it already has, since it downloads these files).
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Optional

import bedrock_fallback

log = logging.getLogger(__name__)

WHISPER_MODEL = "whisper-1"
DEFAULT_REGION = "ap-southeast-1"
DEFAULT_LANGUAGE_OPTIONS = ("en-US", "tl-PH", "ko-KR")
JOB_PREFIX = "chat-wonder-audio-"
# Transcribe's MediaFormat for each extension the callers accept.
MEDIA_FORMATS = {".mp3": "mp3", ".wav": "wav", ".m4a": "m4a", ".mp4": "mp4", ".flac": "flac",
                 ".ogg": "ogg", ".webm": "webm", ".amr": "amr"}
_HTTP_TIMEOUT_S = 30


class TranscriptionError(RuntimeError):
    """Amazon Transcribe could not transcribe the file."""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def _bucket() -> str:
    return (os.getenv("LEGAL_S3_BUCKET_NAME") or "").strip()


def region() -> str:
    return (os.getenv("TRANSCRIBE_REGION") or os.getenv("AWS_REGION") or DEFAULT_REGION).strip()


def language_options() -> list[str]:
    raw = os.getenv("TRANSCRIBE_LANGUAGE_OPTIONS") or ""
    options = [o.strip() for o in raw.split(",") if o.strip()]
    return options or list(DEFAULT_LANGUAGE_OPTIONS)


def backup_ready() -> bool:
    """True when Transcribe can stand in: switched on, and the file's bucket is known."""
    switch = (os.getenv("TRANSCRIBE_FALLBACK_ENABLED") or "").strip().lower()
    if switch in ("0", "false", "no", "off"):
        return False
    return bool(_bucket())


def _transcribe_client():
    import boto3

    access_key = os.getenv("AWS_ACCESS_KEY_ID", "")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    if access_key and secret_key:
        return boto3.client("transcribe", aws_access_key_id=access_key, aws_secret_access_key=secret_key,
                            region_name=region())
    return boto3.client("transcribe", region_name=region())


def _fetch_json(url: str) -> dict:
    """The transcript JSON from the link Transcribe gives (a presigned link on an AWS host)."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (host == "amazonaws.com" or host.endswith(".amazonaws.com")):
        raise TranscriptionError("Transcribe returned a transcript link that is not on AWS.")
    with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _job_params(job_name: str, s3_key: str, filename: str) -> dict:
    options = language_options()
    params: dict[str, Any] = {
        "TranscriptionJobName": job_name,
        "Media": {"MediaFileUri": f"s3://{_bucket()}/{s3_key.lstrip('/')}"},
    }
    if len(options) == 1:
        params["LanguageCode"] = options[0]
    else:
        params["IdentifyLanguage"] = True
        params["LanguageOptions"] = options
    media_format = MEDIA_FORMATS.get(os.path.splitext(filename or s3_key)[1].lower())
    if media_format:
        params["MediaFormat"] = media_format
    return params


def transcribe_with_aws(s3_key: str, filename: Optional[str] = None, *, client: Any = None,
                        fetch: Callable[[str], dict] = _fetch_json,
                        sleep: Callable[[float], None] = time.sleep,
                        clock: Callable[[], float] = time.monotonic) -> str:
    """The text of s3://<LEGAL_S3_BUCKET_NAME>/<s3_key>, from an Amazon Transcribe batch job.
    Raises TranscriptionError when the job fails, times out or returns no transcript."""
    if not _bucket():
        raise TranscriptionError("LEGAL_S3_BUCKET_NAME is not set, so Transcribe can't find the file.")
    transcribe = client or _transcribe_client()
    job_name = JOB_PREFIX + uuid.uuid4().hex
    transcribe.start_transcription_job(**_job_params(job_name, s3_key, filename or ""))
    log.info("[audio] OpenAI is out of credits: transcribing %s with Amazon Transcribe (%s, job %s)",
             filename or s3_key, region(), job_name)
    deadline = clock() + _env_float("TRANSCRIBE_TIMEOUT_S", 600)
    poll = max(0.5, _env_float("TRANSCRIBE_POLL_S", 3))
    try:
        while True:
            job = transcribe.get_transcription_job(TranscriptionJobName=job_name).get("TranscriptionJob") or {}
            status = job.get("TranscriptionJobStatus")
            if status == "COMPLETED":
                uri = (job.get("Transcript") or {}).get("TranscriptFileUri")
                if not uri:
                    raise TranscriptionError("Transcribe finished without a transcript.")
                results = (fetch(uri) or {}).get("results") or {}
                texts = [str(t.get("transcript") or "").strip() for t in results.get("transcripts") or []]
                return " ".join(t for t in texts if t)
            if status == "FAILED":
                raise TranscriptionError(f"Transcribe failed: {job.get('FailureReason') or 'no reason given'}")
            if clock() >= deadline:
                raise TranscriptionError("Transcribe did not finish in time.")
            sleep(poll)
    finally:
        try:
            transcribe.delete_transcription_job(TranscriptionJobName=job_name)
        except Exception as e:  # noqa: BLE001 - a job left behind is not worth failing the upload over
            log.warning("[audio] could not delete Transcribe job %s: %s", job_name, e)


def transcribe(client: Any, path: str, *, s3_key: str, filename: Optional[str] = None,
               aws: Callable[..., str] = transcribe_with_aws) -> str:
    """The text of the audio file at `path`: Whisper on `client` (an OpenAI client), or Amazon
    Transcribe on the same file in S3 while OpenAI is out of credits. Any other OpenAI error is
    raised as before."""
    if backup_ready() and bedrock_fallback.should_skip_openai(client):
        return aws(s3_key, filename)
    try:
        with open(path, "rb") as audio_file:
            return client.audio.transcriptions.create(model=WHISPER_MODEL, file=audio_file).text
    except Exception as e:
        if backup_ready() and bedrock_fallback.should_fall_back(client, e):
            return aws(s3_key, filename)
        raise
