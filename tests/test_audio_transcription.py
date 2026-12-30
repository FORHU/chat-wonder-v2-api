"""Amazon Transcribe as the backup for Whisper when OpenAI is out of credits (audio_transcription.py).

No OpenAI or AWS call: the OpenAI client and the Transcribe client are fakes.
"""
import os
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import audio_transcription as at
import bedrock_fallback

ENV = {"AWS_BEARER_TOKEN_BEDROCK": "test-bedrock-key", "LEGAL_S3_BUCKET_NAME": "case-files"}


class _OutOfCredits(Exception):
    """Shaped like the SDK's RateLimitError for insufficient_quota."""
    status_code = 429
    body = {"message": "You exceeded your current quota.", "type": "insufficient_quota",
            "code": "insufficient_quota"}


class _RateLimited(Exception):
    status_code = 429
    body = {"message": "Rate limit reached.", "code": "rate_limit_exceeded"}


class _FakeOpenAI:
    base_url = "https://api.openai.com/v1/"

    def __init__(self, error=None, text="hello from whisper"):
        self.calls = []

        def create(**kwargs):
            self.calls.append(kwargs)
            if error:
                raise error
            return NS(text=text)

        self.audio = NS(transcriptions=NS(create=create))


class _FakeTranscribe:
    def __init__(self, statuses=("IN_PROGRESS", "COMPLETED"), failure=None):
        self.statuses = list(statuses)
        self.failure = failure
        self.started = []
        self.deleted = []

    def start_transcription_job(self, **params):
        self.started.append(params)

    def get_transcription_job(self, TranscriptionJobName):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        job = {"TranscriptionJobName": TranscriptionJobName, "TranscriptionJobStatus": status}
        if status == "COMPLETED":
            job["Transcript"] = {"TranscriptFileUri": "https://s3.ap-southeast-1.amazonaws.com/aws-transcribe/x.json"}
        if status == "FAILED":
            job["FailureReason"] = self.failure
        return {"TranscriptionJob": job}

    def delete_transcription_job(self, TranscriptionJobName):
        self.deleted.append(TranscriptionJobName)


def _transcript(text):
    return {"results": {"transcripts": [{"transcript": text}]}}


class _AudioFile:
    def __enter__(self):
        fd, self.path = tempfile.mkstemp(suffix=".mp3")
        os.write(fd, b"ID3 fake audio")
        os.close(fd)
        return self.path

    def __exit__(self, *exc):
        os.unlink(self.path)


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        bedrock_fallback.reset()
        self.aws_calls = []

    def tearDown(self):
        bedrock_fallback.reset()

    def aws(self, s3_key, filename=None):
        self.aws_calls.append((s3_key, filename))
        return "hello from transcribe"

    def test_whisper_answers_when_openai_has_credits(self):
        client = _FakeOpenAI()
        with patch.dict(os.environ, ENV, clear=False), _AudioFile() as path:
            text = at.transcribe(client, path, s3_key="uploads/a.mp3", filename="a.mp3", aws=self.aws)
        self.assertEqual(text, "hello from whisper")
        self.assertEqual(client.calls[0]["model"], "whisper-1")
        self.assertEqual(self.aws_calls, [])

    def test_out_of_credits_goes_to_transcribe_and_stays_there(self):
        client = _FakeOpenAI(error=_OutOfCredits())
        with patch.dict(os.environ, ENV, clear=False), _AudioFile() as path:
            first = at.transcribe(client, path, s3_key="uploads/a.mp3", filename="a.mp3", aws=self.aws)
            second = at.transcribe(client, path, s3_key="uploads/b.mp3", filename="b.mp3", aws=self.aws)
        self.assertEqual((first, second), ("hello from transcribe", "hello from transcribe"))
        # The second file skips OpenAI: the cooldown the first one started is shared with the chat.
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(self.aws_calls, [("uploads/a.mp3", "a.mp3"), ("uploads/b.mp3", "b.mp3")])

    def test_a_plain_rate_limit_is_raised_as_before(self):
        client = _FakeOpenAI(error=_RateLimited())
        with patch.dict(os.environ, ENV, clear=False), _AudioFile() as path:
            with self.assertRaises(_RateLimited):
                at.transcribe(client, path, s3_key="uploads/a.mp3", aws=self.aws)
        self.assertEqual(self.aws_calls, [])

    def test_no_backup_without_the_bucket_or_when_switched_off(self):
        for env in ({"AWS_BEARER_TOKEN_BEDROCK": "k", "LEGAL_S3_BUCKET_NAME": ""},
                    {**ENV, "TRANSCRIBE_FALLBACK_ENABLED": "false"},
                    {"AWS_BEARER_TOKEN_BEDROCK": "", "LEGAL_S3_BUCKET_NAME": "case-files"}):
            bedrock_fallback.reset()
            client = _FakeOpenAI(error=_OutOfCredits())
            with self.subTest(env=env), patch.dict(os.environ, env, clear=False), _AudioFile() as path:
                with self.assertRaises(_OutOfCredits):
                    at.transcribe(client, path, s3_key="uploads/a.mp3", aws=self.aws)
        self.assertEqual(self.aws_calls, [])

    def test_force_flag_skips_openai(self):
        client = _FakeOpenAI()
        with patch.dict(os.environ, {**ENV, "BEDROCK_FALLBACK_FORCE": "true"}, clear=False), _AudioFile() as path:
            text = at.transcribe(client, path, s3_key="uploads/a.mp3", aws=self.aws)
        self.assertEqual(text, "hello from transcribe")
        self.assertEqual(client.calls, [])


class TranscribeWithAwsTests(unittest.TestCase):
    def run_job(self, fake, env=None, fetch=None):
        sleeps = []
        with patch.dict(os.environ, {**ENV, **(env or {})}, clear=False):
            text = at.transcribe_with_aws("uploads/case/voice note.m4a", "voice note.m4a", client=fake,
                                          fetch=fetch or (lambda uri: _transcript("Good morning.")),
                                          sleep=sleeps.append)
        return text, sleeps

    def test_reads_the_s3_object_and_returns_the_transcript(self):
        fake = _FakeTranscribe()
        text, sleeps = self.run_job(fake)
        self.assertEqual(text, "Good morning.")
        params = fake.started[0]
        self.assertEqual(params["Media"], {"MediaFileUri": "s3://case-files/uploads/case/voice note.m4a"})
        self.assertEqual(params["MediaFormat"], "m4a")
        self.assertTrue(params["IdentifyLanguage"])
        self.assertEqual(params["LanguageOptions"], ["en-US", "tl-PH", "ko-KR"])
        self.assertTrue(params["TranscriptionJobName"].startswith("chat-wonder-audio-"))
        self.assertEqual(len(sleeps), 1)
        # The job (and with it the transcript at AWS) is deleted afterwards.
        self.assertEqual(fake.deleted, [params["TranscriptionJobName"]])

    def test_one_language_is_stated_not_identified(self):
        fake = _FakeTranscribe(statuses=("COMPLETED",))
        self.run_job(fake, env={"TRANSCRIBE_LANGUAGE_OPTIONS": "en-GB"})
        params = fake.started[0]
        self.assertEqual(params["LanguageCode"], "en-GB")
        self.assertNotIn("IdentifyLanguage", params)

    def test_a_failed_job_raises_and_is_deleted(self):
        fake = _FakeTranscribe(statuses=("FAILED",), failure="Unsupported media")
        with self.assertRaisesRegex(at.TranscriptionError, "Unsupported media"):
            self.run_job(fake)
        self.assertEqual(len(fake.deleted), 1)

    def test_gives_up_after_the_timeout(self):
        fake = _FakeTranscribe(statuses=("IN_PROGRESS",))
        clock = iter(range(0, 10_000, 5))
        with patch.dict(os.environ, {**ENV, "TRANSCRIBE_TIMEOUT_S": "20"}, clear=False):
            with self.assertRaisesRegex(at.TranscriptionError, "did not finish"):
                at.transcribe_with_aws("uploads/a.mp3", client=fake, fetch=lambda uri: {},
                                       sleep=lambda s: None, clock=lambda: next(clock))
        self.assertEqual(len(fake.deleted), 1)

    def test_refuses_a_transcript_link_that_is_not_on_aws(self):
        with self.assertRaises(at.TranscriptionError):
            at._fetch_json("https://example.com/transcript.json")
        with self.assertRaises(at.TranscriptionError):
            at._fetch_json("http://s3.amazonaws.com/x.json")

    def test_needs_the_bucket(self):
        with patch.dict(os.environ, {"LEGAL_S3_BUCKET_NAME": ""}, clear=False):
            with self.assertRaises(at.TranscriptionError):
                at.transcribe_with_aws("uploads/a.mp3", client=_FakeTranscribe())


if __name__ == "__main__":
    unittest.main()
