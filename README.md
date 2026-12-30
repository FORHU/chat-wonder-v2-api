# chat-wonder-v2-api

## Observability

- Legal citation drift and auto-repair monitoring runbook: `docs/legal-citation-observability.md`


## Bedrock fallback when OpenAI is out of credits

When OpenAI answers a chat call with HTTP 429 `insufficient_quota` (the account has no credits
left), chat-wonder sends the same call to an OpenAI model on Amazon Bedrock instead. Ordinary
rate limits are not redirected. Chat Completions and Responses API calls are both covered,
streaming and tool calls included, and so is the reasoning pane's translation into the reader's
language; image edits and audio transcription are not. Code:
`bedrock_fallback.py`, hooked into `llm_usage.py` and `legal_responses_chain.create_response`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AWS_BEARER_TOKEN_BEDROCK` | unset | Bedrock API key. Unset = no fallback, behaviour as before. |
| `BEDROCK_REGION` | `ap-southeast-1` | Region of the Bedrock project. |
| `BEDROCK_FALLBACK_MODEL` | `global.openai.gpt-6.2-astra` | Model for anything with no match below, and the second try if Bedrock refuses a matched model. |
| `BEDROCK_FALLBACK_MODEL_MAP` | unset | Optional JSON, OpenAI model -> Bedrock model, added to and overriding the built-in matches, e.g. `{"gpt-4o": "global.openai.gpt-6-luna"}`. |
| `BEDROCK_FALLBACK_BASE_URL` | built from the region | Full base URL override. |
| `BEDROCK_FALLBACK_COOLDOWN_SECONDS` | `300` | After an out-of-credits error, skip OpenAI for this long. `0` = always try OpenAI first. |
| `BEDROCK_FALLBACK_ENABLED` | on | `false` switches the fallback off without removing the key. |
| `BEDROCK_FALLBACK_FORCE` | off | Testing only: `true` sends every call to Bedrock as if OpenAI were out of credits. |

Each model falls back to its own match on Bedrock (`BUILTIN_MODEL_MAP` in `bedrock_fallback.py`):

| OpenAI model asked for | Bedrock model used |
| --- | --- |
| gpt-5.6-luna, gpt-5.6-terra, gpt-5.6-sol, gpt-6-luna, gpt-6-sol, gpt-6-astra, gpt-6.1-terra, gpt-6.1-sol, gpt-6.2-astra, gpt-6.2-sol, gpt-6.3-astra | the same model, `global.openai.<model>` |
| gpt-4o-mini, gpt-4.1-mini, gpt-4.1-nano, gpt-3.5-turbo | `global.openai.gpt-5.6-luna` |
| gpt-4o, gpt-4.1, gpt-4, gpt-4-turbo | `global.openai.gpt-5.6-terra` |
| anything else | `BEDROCK_FALLBACK_MODEL` |

A call from an older model with no twin on Bedrock (gpt-4o, gpt-4.1, gpt-3.5) is sent with
`reasoning_effort="none"`, and every call is shaped for its Bedrock model by
`model_registry.shape_chat_args` (`max_tokens` becomes `max_completion_tokens`, `temperature` is
dropped where the model rejects it).

Not covered:

- Image edits and audio transcription: Bedrock has no equivalent of those OpenAI endpoints.
- ilovelawyer-api's embeddings (`src/utils/embedding.ts`) call OpenAI only. During an outage new
  uploads aren't indexed, and the search that picks the most relevant excerpts of a case's
  documents fails. ilovelawyer-api then sends the case's document list without those excerpts
  (or a single document's first passages), so chat-wonder still knows which documents the case
  has and can fetch one with its document tool, but answers aren't grounded in ranked excerpts.
- The UK host: `deploy-uk.yml` is unchanged on purpose while the UK deploy is paused, so the UK
  host has no Bedrock key and no backup.
- Capacity: when OpenAI runs out, all traffic moves to Bedrock at once. Bedrock's per-model quotas
  in ap-southeast-1 (Service Quotas console, tokens per minute with output tokens counted 10x)
  limit how much it can take; a Bedrock 429 is retried twice by the SDK, then raised.

Video analysis (`video_analysis.py`) uses the same switch, but Bedrock's GPT-6.3 Astra takes text
and images only and has no `video_read` tool. On the backup, a part's still frames are sent as
images (`VIDEO_BEDROCK_FPS`, default 1 a second, at up to `VIDEO_BEDROCK_FRAME_SIZE`, default
768x432), with the part's timed transcript, and the model may ask to see up to
`VIDEO_BEDROCK_CLOSER_LOOKS` (3) stretches of up to `VIDEO_BEDROCK_CLOSER_LOOK_S` (20) seconds again
at `VIDEO_BEDROCK_CLOSER_FPS` (2) a second. TwelveLabs Pegasus 1.5 (`VIDEO_PEGASUS_MODEL`, default
`global.twelvelabs.pegasus-1-5-v1:0`, InvokeModel with the same Bedrock key) describes each part's
sounds other than speech from a small copy of the part sent in the request (up to 25 MB as base64);
`VIDEO_PEGASUS_ENABLED=false` turns that off. Its usage is reported as
`bedrock/global.twelvelabs.pegasus-1-5-v1:0` with the seconds of video it read (`video_seconds`).
A part made on the backup starts with a note saying so.

In GitHub, `AWS_BEARER_TOKEN_BEDROCK` is a repository secret and the others are repository
variables; `deploy.yml` writes them into the server's `.env`. Usage from fallback calls is
reported under the model name `bedrock/<bedrock model id>`.
