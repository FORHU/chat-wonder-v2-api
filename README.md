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

In GitHub, `AWS_BEARER_TOKEN_BEDROCK` is a repository secret and the others are repository
variables; `deploy.yml` writes them into the server's `.env`. Usage from fallback calls is
reported under the model name `bedrock/<bedrock model id>`.
