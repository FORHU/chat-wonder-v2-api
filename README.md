# chat-wonder-v2-api

## Observability

- Legal citation drift and auto-repair monitoring runbook: `docs/legal-citation-observability.md`


## Bedrock fallback when OpenAI is out of credits

When OpenAI answers a chat call with HTTP 429 `insufficient_quota` (the account has no credits
left), chat-wonder sends the same call to an OpenAI model on Amazon Bedrock instead. Ordinary
rate limits are not redirected. Chat Completions and Responses API calls are both covered,
streaming and tool calls included; image edits and audio transcription are not. Code:
`bedrock_fallback.py`, hooked into `llm_usage.py` and `legal_responses_chain.create_response`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `AWS_BEARER_TOKEN_BEDROCK` | unset | Bedrock API key. Unset = no fallback, behaviour as before. |
| `BEDROCK_REGION` | `ap-southeast-1` | Region of the Bedrock project. |
| `BEDROCK_FALLBACK_MODEL` | `global.openai.gpt-6.2-astra` | Bedrock model id used for fallback calls. |
| `BEDROCK_FALLBACK_MODEL_MAP` | unset | Optional JSON, OpenAI model -> Bedrock model, e.g. `{"gpt-6.1-terra": "global.openai.gpt-6.1-terra"}`. |
| `BEDROCK_FALLBACK_BASE_URL` | built from the region | Full base URL override. |
| `BEDROCK_FALLBACK_COOLDOWN_SECONDS` | `300` | After an out-of-credits error, skip OpenAI for this long. `0` = always try OpenAI first. |
| `BEDROCK_FALLBACK_ENABLED` | on | `false` switches the fallback off without removing the key. |

In GitHub, `AWS_BEARER_TOKEN_BEDROCK` is a repository secret and the others are repository
variables; `deploy.yml` writes them into the server's `.env`. Usage from fallback calls is
reported under the model name `bedrock/<bedrock model id>`.
