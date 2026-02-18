# Project Guidelines

## Security
- NEVER hardcode API keys, secrets, or credentials in source files
- All secrets must live in `.env` (which is in `.gitignore` and never committed)
- `config.py` reads from environment variables only — no default secret values
- When showing config examples, use placeholders like `your-api-key-here`

## LLM Configuration
- The project uses a locally hosted OpenAI-compatible LLM
- Connection details are in `.env` (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)
- `config.py` loads these via `python-dotenv` and environment variables
