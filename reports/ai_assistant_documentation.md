# Hugging Face AI Assistant Documentation (Phase 12)

**Module:** `src/ai/hf_assistant.py`  
**Configuration Template:** `.env.example` (`HUGGINGFACE_API_TOKEN`, `HUGGINGFACE_MODEL`)

## 1. Architecture & Grounding Controls
- **Environment-Based Secrets:** Reads `HUGGINGFACE_API_TOKEN` (or `HF_TOKEN`) from `.env` or session input; never persists or logs tokens.
- **Fact-Grounded Prompting:** Before calling `huggingface_hub.InferenceClient`, `build_verified_analytics_context()` queries the active SQLite database (`student_records`) and saved ML metadata (`extended_clf_metadata.json`, `salary_metadata.json`) so all numbers come from verified outputs rather than LLM invention.
- **Graceful Fallback:** If no API token is configured or the Inference API fails, `ask_placement_assistant()` returns a deterministic grounded summary built strictly from SQLite & ML outputs alongside clear setup instructions.

## 2. Manual Setup to Enable Live LLM Responses
1. Generate a Hugging Face User Access Token at `https://huggingface.co/settings/tokens`.
2. Copy `.env.example` to `.env` and set `HUGGINGFACE_API_TOKEN=<your_token>` (never commit `.env`).
3. Alternatively, paste a session-only token in the AI Assistant sidebar input inside `main.py`.
