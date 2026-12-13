"""The one model every Codex call of this project uses (user's choice, 2026-12-12): GPT-6-Astra (gpt-6-astra), reasoning effort medium; astra-6.3 is not served to Codex with a ChatGPT account.

Read by vlm_query.py, grasp/vlm_select.py and frontend/astra_props.py (their --model / --effort defaults) and by
risk_mvp/codex_agent.sh (the coding agent's `codex exec`). Change it here only.
"""
MODEL = 'gpt-6-astra'
EFFORT = 'medium'
