export MOA_REFERENCE_CONTEXT_MODE=trimmed   # default; Hermes-style
export MOA_REFERENCE_PASS_TOOLS=0           # default
export MOA_REFERENCE_PASS_RESPONSE_FORMAT=0 # default
export MOA_IGNORE_REFERENCE_FAILURES=1      # default

# Optional separate temperatures
export MOA_REFERENCE_TEMPERATURE=0.6
export MOA_AGGREGATOR_TEMPERATURE=0.4

# Optional non-standard reference params
export MOA_REFERENCE_ALLOWED_EXTRA_PARAMS=top_k,min_p

export MOA_MAX_AGGREGATION_ATTEMPTS=2

export MOA_LOG_LEVEL=DEBUG
export MOA_LOG_MAX_CHARS=50000

export OPENAI_BASE_URL=http://localhost:8001/v1
export OPENAI_API_KEY=EMPTY
export MOA_REFERENCE_MODELS=Qwen3.4-4B,Gemma4-E4B
export MOA_AGGREGATOR_MODEL=Qwen3.4-4B

export MOA_MODEL_QWEN3_4_4B_BASE_URL=http://localhost:12345/v1
export MOA_MODEL_GEMMA4_E4B_BASE_URL=http://localhost:12346/v1
export MOA_MODEL_QWEN3_4_4B_API_KEY=EMPTY
export MOA_MODEL_GEMMA4_E4B_API_KEY=EMPTY

uvicorn server:app --host 0.0.0.0 --port 8000 --log-level debug

