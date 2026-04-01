"""
FastAPI service for Qwen2.5-0.5B Python Instruction Model.

Endpoints:
    GET  /         — Health check
    GET  /health   — Detailed health status
    POST /generate — Generate Python code from instruction

Environment Variables:
    MODEL_NAME     — HuggingFace model repo (default: local ./qwen-python-model)
    MAX_NEW_TOKENS — Max tokens to generate (default: 300)
    DEVICE         — "cuda" | "cpu" | "auto" (default: auto)
"""

import os
import time
import logging
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
ADAPTER_NAME   = os.getenv("MODEL_NAME", "jayesh1234343/qwen-python-instruct")
BASE_MODEL     = "Qwen/Qwen2.5-0.5B"   # base model the adapter was trained on
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", 300))
DEVICE_PREF    = os.getenv("DEVICE", "auto")

# ─── Global Model State ───────────────────────────────────────────────────────
_tokenizer = None
_model     = None
_device    = None


def _load_model():
    """
    Load tokenizer from the adapter repo, then load the base Qwen model
    and apply the fine-tuned LoRA adapter on top (PEFT pattern).
    """
    global _tokenizer, _model, _device

    hf_token = os.getenv("HF_TOKEN")

    # ── Tokenizer (from adapter repo — it stores the tokenizer files) ──────────
    logger.info(f"Loading tokenizer from adapter: {ADAPTER_NAME}")
    _tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_NAME,
        trust_remote_code=True,
        token=hf_token,
    )

    has_gpu = torch.cuda.is_available()
    logger.info(f"CUDA available: {has_gpu}")

    # ── Base model ─────────────────────────────────────────────────────────────
    logger.info(f"Loading base model: {BASE_MODEL}")
    if has_gpu:
        try:
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                trust_remote_code=True,
                load_in_4bit=True,
                device_map="auto",
                token=hf_token,
            )
            _device = "cuda"
        except Exception as e:
            logger.warning(f"4-bit failed ({e}), falling back to fp16")
            base = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
                token=hf_token,
            )
            _device = "cuda"
    else:
        logger.info("No GPU — loading base model on CPU.")
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            token=hf_token,
        )
        _device = "cpu"

    # ── Apply LoRA adapter ─────────────────────────────────────────────────────
    logger.info(f"Applying LoRA adapter: {ADAPTER_NAME}")
    _model = PeftModel.from_pretrained(
        base,
        ADAPTER_NAME,
        token=hf_token,
    )

    if _device == "cpu":
        _model = _model.to("cpu")

    _model.eval()
    logger.info(f"✅ Model ready on device: {_device}")


# ─── Lifespan (replaces @app.on_event) ───────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield
    logger.info("Shutting down — releasing model.")


# ─── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Qwen Python Instruction API",
    description=(
        "Fine-tuned Qwen2.5-0.5B model for Python code generation. "
        "Send an instruction (and optional input context) to receive a Python code response."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ──────────────────────────────────────────────────────────────────
class GenerateRequest(BaseModel):
    instruction: str = Field(
        ...,
        min_length=5,
        description="The Python task to solve.",
        example="Write a Python function to reverse a string.",
    )
    input: str = Field(
        default="",
        description="Optional context or sample input for the task.",
        example="",
    )
    max_new_tokens: int = Field(
        default=MAX_NEW_TOKENS,
        ge=50,
        le=1024,
        description="Maximum tokens to generate.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=2.0,
        description="Sampling temperature.",
    )


class GenerateResponse(BaseModel):
    instruction:   str
    input:         str
    response:      str
    tokens_generated: int
    latency_ms:    float


class HealthResponse(BaseModel):
    status:       str
    model:        str
    device:       str
    cuda_available: bool


# ─── Utility ──────────────────────────────────────────────────────────────────
def _build_prompt(instruction: str, inp: str) -> str:
    input_section = f"\n### Input:\n{inp.strip()}" if inp.strip() else ""
    return (
        f"### Instruction:\n{instruction.strip()}"
        f"{input_section}\n\n"
        f"### Response:\n"
    )


def _extract_response(full_text: str) -> str:
    """Return only the text after '### Response:'."""
    marker = "### Response:"
    idx = full_text.rfind(marker)
    if idx != -1:
        return full_text[idx + len(marker):].strip()
    return full_text.strip()


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse, tags=["UI"])
def root():
    """Serves the main Qwen Python Instruction Dashboard."""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return """
        <html>
            <body style="background:#0f172a; color:#f8fafc; font-family:sans-serif; display:flex; align-items:center; justify-content:center; height:100vh;">
                <div style="text-align:center;">
                    <h1>🌌 Dashboard Loading...</h1>
                    <p>Creating the interface file. Please refresh in 5 seconds.</p>
                </div>
            </body>
        </html>
        """


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    """Returns model & device status."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded.")
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        device=_device,
        cuda_available=torch.cuda.is_available(),
    )


@app.post("/generate", response_model=GenerateResponse, tags=["Inference"])
def generate(req: GenerateRequest):
    """
    Generate a Python code response from an instruction.

    - **instruction**: Describe the Python task.
    - **input**: (Optional) Additional context or sample data.
    - **max_new_tokens**: Limit response length.
    - **temperature**: Control creativity (lower = more deterministic).
    """
    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    prompt = _build_prompt(req.instruction, req.input)

    try:
        t0     = time.perf_counter()
        inputs = _tokenizer(prompt, return_tensors="pt").to(_device)

        with torch.no_grad():
            output_ids = _model.generate(
                **inputs,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                do_sample=req.temperature > 0,
                pad_token_id=_tokenizer.eos_token_id,
                eos_token_id=_tokenizer.eos_token_id,
                repetition_penalty=1.1,
            )

        latency_ms = (time.perf_counter() - t0) * 1000
        full_text  = _tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # --- DEBUG LOGGING ---
        print("\n" + "="*50)
        print("DEBUG: RAW MODEL OUTPUT:")
        print(full_text)
        print("="*50 + "\n")
        # ---------------------

        response   = _extract_response(full_text)
        
        # If extraction left us with the original prompt (rare), try to trim manually
        if len(response) > len(req.instruction) and req.instruction in response[:len(req.instruction)+20]:
             # Try a fallback split if markers failed
             potential_splits = ["### Response:", "Response:", "Python:"]
             for ps in potential_splits:
                 if ps in full_text:
                     response = full_text.split(ps)[-1].strip()
                     break

        tokens_gen = int(output_ids.shape[-1]) - int(inputs["input_ids"].shape[-1])

        logger.info(
            f"Generated {tokens_gen} tokens in {latency_ms:.0f}ms "
            f"| instruction: {req.instruction[:60]}..."
        )

        return GenerateResponse(
            instruction=req.instruction,
            input=req.input,
            response=response,
            tokens_generated=tokens_gen,
            latency_ms=round(latency_ms, 2),
        )

    except torch.cuda.OutOfMemoryError:
        logger.error("CUDA OOM during generation.")
        raise HTTPException(
            status_code=500,
            detail="GPU out of memory. Reduce max_new_tokens or restart the server.",
        )
    except Exception as e:
        logger.exception(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─── Run Locally ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
