---
title: Qwen 2.5 FineTunning
emoji: 🌌
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
---

# 🚀 Qwen Python Instruction Model — AI Studio

> **Fine-tuned `Qwen2.5-0.5B` on 18k Python instruction examples, served via a high-performance FastAPI backend and a premium interactive dashboard.**


🤗 **Model on HuggingFace:** [jayesh1234343/qwen-python-instruct](https://huggingface.co/jayesh1234343/qwen-python-instruct)

---

## 📌 Usage Example: Calculating a Sum

To use the model effectively, provide a clear **Instruction** and optional **Context**.

| Field | Example Value |
|---|---|
| **Instruction** | `Create a function to calculate the sum of a sequence of integers.` |
| **Input Context** | `[1, 2, 3, 4, 5]` |

### Expected Output:
```python
# Python code
def sum_sequence(sequence):
    total_sum = 0
    for num in sequence:
        total_sum += num
    return total_sum

# Test Example
print(sum_sequence([1, 2, 3, 4, 5]))  # Output: 15
```

---

## 📁 Project Structure

```
FullModel-FT/
├── app.py                  # FastAPI inference server
├── train.py                # Colab fine-tuning script (reference)
├── Dockerfile              # Container definition
├── requirements.txt        # API dependencies
├── requirements-train.txt  # Training-only dependencies (Colab)
├── .env                    # Environment variables (local dev)
├── .dockerignore
└── .gitignore
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `jayesh1234343/qwen-python-instruct` | HuggingFace model repo |
| `MAX_NEW_TOKENS` | `300` | Max tokens per response |
| `DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `HF_TOKEN` | _(unset)_ | Required only for private models |

---

## ▶️ Run Locally (without Docker)

```bash
# 1. Create virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) copy and edit .env
copy .env .env.local

# 4. Start the server
uvicorn app:app --reload --port 8000
```

The model is downloaded from HuggingFace on first startup (~1 GB).

---

## 🐳 Run with Docker

```bash
# Build the image
docker build -t qwen-api .

# Run (CPU)
docker run --env-file .env -p 8000:8000 qwen-api

# Run (GPU — requires nvidia-container-toolkit)
docker run --gpus all --env-file .env -p 8000:8000 qwen-api
```

---

## 🧪 Test the API

### Swagger UI
Open [http://localhost:8000/docs](http://localhost:8000/docs) in your browser.

### cURL

```bash
curl -X POST "http://localhost:8000/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "instruction": "Write a Python function to reverse a string",
    "input": "",
    "max_new_tokens": 200,
    "temperature": 0.7
  }'
```

### Python

```python
import requests

resp = requests.post(
    "http://localhost:8000/generate",
    json={
        "instruction": "Write a Python function to check if a number is prime",
        "input": "",
    },
)
print(resp.json()["response"])
```

### Example Response

```json
{
  "instruction": "Write a Python function to reverse a string",
  "input": "",
  "response": "def reverse_string(s):\n    return s[::-1]",
  "tokens_generated": 24,
  "latency_ms": 1843.5
}
```

---

## 🌐 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Root — confirms server is live |
| `GET` | `/health` | Model & device status |
| `POST` | `/generate` | Generate Python code |

### POST `/generate` — Request Body

| Field | Type | Default | Description |
|---|---|---|---|
| `instruction` | string | **required** | The Python task description |
| `input` | string | `""` | Optional context / sample data |
| `max_new_tokens` | int | `300` | Response length cap (50–1024) |
| `temperature` | float | `0.7` | Creativity (0.1–2.0) |

---

## ☁️ Deployment

### Render (recommended for free tier)

1. Push this repo to GitHub
2. Create a new **Web Service** on [Render](https://render.com)
3. Set **Start Command**: `uvicorn app:app --host 0.0.0.0 --port 8000`
4. Add environment variables from `.env`

### Railway / Fly.io

Both support Docker deployments out of the box — just link the repo and set the env vars.

---

## 🧠 Training Details

| Parameter | Value |
|---|---|
| LoRA rank (r) | 16 |
| LoRA alpha | 16 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Batch size | 2 (+ 4 grad accumulation steps) |
| Max steps | 300 |
| Learning rate | 2e-4 |
| LR scheduler | Cosine |
| Quantisation | 4-bit (NF4) |
| Framework | Unsloth + TRL |

---

## ⚖️ Trade-offs

| Decision | Reason |
|---|---|
| Small model (0.5B) | Fits within free-tier GPU / 2 GB memory |
| QLoRA | Efficient fine-tuning without full VRAM |
| FastAPI | Lightweight, async, auto Swagger docs |
| Docker | Reproducible across any environment |

---

## 🚀 Future Improvements

- [ ] Streaming responses (`StreamingResponse`)
- [ ] CodeBLEU evaluation script
- [ ] Gradio / Streamlit UI
- [ ] Prompt caching

---

## 👨‍💻 Author

**Jayesh Revekar** — [jayesh1234343/qwen-python-instruct](https://huggingface.co/jayesh1234343/qwen-python-instruct)
