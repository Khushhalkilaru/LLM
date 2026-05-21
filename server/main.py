import os
from typing import List
from fastapi import FastAPI, HTTPException, Depends, Security
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
import torch

from model.transformer import Transformer, ModelArgs
from tokenizer.tokenizer import BPETokenizer
from inference.engine import InferenceEngine

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------

app = FastAPI(title="Production LLM API")

# Enable CORS (for Vercel frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your Vercel domain later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# API Key Security
# --------------------------------------------------

API_KEY_NAME = "access_token"
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


async def get_api_key(api_key: str = Security(api_key_header)):
    if api_key == "default_secret_key" or not os.getenv("REQUIRE_AUTH"):
        return api_key
    raise HTTPException(status_code=403, detail="Invalid API Key")


# --------------------------------------------------
# Global Engine
# --------------------------------------------------

engine = None


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "custom-llm-1b"
    messages: List[ChatMessage]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 128  # ✅ Reduced for CPU
    stream: bool = False


# --------------------------------------------------
# Startup (Load Model Once)
# --------------------------------------------------

@app.on_event("startup")
def startup_event():
    global engine

    print("🔄 Loading model...")

    device = torch.device("cpu")

    params = ModelArgs(
        dim=256,
        n_layers=4,
        n_heads=4,
        vocab_size=100284
    )

    model = Transformer(params).to(device)
    model.eval()

    # ✅ Load trained weights (if available)
    model_path = "model/model.pt"
    if os.path.exists(model_path):
        print("📦 Loading weights...")
        model.load_state_dict(torch.load(model_path, map_location=device))

    tokenizer = BPETokenizer("tokenizer/")

    engine = InferenceEngine(model, tokenizer)

    print("✅ Model loaded successfully!")


# --------------------------------------------------
# Health Check
# --------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


# --------------------------------------------------
# Models Endpoint
# --------------------------------------------------

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "custom-llm-1b",
                "object": "model",
                "created": 1677610602,
                "owned_by": "organization"
            }
        ]
    }


# --------------------------------------------------
# Chat Completion Endpoint
# --------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    api_key: str = Depends(get_api_key)
):
    if engine is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # ✅ Build prompt properly
    prompt = ""
    for msg in request.messages:
        prompt += f"<|{msg.role}|>\n{msg.content}\n"
    prompt += "<|assistant|>\n"

    # --------------------------------------------------
    # Streaming Response
    # --------------------------------------------------

    if request.stream:
        async def event_generator():
            import json

            for delta in engine.generate(
                prompt,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                stream=True
            ):
                chunk = {
                    "id": "chatcmpl-123",
                    "object": "chat.completion.chunk",
                    "created": 1677652288,
                    "model": request.model,
                    "choices": [{
                        "index": 0,
                        "delta": {"content": delta},
                        "finish_reason": None
                    }]
                }

                yield f"data: {json.dumps(chunk)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # --------------------------------------------------
    # Normal Response
    # --------------------------------------------------

    response_text = engine.generate(
        prompt,
        max_new_tokens=request.max_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        stream=False
    )

    # ✅ Clean output
    if "<|assistant|>" in response_text:
        response_text = response_text.split("<|assistant|>")[-1].strip()

    return {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1677652288,
        "model": request.model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": response_text,
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(response_text),
            "total_tokens": len(prompt) + len(response_text)
        }
    }