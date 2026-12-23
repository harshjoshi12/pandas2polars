#!/usr/bin/env python3
"""
FastAPI Server for Fine-tuned Model (vLLM or Ollama)

Serves the quantized GGUF model via OpenAI-compatible API.
"""

import argparse
import os
from pathlib import Path
from typing import Optional
from loguru import logger
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# ──────────────────────────────────────────────────────────────
# Request/Response Models
# ──────────────────────────────────────────────────────────────

class CompletionRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.95
    stop: Optional[list[str]] = None


class CompletionResponse(BaseModel):
    text: str
    tokens_used: int
    model: str


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.1
    top_p: float = 0.95


class ChatResponse(BaseModel):
    message: ChatMessage
    tokens_used: int
    model: str


# ──────────────────────────────────────────────────────────────
# Model Backends
# ──────────────────────────────────────────────────────────────

class ModelBackend:
    """Abstract model backend."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    def complete(self, prompt: str, max_tokens: int, temperature: float, top_p: float, stop: list[str]) -> tuple[str, int]:
        raise NotImplementedError

    def chat(self, messages: list[dict], max_tokens: int, temperature: float, top_p: float) -> tuple[str, int]:
        raise NotImplementedError


class VLLMBackend(ModelBackend):
    """vLLM backend for GPU serving."""

    def __init__(self, model_path: str, model_name: str = "pandas2polars"):
        super().__init__(model_name)
        from vllm import LLM, SamplingParams
        logger.info(f"Loading vLLM model from {model_path}")
        self.llm = LLM(model=model_path, trust_remote_code=True, gpu_memory_utilization=0.9)
        self.sampling_params_cls = SamplingParams

    def complete(self, prompt: str, max_tokens: int, temperature: float, top_p: float, stop: list[str]) -> tuple[str, int]:
        params = self.sampling_params_cls(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        outputs = self.llm.generate([prompt], params)
        output = outputs[0]
        return output.outputs[0].text, len(output.outputs[0].token_ids)

    def chat(self, messages: list[dict], max_tokens: int, temperature: float, top_p: float) -> tuple[str, int]:
        # Convert to prompt format
        prompt = self._messages_to_prompt(messages)
        return self.complete(prompt, max_tokens, temperature, top_p, [])

    def _messages_to_prompt(self, messages: list[dict]) -> str:
        """Convert chat messages to prompt."""
        prompt = ""
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                prompt += f"<|system|>\n{content}\n"
            elif role == "user":
                prompt += f"<|user|>\n{content}\n"
            elif role == "assistant":
                prompt += f"<|assistant|>\n{content}\n"
        prompt += "<|assistant|>\n"
        return prompt


class OllamaBackend(ModelBackend):
    """Ollama backend (local, CPU/GPU)."""

    def __init__(self, model_name: str = "pandas2polars"):
        super().__init__(model_name)
        import ollama
        self.client = ollama.Client()
        self.model_name = model_name
        logger.info(f"Using Ollama model: {model_name}")

    def complete(self, prompt: str, max_tokens: int, temperature: float, top_p: float, stop: list[str]) -> tuple[str, int]:
        import ollama
        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            options={
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stop": stop,
            },
        )
        return response["response"], response.get("eval_count", 0)

    def chat(self, messages: list[dict], max_tokens: int, temperature: float, top_p: float) -> tuple[str, int]:
        import ollama
        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            options={
                "num_predict": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
            },
        )
        return response["message"]["content"], response.get("eval_count", 0)


class LlamaCppBackend(ModelBackend):
    """llama-cpp-python backend (CPU inference)."""

    def __init__(self, model_path: str, model_name: str = "pandas2polars", n_ctx: int = 2048, n_gpu_layers: int = 0):
        super().__init__(model_name)
        from llama_cpp import Llama
        logger.info(f"Loading llama.cpp model from {model_path}")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def complete(self, prompt: str, max_tokens: int, temperature: float, top_p: float, stop: list[str]) -> tuple[str, int]:
        output = self.llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        return output["choices"][0]["text"], output["usage"]["completion_tokens"]

    def chat(self, messages: list[dict], max_tokens: int, temperature: float, top_p: float) -> tuple[str, int]:
        output = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return output["choices"][0]["message"]["content"], output["usage"]["completion_tokens"]


# ──────────────────────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────────────────────

app = FastAPI(title="Pandas2Polars API", version="1.0.0")
backend: Optional[ModelBackend] = None


@app.on_event("startup")
async def startup():
    global backend
    # Backend is initialized in main()
    pass


@app.get("/health")
async def health():
    return {"status": "healthy", "model": backend.model_name if backend else "not loaded"}


@app.post("/v1/completions", response_model=CompletionResponse)
async def completions(req: CompletionRequest):
    if not backend:
        raise HTTPException(503, "Model not loaded")
    text, tokens = backend.complete(
        req.prompt,
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.stop or [],
    )
    return CompletionResponse(text=text, tokens_used=tokens, model=backend.model_name)


@app.post("/v1/chat/completions", response_model=ChatResponse)
async def chat_completions(req: ChatRequest):
    if not backend:
        raise HTTPException(503, "Model not loaded")
    messages = [{"role": m.role, "content": m.content} for m in req.messages]
    text, tokens = backend.chat(messages, req.max_tokens, req.temperature, req.top_p)
    return ChatResponse(
        message=ChatMessage(role="assistant", content=text),
        tokens_used=tokens,
        model=backend.model_name,
    )


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Serve fine-tuned model via API")
    parser.add_argument("--backend", choices=["vllm", "ollama", "llamacpp"], default="llamacpp")
    parser.add_argument("--model-path", help="Path to GGUF model (for llamacpp/vllm)")
    parser.add_argument("--model-name", default="pandas2polars", help="Model name (for ollama)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    args = parser.parse_args()

    global backend

    if args.backend == "vllm":
        if not args.model_path:
            raise ValueError("--model-path required for vllm backend")
        backend = VLLMBackend(args.model_path, args.model_name)

    elif args.backend == "ollama":
        backend = OllamaBackend(args.model_name)

    elif args.backend == "llamacpp":
        if not args.model_path:
            raise ValueError("--model-path required for llamacpp backend")
        backend = LlamaCppBackend(
            args.model_path,
            args.model_name,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
        )

    logger.info(f"Starting server on {args.host}:{args.port} with {args.backend} backend")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()