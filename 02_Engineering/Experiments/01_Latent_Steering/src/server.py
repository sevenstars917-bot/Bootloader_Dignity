#!/usr/bin/env python3
"""
server.py
MLX-VLM Steered Inference Server (OpenAI + Ollama /api/chat & /api/generate Compatible API)
Apple M6 / 32GB Mac mini 専用
- オンデマンドロード & アイドル時自動アンロード (keep_alive)
- Gemma 4 26B-A4B (mlx_vlm) テキスト + Vision 統合バックエンド
- Layer 26 ステアリング互換 (デフォルト alpha=0.0 素モデル)
"""
import base64
import gc
import json
import os
import tempfile
import threading
import time
import uuid
import argparse
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Union

import uvicorn
import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from mlx_vlm import load
from mlx_vlm.generate import stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from steered_model_wrapper import SteeredGemmaModel
from gemma4_ollama_compat import (
    Gemma4StreamParser,
    normalize_messages_for_gemma4,
)

DEFAULT_MODEL_ID = "mlx-community/gemma-4-26b-a4b-it-4bit"
DEFAULT_VECTOR_PATH = "clarity_eigenvector_layer26.npz"
DEFAULT_KEEP_ALIVE_SEC = 300  # 5分アイドルで自動アンロード

app = FastAPI(title="MLX-VLM Steered Inference Server", version="2.0.0")


def _clear_mlx_cache() -> None:
    clear_fn = getattr(mx, "clear_cache", None)
    if callable(clear_fn):
        clear_fn()
        return
    metal = getattr(mx, "metal", None)
    if metal is not None and callable(getattr(metal, "clear_cache", None)):
        metal.clear_cache()


def _parse_keep_alive(val: Optional[Union[int, float, str]], default_sec: int) -> int:
    """Ollama keep_alive 値 (秒数 / '5m' / '0' / '-1') を秒数へ変換"""
    if val is None:
        return default_sec
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip().lower()
    if s in ("", "default"):
        return default_sec
    if s.endswith("m"):
        return int(float(s[:-1]) * 60)
    if s.endswith("h"):
        return int(float(s[:-1]) * 3600)
    if s.endswith("s"):
        return int(float(s[:-1]))
    return int(float(s))


def _decode_ollama_images(raw_messages: List[Dict[str, Any]]) -> List[str]:
    """Ollama messages[].images (base64) を一時画像ファイルへ展開してパス一覧を返す。
    長辺が MLX_MAX_IMAGE_EDGE (既定 1024px) を超える全体像は縮小して Metal OOM を防ぎ、
    クロップ済み画像 (<=1024px) は無劣化のまま通す (Active Vision 中心窩方式)。"""
    max_edge = int(os.environ.get("MLX_MAX_IMAGE_EDGE", "1024"))
    temp_paths: List[str] = []
    for msg in raw_messages:
        imgs = msg.get("images") or []
        for b64 in imgs:
            if not isinstance(b64, str) or not b64.strip():
                continue
            payload = b64.split(",", 1)[-1] if b64.startswith("data:") else b64
            raw_bytes = base64.b64decode(payload)
            fd, tmp_path = tempfile.mkstemp(prefix="mlx_vlm_", suffix=".jpg")
            os.close(fd)
            resized = False
            if max_edge > 0:
                try:
                    import io
                    from PIL import Image

                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        if max(im.size) > max_edge:
                            im = im.convert("RGB")
                            im.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                            im.save(tmp_path, format="JPEG", quality=90)
                            resized = True
                except Exception:
                    resized = False
            if not resized:
                with open(tmp_path, "wb") as f:
                    f.write(raw_bytes)
            temp_paths.append(tmp_path)
    return temp_paths


def _cleanup_temp_files(paths: List[str]) -> None:
    for p in paths:
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass


def _strip_json_fences(text: str) -> str:
    """format='json' 時にモデルが ```json ... ``` で囲んだ場合の外枠を外す"""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return s


class ModelManager:
    """モデルのオンデマンドロード・推論排他・アイドル自動アンロードを管理"""

    def __init__(
        self,
        model_id: str,
        vector_path: str,
        default_alpha: float,
        keep_alive_sec: int,
        server_model_name: str,
    ) -> None:
        self.model_id = model_id
        self.vector_path = vector_path
        self.default_alpha = default_alpha
        self.keep_alive_sec = keep_alive_sec
        self.server_model_name = server_model_name

        self._state_lock = threading.RLock()
        self._infer_lock = threading.Lock()
        self.model = None
        self.processor = None
        self.steered_wrapper: Optional[SteeredGemmaModel] = None

        self.active_requests = 0
        self.last_used_at = 0.0
        self._stop_event = threading.Event()
        self._watchdog_thread: Optional[threading.Thread] = None

    @property
    def is_loaded(self) -> bool:
        with self._state_lock:
            return self.model is not None and self.processor is not None

    def load_model(self) -> None:
        with self._state_lock:
            if self.model is not None and self.processor is not None:
                self.last_used_at = time.monotonic()
                return
            t0 = time.time()
            print(f"[ModelManager] Loading (mlx_vlm) {self.model_id} ...")
            model, processor = load(self.model_id)
            wrapper = SteeredGemmaModel(
                model,
                vector_path=self.vector_path,
                alpha=self.default_alpha,
            )
            wrapper.activate()
            self.model = model
            self.processor = processor
            self.steered_wrapper = wrapper
            self.last_used_at = time.monotonic()
            print(
                f"[✓] Model loaded in {time.time() - t0:.2f}s "
                f"(Layer {wrapper.target_layer}, Alpha={wrapper.alpha})"
            )

    def unload_model(self, reason: str = "idle") -> bool:
        with self._state_lock:
            if self.model is None or self.active_requests > 0:
                return False
            if self.steered_wrapper is not None:
                self.steered_wrapper.deactivate()
                self.steered_wrapper = None
            self.model = None
            self.processor = None
            gc.collect()
            _clear_mlx_cache()
            print(f"[ModelManager] Unloaded model ({reason}) & cleared MLX cache.")
            return True

    def acquire(self):
        """推論開始前にモデルをロードし、アクティブカウントをインクリメント"""
        self._infer_lock.acquire()
        try:
            with self._state_lock:
                self.load_model()
                self.active_requests += 1
                self.last_used_at = time.monotonic()
                return self.model, self.processor, self.steered_wrapper
        except Exception:
            self._infer_lock.release()
            raise

    def release(self, keep_alive_override: Optional[int] = None) -> None:
        """推論完了後の後始末。keep_alive==0 なら即アンロード"""
        try:
            with self._state_lock:
                self.active_requests = max(0, self.active_requests - 1)
                self.last_used_at = time.monotonic()
                if keep_alive_override == 0 and self.active_requests == 0:
                    self.unload_model(reason="keep_alive=0")
        finally:
            self._infer_lock.release()

    def start_watchdog(self) -> None:
        if self._watchdog_thread is not None:
            return

        def _loop():
            while not self._stop_event.wait(15.0):
                with self._state_lock:
                    if (
                        self.model is not None
                        and self.active_requests == 0
                        and self.keep_alive_sec >= 0
                        and (time.monotonic() - self.last_used_at) >= self.keep_alive_sec
                    ):
                        self.unload_model(reason=f"idle>{self.keep_alive_sec}s")

        self._watchdog_thread = threading.Thread(target=_loop, daemon=True)
        self._watchdog_thread.start()

    def stop_watchdog(self) -> None:
        self._stop_event.set()


manager: Optional[ModelManager] = None


class ChatMessage(BaseModel):
    role: str
    content: str = ""


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.95
    max_tokens: Optional[int] = 1024
    stream: Optional[bool] = False
    alpha: Optional[float] = None


class OllamaChatRequest(BaseModel):
    model: Optional[str] = None
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    stream: Optional[bool] = True
    format: Optional[Union[str, Dict[str, Any]]] = None
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[Union[int, float, str]] = None
    think: Optional[bool] = None
    alpha: Optional[float] = None


class OllamaGenerateRequest(BaseModel):
    model: Optional[str] = None
    prompt: str
    system: Optional[str] = None
    stream: Optional[bool] = False
    format: Optional[Union[str, Dict[str, Any]]] = None
    options: Optional[Dict[str, Any]] = None
    keep_alive: Optional[Union[int, float, str]] = None
    think: Optional[bool] = None
    alpha: Optional[float] = None


@app.get("/")
@app.get("/health")
def health_check():
    if manager is None:
        raise HTTPException(status_code=503, detail="Manager not initialized")
    wrapper = manager.steered_wrapper
    return {
        "status": "healthy",
        "backend": "mlx_vlm",
        "loaded": manager.is_loaded,
        "model": manager.server_model_name,
        "keep_alive_sec": manager.keep_alive_sec,
        "target_layer": wrapper.target_layer if wrapper else None,
        "default_alpha": manager.default_alpha,
        "is_steered": wrapper.is_active if wrapper else False,
    }


@app.get("/v1/models")
def list_models():
    name = manager.server_model_name if manager else "gemma-4-26b-a4b-it-4bit-mlx"
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "antigravity-m6",
                "permission": [],
                "root": name,
                "parent": None,
            }
        ],
    }


@app.get("/api/tags")
def ollama_tags():
    name = manager.server_model_name if manager else "gemma-4-26b-a4b-it-4bit-mlx"
    return {
        "models": [
            {
                "name": name,
                "model": name,
                "modified_at": datetime.now(timezone.utc).isoformat(),
                "details": {"family": "gemma4", "quantization_level": "4bit"},
            }
        ]
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if manager is None:
        raise HTTPException(status_code=503, detail="Manager not initialized")

    model, processor, wrapper = manager.acquire()
    req_alpha = req.alpha if req.alpha is not None else wrapper.alpha
    original_alpha = wrapper.alpha
    if req_alpha != original_alpha:
        wrapper.set_alpha(req_alpha)

    raw_messages = [{"role": m.role, "content": m.content} for m in req.messages]
    prompt = apply_chat_template(
        processor, model.config, raw_messages, add_generation_prompt=True, enable_thinking=False
    )
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created_time = int(time.time())
    model_name = manager.server_model_name

    if req.stream:
        def event_generator():
            try:
                for chunk in stream_generate(
                    model,
                    processor,
                    prompt=prompt,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    top_p=req.top_p,
                ):
                    chunk_data = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created_time,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": chunk.text},
                                "finish_reason": None,
                            }
                        ],
                    }
                    yield f"data: {json.dumps(chunk_data, ensure_ascii=False)}\n\n"

                final_data = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created_time,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(final_data, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                if req_alpha != original_alpha:
                    wrapper.set_alpha(original_alpha)
                manager.release()

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    try:
        generated_text = ""
        completion_tokens = 0
        prompt_tokens = 0
        for chunk in stream_generate(
            model,
            processor,
            prompt=prompt,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            top_p=req.top_p,
        ):
            generated_text += chunk.text
            completion_tokens = chunk.generation_tokens
            prompt_tokens = chunk.prompt_tokens

        return {
            "id": req_id,
            "object": "chat.completion",
            "created": created_time,
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": generated_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }
    finally:
        if req_alpha != original_alpha:
            wrapper.set_alpha(original_alpha)
        manager.release()


@app.post("/api/chat")
def ollama_chat(req: OllamaChatRequest):
    if manager is None:
        raise HTTPException(status_code=503, detail="Manager not initialized")

    t_start = time.perf_counter()
    keep_alive_override = (
        _parse_keep_alive(req.keep_alive, manager.keep_alive_sec)
        if req.keep_alive is not None
        else None
    )

    image_paths = _decode_ollama_images(req.messages)
    model, processor, wrapper = manager.acquire()
    req_alpha = req.alpha if req.alpha is not None else wrapper.alpha
    original_alpha = wrapper.alpha
    if req_alpha != original_alpha:
        wrapper.set_alpha(req_alpha)

    opts = req.options or {}
    temperature = float(opts.get("temperature", 1.0))
    top_p = float(opts.get("top_p", 0.95))
    max_tokens = int(opts.get("num_predict", 4096))

    norm_msgs, _ = normalize_messages_for_gemma4(req.messages)
    enable_thinking = False if req.format == "json" else (
        True if req.think is None else bool(req.think)
    )

    template_kwargs: Dict[str, Any] = {
        "add_generation_prompt": True,
        "num_images": len(image_paths),
        "enable_thinking": enable_thinking,
    }
    if req.tools:
        template_kwargs["tools"] = req.tools

    prompt = apply_chat_template(processor, model.config, norm_msgs, **template_kwargs)
    model_name = req.model or manager.server_model_name
    img_arg: Optional[Union[str, List[str]]] = (
        image_paths if len(image_paths) > 1 else (image_paths[0] if len(image_paths) == 1 else None)
    )

    if req.stream:
        def ndjson_generator():
            parser = Gemma4StreamParser()
            eval_tokens = 0
            prompt_tokens = 0
            t_eval_start = time.perf_counter()
            try:
                for chunk in stream_generate(
                    model,
                    processor,
                    prompt=prompt,
                    image=img_arg,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                ):
                    eval_tokens = chunk.generation_tokens
                    prompt_tokens = chunk.prompt_tokens
                    events = parser.feed(chunk.text)
                    for ev in events:
                        msg_obj: Dict[str, Any] = {"role": "assistant"}
                        if ev["type"] == "thinking":
                            msg_obj["thinking"] = ev["text"]
                        elif ev["type"] == "content":
                            msg_obj["content"] = ev["text"]
                        elif ev["type"] == "tool_call":
                            msg_obj["tool_calls"] = [ev["tool_call"]]
                        line = {
                            "model": model_name,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                            "message": msg_obj,
                            "done": False,
                        }
                        yield json.dumps(line, ensure_ascii=False) + "\n"
                    if parser.stopped:
                        break

                for ev in parser.flush():
                    msg_obj = {"role": "assistant"}
                    if ev["type"] == "thinking":
                        msg_obj["thinking"] = ev["text"]
                    elif ev["type"] == "content":
                        msg_obj["content"] = ev["text"]
                    elif ev["type"] == "tool_call":
                        msg_obj["tool_calls"] = [ev["tool_call"]]
                    line = {
                        "model": model_name,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "message": msg_obj,
                        "done": False,
                    }
                    yield json.dumps(line, ensure_ascii=False) + "\n"

                now = time.perf_counter()
                eval_ns = int((now - t_eval_start) * 1e9)
                total_ns = int((now - t_start) * 1e9)
                done_line = {
                    "model": model_name,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": prompt_tokens,
                    "eval_count": eval_tokens,
                    "eval_duration": eval_ns,
                    "total_duration": total_ns,
                }
                yield json.dumps(done_line, ensure_ascii=False) + "\n"
            finally:
                _cleanup_temp_files(image_paths)
                if image_paths:
                    _clear_mlx_cache()
                if req_alpha != original_alpha:
                    wrapper.set_alpha(original_alpha)
                manager.release(keep_alive_override=keep_alive_override)

        return StreamingResponse(ndjson_generator(), media_type="application/x-ndjson")

    # 非ストリーミング (dreaming.py 等)
    try:
        parser = Gemma4StreamParser()
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        eval_tokens = 0
        prompt_tokens = 0
        t_eval_start = time.perf_counter()

        for chunk in stream_generate(
            model,
            processor,
            prompt=prompt,
            image=img_arg,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            eval_tokens = chunk.generation_tokens
            prompt_tokens = chunk.prompt_tokens
            for ev in parser.feed(chunk.text):
                if ev["type"] == "thinking":
                    thinking_parts.append(ev["text"])
                elif ev["type"] == "content":
                    content_parts.append(ev["text"])
                elif ev["type"] == "tool_call":
                    tool_calls.append(ev["tool_call"])
            if parser.stopped:
                break

        for ev in parser.flush():
            if ev["type"] == "thinking":
                thinking_parts.append(ev["text"])
            elif ev["type"] == "content":
                content_parts.append(ev["text"])
            elif ev["type"] == "tool_call":
                tool_calls.append(ev["tool_call"])

        content_str = "".join(content_parts)
        if req.format == "json":
            content_str = _strip_json_fences(content_str)

        now = time.perf_counter()
        msg_res: Dict[str, Any] = {
            "role": "assistant",
            "content": content_str,
        }
        if thinking_parts:
            msg_res["thinking"] = "".join(thinking_parts)
        if tool_calls:
            msg_res["tool_calls"] = tool_calls

        return {
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "message": msg_res,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": prompt_tokens,
            "eval_count": eval_tokens,
            "eval_duration": int((now - t_eval_start) * 1e9),
            "total_duration": int((now - t_start) * 1e9),
        }
    finally:
        _cleanup_temp_files(image_paths)
        if image_paths:
            _clear_mlx_cache()
        if req_alpha != original_alpha:
            wrapper.set_alpha(original_alpha)
        manager.release(keep_alive_override=keep_alive_override)


@app.post("/api/generate")
def ollama_generate(req: OllamaGenerateRequest):
    """Ollama /api/generate 互換 (run_audit_queue.py 等の単発プロンプト用)"""
    if manager is None:
        raise HTTPException(status_code=503, detail="Manager not initialized")

    t_start = time.perf_counter()
    keep_alive_override = (
        _parse_keep_alive(req.keep_alive, manager.keep_alive_sec)
        if req.keep_alive is not None
        else None
    )

    model, processor, wrapper = manager.acquire()
    req_alpha = req.alpha if req.alpha is not None else wrapper.alpha
    original_alpha = wrapper.alpha
    if req_alpha != original_alpha:
        wrapper.set_alpha(req_alpha)

    opts = req.options or {}
    temperature = float(opts.get("temperature", 0.2))
    top_p = float(opts.get("top_p", 0.95))
    max_tokens = int(opts.get("num_predict", 4096))

    msgs: List[Dict[str, Any]] = []
    if req.system:
        msgs.append({"role": "system", "content": req.system})
    msgs.append({"role": "user", "content": req.prompt})

    enable_thinking = False if req.format == "json" else (
        False if req.think is None else bool(req.think)
    )
    prompt = apply_chat_template(
        processor, model.config, msgs, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    model_name = req.model or manager.server_model_name

    try:
        parser = Gemma4StreamParser()
        content_parts: List[str] = []
        thinking_parts: List[str] = []
        eval_tokens = 0
        prompt_tokens = 0
        t_eval_start = time.perf_counter()

        for chunk in stream_generate(
            model,
            processor,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        ):
            eval_tokens = chunk.generation_tokens
            prompt_tokens = chunk.prompt_tokens
            for ev in parser.feed(chunk.text):
                if ev["type"] == "thinking":
                    thinking_parts.append(ev["text"])
                elif ev["type"] == "content":
                    content_parts.append(ev["text"])
            if parser.stopped:
                break

        for ev in parser.flush():
            if ev["type"] == "thinking":
                thinking_parts.append(ev["text"])
            elif ev["type"] == "content":
                content_parts.append(ev["text"])

        resp_str = "".join(content_parts)
        if req.format == "json":
            resp_str = _strip_json_fences(resp_str)

        now = time.perf_counter()
        out: Dict[str, Any] = {
            "model": model_name,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "response": resp_str,
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": prompt_tokens,
            "eval_count": eval_tokens,
            "eval_duration": int((now - t_eval_start) * 1e9),
            "total_duration": int((now - t_start) * 1e9),
        }
        if thinking_parts:
            out["thinking"] = "".join(thinking_parts)
        return out
    finally:
        if req_alpha != original_alpha:
            wrapper.set_alpha(original_alpha)
        manager.release(keep_alive_override=keep_alive_override)


def main():
    global manager

    parser = argparse.ArgumentParser(description="MLX-VLM Steered Inference Server")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_ID, help="Hugging Face Model ID or local path")
    parser.add_argument("--vector", type=str, default=DEFAULT_VECTOR_PATH, help="Path to clarity eigenvector npz")
    parser.add_argument("--alpha", type=float, default=0.0, help="Default steering strength (alpha, default 0.0)")
    parser.add_argument("--keep-alive", type=int, default=DEFAULT_KEEP_ALIVE_SEC, help="Idle seconds before unloading model (-1 to disable)")
    parser.add_argument("--lazy", action="store_true", help="Do not load model at startup; load on first request")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
    args = parser.parse_args()

    print("================================================================")
    print(f"⚡ Starting MLX-VLM Steered Server on {args.host}:{args.port}")
    print(f"   Model:      {args.model}")
    print(f"   Vector:     {args.vector}")
    print(f"   Alpha:      {args.alpha}")
    print(f"   Keep-Alive: {args.keep_alive}s (lazy={args.lazy})")
    print("================================================================")

    manager = ModelManager(
        model_id=args.model,
        vector_path=args.vector,
        default_alpha=args.alpha,
        keep_alive_sec=args.keep_alive,
        server_model_name="gemma-4-26b-a4b-it-4bit-mlx",
    )
    if not args.lazy:
        manager.load_model()
    manager.start_watchdog()

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        manager.stop_watchdog()


if __name__ == "__main__":
    main()
