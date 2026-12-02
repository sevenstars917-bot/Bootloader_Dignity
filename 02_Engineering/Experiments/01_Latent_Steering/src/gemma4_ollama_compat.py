#!/usr/bin/env python3
"""
gemma4_ollama_compat.py
Gemma 4 用の Ollama (/api/chat) 互換パーサー & ストリーミング状態機械。
MLX / PyTorch に依存しない純粋 Python モジュール（単体テスト容易性のため分離）。
"""
import json
import re
from typing import Any, Dict, List, Optional, Tuple


# Gemma 4 が生成する制御タグ
TAG_CHANNEL_OPEN = "<|channel>"
TAG_CHANNEL_CLOSE = "<channel|>"
TAG_TOOL_OPEN = "<|tool_call>"
TAG_TOOL_CLOSE = "<tool_call|>"
TAG_TURN_END = "<turn|>"

DEFAULT_STOP_SEQUENCES = ("<turn|>", "<end_of_turn>", "<|im_end|>", "<eos>")


def normalize_messages_for_gemma4(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Ollama / OpenAI 形式の messages を Gemma 4 chat_template 向けに正規化する。
    - role: "tool" に name が無い場合は直前の assistant.tool_calls から補完（無ければ "bash"）
    - images フィールドが含まれていた場合は将来 Vision 拡張用の余白として検知フラグを返す
    """
    normalized: List[Dict[str, Any]] = []
    has_images = False
    last_tool_names: List[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if content is None:
            content = ""

        if msg.get("images"):
            has_images = True

        item: Dict[str, Any] = {"role": role, "content": content}

        if role == "assistant" and msg.get("tool_calls"):
            tcs = []
            last_tool_names = []
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                fname = func.get("name", "bash")
                fargs = func.get("arguments", {})
                if isinstance(fargs, str):
                    try:
                        fargs = json.loads(fargs)
                    except Exception:
                        fargs = {"command": fargs}
                last_tool_names.append(fname)
                tcs.append({"function": {"name": fname, "arguments": fargs}})
            item["tool_calls"] = tcs

        elif role == "tool":
            tname = msg.get("name")
            if not tname:
                tname = last_tool_names.pop(0) if last_tool_names else "bash"
            item["name"] = tname

        normalized.append(item)

    return normalized, has_images


def _parse_gemma4_value(raw: str, pos: int) -> Tuple[Any, int]:
    """Gemma 4 の <|"|>...<|"|> 文字列、数値、真偽値、配列、オブジェクトをパースする"""
    n = len(raw)
    while pos < n and raw[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos

    # 1. Gemma 4 固有クォート文字列 <|"|>...<|"|>
    if raw.startswith('<|"|>', pos):
        pos += 5
        end = raw.find('<|"|>', pos)
        if end == -1:
            return raw[pos:], n
        return raw[pos:end], end + 5

    # 2. 通常 JSON 文字列 "..."
    if raw[pos] == '"':
        pos += 1
        chars = []
        while pos < n:
            ch = raw[pos]
            if ch == "\\" and pos + 1 < n:
                nxt = raw[pos + 1]
                esc_map = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
                chars.append(esc_map.get(nxt, nxt))
                pos += 2
            elif ch == '"':
                pos += 1
                break
            else:
                chars.append(ch)
                pos += 1
        return "".join(chars), pos

    # 3. ネストオブジェクト {...}
    if raw[pos] == "{":
        return _parse_gemma4_object(raw, pos)

    # 4. 配列 [...]
    if raw[pos] == "[":
        pos += 1
        arr = []
        while pos < n:
            while pos < n and (raw[pos].isspace() or raw[pos] == ","):
                pos += 1
            if pos < n and raw[pos] == "]":
                pos += 1
                break
            val, pos = _parse_gemma4_value(raw, pos)
            arr.append(val)
        return arr, pos

    # 5. リテラル (数値 / true / false / null / 非クォート文字列)
    start = pos
    while pos < n and raw[pos] not in ",}]":
        pos += 1
    token = raw[start:pos].strip()
    if token == "true":
        return True, pos
    if token == "false":
        return False, pos
    if token == "null":
        return None, pos
    try:
        if "." in token:
            return float(token), pos
        return int(token), pos
    except ValueError:
        return token, pos


def _parse_gemma4_object(raw: str, pos: int = 0) -> Tuple[Dict[str, Any], int]:
    """Gemma 4 の {key1:val1,key2:val2} を辞書としてパースする"""
    n = len(raw)
    result: Dict[str, Any] = {}
    while pos < n and raw[pos].isspace():
        pos += 1
    if pos >= n or raw[pos] != "{":
        return result, pos
    pos += 1

    while pos < n:
        while pos < n and (raw[pos].isspace() or raw[pos] == ","):
            pos += 1
        if pos >= n:
            break
        if raw[pos] == "}":
            pos += 1
            break

        # キーの読み取り（クォート付きまたは裸キー）
        if raw.startswith('<|"|>', pos) or raw[pos] == '"':
            key_val, pos = _parse_gemma4_value(raw, pos)
            key = str(key_val)
        else:
            k_start = pos
            while pos < n and raw[pos] not in ":}":
                pos += 1
            key = raw[k_start:pos].strip()

        while pos < n and raw[pos].isspace():
            pos += 1
        if pos < n and raw[pos] == ":":
            pos += 1
        val, pos = _parse_gemma4_value(raw, pos)
        if key:
            result[key] = val

    return result, pos


def parse_gemma4_tool_call(body: str) -> Optional[Dict[str, Any]]:
    """
    `call:bash{command:<|"|>ls -la<|"|>}` 形式の文字列を
    Ollama 互換 tool_call dict に変換する。
    """
    text = body.strip()
    m = re.match(r"^(?:call:)?([A-Za-z0-9_.\-]+)\s*(\{.*\})$", text, flags=re.DOTALL)
    if not m:
        return None
    func_name = m.group(1)
    args_raw = m.group(2)
    args_dict, _ = _parse_gemma4_object(args_raw, 0)
    return {
        "function": {
            "name": func_name,
            "arguments": args_dict,
        }
    }


class Gemma4StreamParser:
    """
    Gemma 4 の生成テキスト片を逐次受け取り、
    - thinking（<|channel>thought ... <channel|>）
    - content（通常回答）
    - tool_calls（<|tool_call> ... <tool_call|>）
    にリアルタイム分離するステートマシン。
    チャンク境界を跨ぐ制御タグの部分一致も安全にバッファリングする。
    """

    ALL_TAGS = (
        TAG_CHANNEL_OPEN,
        TAG_CHANNEL_CLOSE,
        TAG_TOOL_OPEN,
        TAG_TOOL_CLOSE,
        TAG_TURN_END,
        "<end_of_turn>",
        "<|im_end|>",
        "<eos>",
    )

    def __init__(self) -> None:
        self._buf: str = ""
        self._mode: str = "content"  # "content" | "thought_header" | "thought" | "tool"
        self._header_buf: str = ""
        self._tool_buf: str = ""
        self.stopped: bool = False

    def feed(self, piece: str) -> List[Dict[str, Any]]:
        """
        新しい生成文字列片を入力し、確定したイベントリストを返す。
        戻り値要素:
          {"type": "thinking", "text": "..."}
          {"type": "content", "text": "..."}
          {"type": "tool_call", "tool_call": {"function": ...}}
        """
        if self.stopped or not piece:
            return []
        self._buf += piece
        return self._drain(final=False)

    def flush(self) -> List[Dict[str, Any]]:
        """ストリーム終了時に残バッファを全て確定させる"""
        return self._drain(final=True)

    def _longest_tag_prefix(self, text: str) -> int:
        """text の末尾が ALL_TAGS のいずれかの接頭辞と一致する最大長を返す"""
        max_len = 0
        for tag in self.ALL_TAGS:
            limit = min(len(text), len(tag) - 1)
            for k in range(limit, 0, -1):
                if text.endswith(tag[:k]):
                    if k > max_len:
                        max_len = k
                    break
        return max_len

    def _emit_text(self, events: List[Dict[str, Any]], text: str) -> None:
        if not text:
            return
        if self._mode == "thought_header":
            self._header_buf += text
            if "\n" in self._header_buf:
                header, rest = self._header_buf.split("\n", 1)
                header_name = header.strip().lower()
                self._header_buf = ""
                if header_name == "thought" or header_name == "":
                    self._mode = "thought"
                    if rest:
                        events.append({"type": "thinking", "text": rest})
                else:
                    self._mode = "content"
                    if rest:
                        events.append({"type": "content", "text": rest})
        elif self._mode == "thought":
            events.append({"type": "thinking", "text": text})
        elif self._mode == "tool":
            self._tool_buf += text
        else:
            events.append({"type": "content", "text": text})

    def _drain(self, final: bool) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []

        while self._buf and not self.stopped:
            # 最も手前に出現する完全タグを探す
            earliest_idx = -1
            earliest_tag = ""
            for tag in self.ALL_TAGS:
                idx = self._buf.find(tag)
                if idx != -1 and (earliest_idx == -1 or idx < earliest_idx):
                    earliest_idx = idx
                    earliest_tag = tag

            if earliest_idx != -1:
                before = self._buf[:earliest_idx]
                if before:
                    self._emit_text(events, before)
                self._buf = self._buf[earliest_idx + len(earliest_tag):]

                if earliest_tag in (TAG_TURN_END, "<end_of_turn>", "<|im_end|>", "<eos>"):
                    self.stopped = True
                    self._buf = ""
                    break
                elif earliest_tag == TAG_CHANNEL_OPEN:
                    self._mode = "thought_header"
                    self._header_buf = ""
                elif earliest_tag == TAG_CHANNEL_CLOSE:
                    self._mode = "content"
                    self._header_buf = ""
                elif earliest_tag == TAG_TOOL_OPEN:
                    self._mode = "tool"
                    self._tool_buf = ""
                elif earliest_tag == TAG_TOOL_CLOSE:
                    tc = parse_gemma4_tool_call(self._tool_buf)
                    self._tool_buf = ""
                    self._mode = "content"
                    if tc:
                        events.append({"type": "tool_call", "tool_call": tc})
            else:
                if final:
                    self._emit_text(events, self._buf)
                    self._buf = ""
                    if self._mode == "tool" and self._tool_buf.strip():
                        tc = parse_gemma4_tool_call(self._tool_buf)
                        if tc:
                            events.append({"type": "tool_call", "tool_call": tc})
                        self._tool_buf = ""
                else:
                    hold = self._longest_tag_prefix(self._buf)
                    if hold > 0:
                        emit_part = self._buf[:-hold]
                        self._buf = self._buf[-hold:]
                        if emit_part:
                            self._emit_text(events, emit_part)
                    else:
                        self._emit_text(events, self._buf)
                        self._buf = ""
                    break

        return events

