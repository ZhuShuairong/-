from dotenv import load_dotenv
load_dotenv()

import os
import re
import time
import uuid
import json
import html
import traceback
from typing import Any, Dict, List, Optional

import requests
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------

UPSTREAM_BASE_URL = "https://chat.genai.um.edu.mo"
UPSTREAM_MESSAGES_ENDPOINT = f"{UPSTREAM_BASE_URL}/api/v1/messages"

UPSTREAM_MODEL = "Qwen/Qwen3.6-35B-A3B"

LOCAL_MODEL_ID = "qwen3.6-35b-a3b"
LOCAL_MODEL_ID_FULL = "Qwen/Qwen3.6-35B-A3B"

GENAI_BEARER_TOKEN = os.environ.get("GENAI_BEARER_TOKEN", "").strip()
GENAI_COOKIE = os.environ.get("GENAI_COOKIE", "").strip()

# Optional local auth. If unset, any local API key is accepted.
LOCAL_OPENAI_API_KEY = os.environ.get("LOCAL_OPENAI_API_KEY", "").strip()

DEBUG_PROXY = os.environ.get("DEBUG_PROXY", "false").lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Safer default: do not convert random undeclared tool names.
ALLOW_UNDECLARED_TOOL_CALLS = os.environ.get(
    "ALLOW_UNDECLARED_TOOL_CALLS",
    "false",
).lower() in {"1", "true", "yes", "on"}

# Prevent infinite repeated tool calls after a tool result has already arrived.
# This is important for VS Code workspace tools.
ALLOW_TOOL_CALL_AFTER_TOOL_RESULT = os.environ.get(
    "ALLOW_TOOL_CALL_AFTER_TOOL_RESULT",
    "false",
).lower() in {"1", "true", "yes", "on"}


# ----------------------------------------------------------------------
# APP
# ----------------------------------------------------------------------

app = FastAPI(title="UM GenAI OpenAI-Compatible Proxy")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------------------------------------------------
# BASIC HELPERS
# ----------------------------------------------------------------------

def debug(*args: Any) -> None:
    if DEBUG_PROXY:
        print("[proxy-debug]", *args)


def now_ts() -> int:
    return int(time.time())


def validate_header_value(name: str, value: str) -> None:
    if not value:
        return

    if "…" in value:
        raise ValueError(
            f"{name} contains Unicode ellipsis '…'. "
            "Copy the full raw value, not the shortened preview."
        )

    value.encode("latin-1")


def upstream_headers() -> Dict[str, str]:
    if not GENAI_BEARER_TOKEN:
        raise RuntimeError("Missing GENAI_BEARER_TOKEN environment variable.")

    validate_header_value("GENAI_BEARER_TOKEN", GENAI_BEARER_TOKEN)
    validate_header_value("GENAI_COOKIE", GENAI_COOKIE)

    if GENAI_BEARER_TOKEN.lower().startswith("bearer "):
        auth_value = GENAI_BEARER_TOKEN
    else:
        auth_value = f"Bearer {GENAI_BEARER_TOKEN}"

    headers = {
        "Authorization": auth_value,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    if GENAI_COOKIE:
        headers["Cookie"] = GENAI_COOKIE

    return headers


def check_local_auth(request: Request) -> None:
    if not LOCAL_OPENAI_API_KEY:
        return

    auth = request.headers.get("authorization", "")
    expected = f"Bearer {LOCAL_OPENAI_API_KEY}"

    if auth != expected:
        raise HTTPException(status_code=401, detail="Invalid local API key")


def openai_error(
    message: str,
    status_code: int = 500,
    error_type: str = "proxy_error",
    extra: Optional[Dict[str, Any]] = None,
) -> JSONResponse:
    payload: Dict[str, Any] = {
        "error": {
            "message": message,
            "type": error_type,
            "param": None,
            "code": None,
        }
    }

    if extra:
        payload["error"]["extra"] = extra

    return JSONResponse(payload, status_code=status_code)


# ----------------------------------------------------------------------
# MESSAGE NORMALIZATION
# ----------------------------------------------------------------------

def normalize_content(content: Any) -> str:
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: List[str] = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])

        return "\n".join(parts)

    return str(content)


def stringify_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


def has_tool_result(messages: List[Dict[str, Any]]) -> bool:
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "tool":
            return True
    return False


def normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Converts OpenAI messages into the simpler role/content format accepted
    by the UM endpoint.

    Important behavior:
    - assistant messages that contain only tool_calls are skipped to avoid Qwen
      echoing "[Assistant requested tool calls]" back to the user.
    - role="tool" messages are converted into strong TOOL_RESULT blocks.
    """
    normalized: List[Dict[str, str]] = []

    for msg in messages or []:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role", "user")
        content = normalize_content(msg.get("content", ""))

        if role == "developer":
            role = "system"

        if role == "tool":
            tool_name = msg.get("name") or msg.get("tool_call_id") or "tool"

            content = (
                "TOOL_RESULT\n"
                f"tool_name: {tool_name}\n"
                "content:\n"
                f"{content}"
            )
            role = "user"

        elif role == "assistant" and msg.get("tool_calls"):
            # Critical fix:
            # Do NOT pass raw assistant tool_calls back to Qwen as normal text.
            # That caused outputs like:
            # [Assistant requested tool calls] ... </tool_call>
            if not content.strip():
                continue

            role = "assistant"

        if role not in {"system", "user", "assistant"}:
            role = "user"

        if not content.strip():
            continue

        normalized.append({"role": role, "content": content})

    if not normalized:
        normalized.append({"role": "user", "content": ""})

    return normalized


# ----------------------------------------------------------------------
# TOOL SCHEMA HELPERS
# ----------------------------------------------------------------------

def extract_tools(openai_body: Dict[str, Any]) -> List[Dict[str, Any]]:
    tools = openai_body.get("tools") or []

    if not isinstance(tools, list):
        return []

    cleaned: List[Dict[str, Any]] = []

    for tool in tools:
        if not isinstance(tool, dict):
            continue

        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = tool["function"]
            if isinstance(fn.get("name"), str):
                cleaned.append(tool)

    return cleaned


def get_tool_names(openai_body: Dict[str, Any]) -> List[str]:
    names: List[str] = []

    for tool in extract_tools(openai_body):
        fn = tool.get("function", {})
        name = fn.get("name")

        if isinstance(name, str) and name:
            names.append(name)

    return names


def tool_choice_is_none(openai_body: Dict[str, Any]) -> bool:
    return openai_body.get("tool_choice") == "none"


def tool_choice_forced_name(openai_body: Dict[str, Any]) -> Optional[str]:
    choice = openai_body.get("tool_choice")

    if not isinstance(choice, dict):
        return None

    fn = choice.get("function")

    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]

    return None


def build_tool_instruction(openai_body: Dict[str, Any]) -> Optional[str]:
    """
    Only inject a tool prompt if the client actually supplied tools
    or forced a specific tool.
    """
    if tool_choice_is_none(openai_body):
        return None

    tools = extract_tools(openai_body)
    forced_name = tool_choice_forced_name(openai_body)

    if not tools and not forced_name:
        return None

    tool_descriptions: List[Dict[str, Any]] = []

    for tool in tools:
        fn = tool["function"]

        tool_descriptions.append(
            {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters", {}),
            }
        )

    if forced_name and not any(t["name"] == forced_name for t in tool_descriptions):
        tool_descriptions.append(
            {
                "name": forced_name,
                "description": "Forced tool selected by client.",
                "parameters": {},
            }
        )

    return f"""
You are connected to an OpenAI-compatible tool-calling client.

Available tools are listed below as JSON:
{json.dumps(tool_descriptions, ensure_ascii=False, indent=2)}

If a tool is needed, output EXACTLY ONE tool call and NOTHING ELSE.

Preferred format:
<tool_call>
{{"name":"TOOL_NAME","arguments":{{"arg":"value"}}}}
</tool_call>

Alternative accepted format:
<tool_call>
<TOOL_NAME>
{{"arg":"value"}}
</TOOL_NAME>
</tool_call>

Rules:
- Do not use Markdown around the tool call.
- Do not explain before or after the tool call.
- Use only one available tool name.
- Arguments must be valid JSON.
- If a TOOL_RESULT is present in the conversation, use it to answer the user.
- After receiving a TOOL_RESULT, do not call another tool unless absolutely necessary.
- If no tool is needed, answer normally in plain text.
""".strip()


def inject_system_prompts(
    messages: List[Dict[str, str]],
    openai_body: Dict[str, Any],
) -> List[Dict[str, str]]:
    system_messages: List[Dict[str, str]] = []

    if has_tool_result(openai_body.get("messages", [])):
        system_messages.append(
            {
                "role": "system",
                "content": (
                    "A tool result is already available in the conversation. "
                    "Use the TOOL_RESULT content to answer the user's request. "
                    "Do not repeat raw tool calls. Do not output XML tool-call markup."
                ),
            }
        )

    tool_instruction = build_tool_instruction(openai_body)
    if tool_instruction:
        system_messages.append({"role": "system", "content": tool_instruction})

    return system_messages + messages


# ----------------------------------------------------------------------
# TOOL CALL PARSING
# ----------------------------------------------------------------------

def safe_json_loads(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except Exception:
        return None


def extract_json_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    return None


def extract_json_array(text: str) -> Optional[str]:
    start = text.find("[")
    if start < 0:
        return None

    depth = 0
    in_string = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]

    return None


def normalize_tool_arguments(args: Any) -> Dict[str, Any]:
    if args is None:
        return {}

    if isinstance(args, dict):
        return args

    if isinstance(args, str):
        parsed = safe_json_loads(args)
        if isinstance(parsed, dict):
            return parsed
        return {"input": args}

    return {"input": args}


def parse_openai_like_tool_list(value: Any) -> Optional[Dict[str, Any]]:
    """
    Handles leaked OpenAI-like structures such as:
    [{"id":"call_x","function":{"name":"semantic_search","arguments":{"query":"x"}}}]
    """
    if not isinstance(value, list) or not value:
        return None

    first = value[0]

    if not isinstance(first, dict):
        return None

    fn = first.get("function")

    if not isinstance(fn, dict):
        return None

    name = fn.get("name")
    args = fn.get("arguments", {})

    if not isinstance(name, str):
        return None

    return {"name": name, "arguments": normalize_tool_arguments(args)}


def parse_qwen_tool_call(
    text: str,
    allowed_tools: List[str],
    openai_body: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not text:
        return None

    if tool_choice_is_none(openai_body):
        return None

    # Important anti-loop fix.
    if has_tool_result(openai_body.get("messages", [])) and not ALLOW_TOOL_CALL_AFTER_TOOL_RESULT:
        return None

    forced = tool_choice_forced_name(openai_body)
    allowed = set(allowed_tools or [])

    def allowed_name(name: str) -> bool:
        if forced:
            return name == forced
        if allowed:
            return name in allowed
        return ALLOW_UNDECLARED_TOOL_CALLS

    # Case 0: leaked OpenAI-like tool-call JSON list.
    json_array = extract_json_array(text)
    if json_array:
        parsed_array = safe_json_loads(json_array)
        tool_call = parse_openai_like_tool_list(parsed_array)
        if tool_call and allowed_name(tool_call["name"]):
            return tool_call

    # Only continue if it resembles tool markup.
    if "<tool_call" not in text and "</tool_call>" not in text:
        return None

    outer = re.search(
        r"<tool_call[^>]*>(.*?)</tool_call>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    inner = outer.group(1).strip() if outer else text.strip()

    # Case 1: preferred JSON object:
    # {"name":"tool","arguments":{...}}
    json_obj = extract_json_object(inner)
    if json_obj:
        parsed = safe_json_loads(json_obj)

        if isinstance(parsed, dict):
            name = (
                parsed.get("name")
                or parsed.get("tool")
                or parsed.get("function")
                or parsed.get("function_name")
            )

            args = parsed.get("arguments", parsed.get("args", {}))

            if isinstance(name, dict):
                name = name.get("name")

            if isinstance(name, str) and allowed_name(name):
                return {"name": name, "arguments": normalize_tool_arguments(args)}

    # Case 2: XML-like:
    # <toolName>{"query":"x"}</toolName>
    xml_match = re.search(
        r"<([A-Za-z_][\w.\-]*)>\s*(.*?)\s*</\1>",
        inner,
        flags=re.DOTALL,
    )

    if xml_match:
        name = xml_match.group(1).strip()
        raw_args = xml_match.group(2).strip()

        if allowed_name(name):
            json_args = extract_json_object(raw_args)
            if json_args:
                parsed_args = safe_json_loads(json_args)
                return {"name": name, "arguments": normalize_tool_arguments(parsed_args)}

            # Messy query>text case.
            query_match = re.search(
                r"query\s*>\s*(.*)",
                raw_args,
                flags=re.DOTALL | re.IGNORECASE,
            )

            if query_match:
                return {
                    "name": name,
                    "arguments": {"query": query_match.group(1).strip()},
                }

            return {"name": name, "arguments": {"input": raw_args}}

    return None


# ----------------------------------------------------------------------
# UPSTREAM CALL / EXTRACTION
# ----------------------------------------------------------------------

def extract_upstream_text(data: Any) -> str:
    if isinstance(data, str):
        return html.unescape(data)

    if not isinstance(data, dict):
        return html.unescape(str(data))

    content = data.get("content")

    if isinstance(content, list):
        parts: List[str] = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block.get("content"), str):
                    parts.append(block["content"])
            elif isinstance(block, str):
                parts.append(block)

        return html.unescape("\n".join(parts))

    if isinstance(content, str):
        return html.unescape(content)

    try:
        return html.unescape(data["choices"][0]["message"]["content"])
    except Exception:
        pass

    return html.unescape(json.dumps(data, ensure_ascii=False))


def usage_to_openai(usage: Optional[Dict[str, Any]]) -> Dict[str, int]:
    usage = usage or {}

    prompt_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_tokens = int(
        usage.get("completion_tokens") or usage.get("output_tokens") or 0
    )
    total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def call_upstream(openai_body: Dict[str, Any]) -> Dict[str, Any]:
    messages = normalize_messages(openai_body.get("messages", []))
    messages = inject_system_prompts(messages, openai_body)

    chat_id = str(uuid.uuid4())
    session_id = str(uuid.uuid4())

    payload: Dict[str, Any] = {
        "model": UPSTREAM_MODEL,
        "messages": messages,
        "stream": False,
        "chat_id": chat_id,
        "session_id": session_id,
    }

    for key in [
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
    ]:
        if key in openai_body and openai_body[key] is not None:
            payload[key] = openai_body[key]

    debug("POST", UPSTREAM_MESSAGES_ENDPOINT)
    debug("payload", json.dumps(payload, ensure_ascii=False)[:5000])

    response = requests.post(
        UPSTREAM_MESSAGES_ENDPOINT,
        headers=upstream_headers(),
        json=payload,
        timeout=180,
    )

    debug("upstream status", response.status_code)
    debug("upstream body", response.text[:3000])

    if not response.ok:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Upstream UM GenAI request failed",
                "upstream_status": response.status_code,
                "upstream_body": response.text[:3000],
            },
        )

    if not response.text.strip():
        return {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "role": "assistant",
            "content": "",
            "usage": {},
        }

    try:
        return response.json()
    except json.JSONDecodeError:
        return {
            "id": f"chatcmpl-{uuid.uuid4()}",
            "role": "assistant",
            "content": response.text,
            "usage": {},
        }


# ----------------------------------------------------------------------
# OPENAI RESPONSE BUILDERS
# ----------------------------------------------------------------------

def make_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def make_openai_tool_call_response(
    tool_call: Dict[str, Any],
    requested_model: str,
    usage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": now_ts(),
        "model": requested_model or LOCAL_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": make_tool_call_id(),
                            "type": "function",
                            "function": {
                                "name": tool_call["name"],
                                "arguments": json.dumps(
                                    normalize_tool_arguments(
                                        tool_call.get("arguments", {})
                                    ),
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": usage_to_openai(usage),
    }


def make_openai_chat_completion(
    upstream_data: Dict[str, Any],
    requested_model: str,
    openai_body: Dict[str, Any],
) -> Dict[str, Any]:
    text = extract_upstream_text(upstream_data)
    usage = usage_to_openai(upstream_data.get("usage"))

    allowed_tools = get_tool_names(openai_body)
    tool_call = parse_qwen_tool_call(
        text=text,
        allowed_tools=allowed_tools,
        openai_body=openai_body,
    )

    if tool_call:
        return make_openai_tool_call_response(
            tool_call=tool_call,
            requested_model=requested_model,
            usage=upstream_data.get("usage"),
        )

    return {
        "id": upstream_data.get("id") or f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": now_ts(),
        "model": requested_model or LOCAL_MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
    }


def sse_event(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_text_response(completion_id: str, model: str, text: str):
    created = now_ts()

    yield sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
    )

    if text:
        yield sse_event(
            {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": text},
                        "finish_reason": None,
                    }
                ],
            }
        )

    yield sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
        }
    )

    yield "data: [DONE]\n\n"


def stream_tool_call_response(
    completion_id: str,
    model: str,
    tool_call: Dict[str, Any],
):
    created = now_ts()
    call_id = make_tool_call_id()
    args = json.dumps(
        normalize_tool_arguments(tool_call.get("arguments", {})),
        ensure_ascii=False,
    )

    yield sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant"},
                    "finish_reason": None,
                }
            ],
        }
    )

    yield sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {
                                    "name": tool_call["name"],
                                    "arguments": args,
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        }
    )

    yield sse_event(
        {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "tool_calls",
                }
            ],
        }
    )

    yield "data: [DONE]\n\n"


def make_streaming_response(
    upstream_data: Dict[str, Any],
    requested_model: str,
    openai_body: Dict[str, Any],
) -> StreamingResponse:
    text = extract_upstream_text(upstream_data)
    allowed_tools = get_tool_names(openai_body)

    tool_call = parse_qwen_tool_call(
        text=text,
        allowed_tools=allowed_tools,
        openai_body=openai_body,
    )

    completion_id = upstream_data.get("id") or f"chatcmpl-{uuid.uuid4()}"
    model = requested_model or LOCAL_MODEL_ID

    if tool_call:
        generator = stream_tool_call_response(
            completion_id=completion_id,
            model=model,
            tool_call=tool_call,
        )
    else:
        generator = stream_text_response(
            completion_id=completion_id,
            model=model,
            text=text,
        )

    return StreamingResponse(generator, media_type="text/event-stream")


# ----------------------------------------------------------------------
# ROUTES
# ----------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "name": "UM GenAI OpenAI-Compatible Proxy",
        "base_url": "http://127.0.0.1:8000/v1",
        "models": [LOCAL_MODEL_ID, LOCAL_MODEL_ID_FULL],
        "upstream_model": UPSTREAM_MODEL,
        "tool_calling": True,
        "allow_undeclared_tool_calls": ALLOW_UNDECLARED_TOOL_CALLS,
        "allow_tool_call_after_tool_result": ALLOW_TOOL_CALL_AFTER_TOOL_RESULT,
    }


@app.get("/v1/models")
def list_models(request: Request):
    check_local_auth(request)

    created = now_ts()

    return {
        "object": "list",
        "data": [
            {
                "id": LOCAL_MODEL_ID,
                "object": "model",
                "created": created,
                "owned_by": "um-genai",
            },
            {
                "id": LOCAL_MODEL_ID_FULL,
                "object": "model",
                "created": created,
                "owned_by": "um-genai",
            },
        ],
    }


@app.get("/v1/models/{model_id:path}")
def get_model(model_id: str, request: Request):
    check_local_auth(request)

    if model_id not in {LOCAL_MODEL_ID, LOCAL_MODEL_ID_FULL}:
        raise HTTPException(status_code=404, detail="Model not found")

    return {
        "id": model_id,
        "object": "model",
        "created": now_ts(),
        "owned_by": "um-genai",
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try:
        check_local_auth(request)

        body = await request.json()

        requested_model = body.get("model") or LOCAL_MODEL_ID
        stream = bool(body.get("stream", False))

        upstream_data = call_upstream(body)

        if stream:
            return make_streaming_response(
                upstream_data=upstream_data,
                requested_model=requested_model,
                openai_body=body,
            )

        return JSONResponse(
            make_openai_chat_completion(
                upstream_data=upstream_data,
                requested_model=requested_model,
                openai_body=body,
            )
        )

    except HTTPException as exc:
        return openai_error(
            message=str(exc.detail),
            status_code=exc.status_code,
            error_type="http_exception",
        )

    except Exception as exc:
        if DEBUG_PROXY:
            traceback.print_exc()

        return openai_error(
            message=f"Proxy internal error: {type(exc).__name__}: {exc}",
            status_code=500,
            error_type="internal_proxy_error",
        )


@app.post("/v1/completions")
async def legacy_completions(request: Request):
    try:
        check_local_auth(request)

        body = await request.json()

        prompt = body.get("prompt", "")

        if isinstance(prompt, list):
            prompt = "\n".join(str(x) for x in prompt)

        chat_body = dict(body)
        chat_body["messages"] = [
            {
                "role": "user",
                "content": str(prompt),
            }
        ]

        upstream_data = call_upstream(chat_body)
        text = extract_upstream_text(upstream_data)

        return {
            "id": upstream_data.get("id") or f"cmpl-{uuid.uuid4()}",
            "object": "text_completion",
            "created": now_ts(),
            "model": body.get("model") or LOCAL_MODEL_ID,
            "choices": [
                {
                    "text": text,
                    "index": 0,
                    "finish_reason": "stop",
                }
            ],
            "usage": usage_to_openai(upstream_data.get("usage")),
        }

    except HTTPException as exc:
        return openai_error(
            message=str(exc.detail),
            status_code=exc.status_code,
            error_type="http_exception",
        )

    except Exception as exc:
        if DEBUG_PROXY:
            traceback.print_exc()

        return openai_error(
            message=f"Proxy internal error: {type(exc).__name__}: {exc}",
            status_code=500,
            error_type="internal_proxy_error",
        )


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "openai_proxy:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )