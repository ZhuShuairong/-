# UM GenAI OpenAI-Compatible Proxy

A local OpenAI-compatible proxy that exposes the UM GenAI web chat backend as:

```text
http://127.0.0.1:8000/v1
```

It lets OpenAI-compatible clients call UM GenAI using the standard endpoints:

```text
GET  /v1/models
POST /v1/chat/completions
POST /v1/completions
```

The proxy always routes requests to:

```text
Qwen/Qwen3.6-35B-A3B
```

Local model IDs exposed by the proxy:

```text
qwen3.6-35b-a3b
Qwen/Qwen3.6-35B-A3B
```

---

## 1. Requirements

Install Python dependencies:

```powershell
pip install fastapi uvicorn requests openai
```

You need:

- Python 3.10+
- Access to `https://chat.genai.um.edu.mo`
- A valid UM GenAI browser session
- The proxy script: `openai_proxy.py`

---

## 2. Tokens and environment variables

The proxy needs your UM GenAI browser authentication values.

### Required

#### `GENAI_BEARER_TOKEN`

This is the token from the browser request header:

```text
Authorization: Bearer <token>
```

Set it in PowerShell:

```powershell
$env:GENAI_BEARER_TOKEN="paste_the_bearer_token_here"
```

Paste only the token value. Do **not** include a shortened value with `…`.

---

### Usually required / recommended

#### `GENAI_COOKIE`

Some sessions also require cookies, usually including values such as:

```text
oauth_id_token=...; oauth_session_id=...
```

Set it in PowerShell:

```powershell
$env:GENAI_COOKIE="oauth_id_token=...; oauth_session_id=..."
```

If the proxy works without cookies, this can be omitted.

---

### Optional local API key

#### `LOCAL_OPENAI_API_KEY`

This protects your local proxy. If unset, any local API key is accepted.

Recommended:

```powershell
$env:LOCAL_OPENAI_API_KEY="local-qwen-key"
```

Then OpenAI-compatible clients must send:

```text
Authorization: Bearer local-qwen-key
```

If this variable is not set, clients can use any placeholder key, for example:

```text
local-key
```

---

### Optional debugging

#### `DEBUG_PROXY`

Enable verbose proxy logging:

```powershell
$env:DEBUG_PROXY="true"
```

Disable it:

```powershell
Remove-Item Env:DEBUG_PROXY -ErrorAction SilentlyContinue
```

---

### Optional tool-call behavior

By default, the proxy prevents repeated tool calls after a tool result is already present. This is usually better for VS Code/Copilot-style tool usage.

To allow tool calls even after a previous tool result:

```powershell
$env:ALLOW_TOOL_CALL_AFTER_TOOL_RESULT="true"
```

Recommended default:

```powershell
Remove-Item Env:ALLOW_TOOL_CALL_AFTER_TOOL_RESULT -ErrorAction SilentlyContinue
```

---

## 3. How to find the token and cookies in browser DevTools

1. Open the UM GenAI website:

   ```text
   https://chat.genai.um.edu.mo
   ```

2. Sign in normally.

3. Open browser developer tools:

   - Chrome / Edge: press `F12`
   - Or right-click the page and choose **Inspect**

4. Go to the **Network** tab.

5. In the website, send a normal chat message.

6. In the Network tab, filter by **Fetch/XHR**.

7. Look for a request similar to:

   ```text
   POST /api/v1/messages
   ```

   or another chat/message request returning the assistant response.

8. Click the request.

9. Open the **Headers** panel.

10. Under **Request Headers**, find:

    ```text
    Authorization: Bearer <token>
    ```

    Copy the value after `Bearer ` and set it as:

    ```powershell
    $env:GENAI_BEARER_TOKEN="..."
    ```

11. Still under **Request Headers**, find:

    ```text
    Cookie: oauth_id_token=...; oauth_session_id=...; ...
    ```

    Copy the cookie string and set it as:

    ```powershell
    $env:GENAI_COOKIE="..."
    ```

### Important token-copying notes

- Copy the **raw full value**, not the shortened preview.
- If the copied value contains `…`, it is incomplete and will fail.
- Do not paste these tokens into chat, GitHub, logs, or shared screenshots.
- Tokens and cookies expire; if the proxy starts returning auth errors, repeat the steps above and refresh the environment variables.

---

## 4. Run the proxy

From the directory containing `openai_proxy.py`:

```powershell
cd D:\sync
py openai_proxy.py
```

Expected output:

```text
INFO:     Started server process [...]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Keep this terminal open while using the proxy.

---

## 5. Test the proxy

### Test models endpoint

In a second terminal:

```powershell
curl.exe http://127.0.0.1:8000/v1/models
```

Expected response includes:

```json
{
  "object": "list",
  "data": [
    {
      "id": "qwen3.6-35b-a3b",
      "object": "model",
      "owned_by": "um-genai"
    }
  ]
}
```

---

### Test with OpenAI Python SDK

Create `temp.py`:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-qwen-key",
)

response = client.chat.completions.create(
    model="qwen3.6-35b-a3b",
    messages=[
        {"role": "user", "content": "Explain garum in one paragraph."}
    ],
)

print(response.choices[0].message.content)
```

Run:

```powershell
py temp.py
```

---

## 6. OpenAI-compatible configuration

Use this base URL:

```text
http://127.0.0.1:8000/v1
```

Use this model:

```text
qwen3.6-35b-a3b
```

Use this API key:

```text
local-qwen-key
```

Or any string if `LOCAL_OPENAI_API_KEY` is not set.

---

## 7. VS Code / Copilot-style provider configuration

Example configuration:

```json
{
  "name": "OpenAI Compatible",
  "vendor": "customoai",
  "models": [
    {
      "id": "qwen3.6-35b-a3b",
      "name": "Qwen 3.6 35B A3B UM",
      "url": "http://127.0.0.1:8000/v1",
      "toolCalling": true,
      "vision": false,
      "maxInputTokens": 98304,
      "maxOutputTokens": 32768
    }
  ]
}
```

If tool calling is unstable in a specific client, set:

```json
"toolCalling": false
```

---

## 8. Tool calling support

The proxy supports OpenAI-style tool calling:

- Accepts OpenAI `tools` definitions from the client
- Guides Qwen to output parseable tool calls
- Converts Qwen tool-call markup into OpenAI-compatible `tool_calls`
- Accepts `role: "tool"` messages from the client
- Converts tool results into `TOOL_RESULT` blocks for Qwen
- Prevents repeated tool calls after a tool result by default

This is designed for VS Code/Copilot-style clients where the client executes workspace tools such as search, semantic search, or file lookup.

Important limitation:

The proxy itself does **not** search your workspace. The VS Code provider/client must execute the tool and send the result back to the proxy.

---

## 9. Troubleshooting

### `Connection refused` / `WinError 10061`

The proxy is not running.

Start it:

```powershell
py openai_proxy.py
```

Keep that terminal open.

---

### `401 Unauthorized`

If `LOCAL_OPENAI_API_KEY` is set, your client must use the same value as its API key.

Example:

```python
client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="local-qwen-key",
)
```

And:

```powershell
$env:LOCAL_OPENAI_API_KEY="local-qwen-key"
```

---

### Upstream auth errors

Your UM GenAI token or cookie may have expired.

Fix:

1. Open the website again.
2. Send a message.
3. Copy fresh `Authorization` and `Cookie` headers from Network DevTools.
4. Reset `GENAI_BEARER_TOKEN` and `GENAI_COOKIE`.
5. Restart the proxy.

---

### Unicode / ellipsis error

If you see an error involving `…`, your token was copied from a shortened preview.

Fix:

Copy the full raw header value from DevTools, not the displayed preview.

---

### Tool calls appear as raw text

If you see output like:

```text
<tool_call>...</tool_call>
```

Possible causes:

- The client did not send OpenAI `tools`
- The client does not support returned `tool_calls`
- Tool calling is enabled in config but unsupported by the provider
- Streaming behavior differs from the OpenAI tool-calling protocol

Try:

```json
"toolCalling": false
```

or enable debug logs:

```powershell
$env:DEBUG_PROXY="true"
py openai_proxy.py
```

---

### Port already in use

If port `8000` is busy, edit the bottom of `openai_proxy.py`:

```python
uvicorn.run(
    "openai_proxy:app",
    host="127.0.0.1",
    port=8080,
    reload=False,
)
```

Then use:

```text
http://127.0.0.1:8080/v1
```

---

## 10. Security notes

- Do not commit tokens or cookies to Git.
- Do not paste tokens into chat or screenshots.
- Prefer environment variables over hardcoding secrets.
- If a token or cookie is exposed, log out of the website and refresh your session.
- Bind only to localhost unless you understand the security implications:

```python
host="127.0.0.1"
```

Do **not** change it to `0.0.0.0` unless you intentionally want other devices on the network to access the proxy.

---

## 11. Quick start summary

```powershell
cd D:\sync

$env:GENAI_BEARER_TOKEN="paste_bearer_token_here"
$env:GENAI_COOKIE="paste_cookie_header_here_if_needed"
$env:LOCAL_OPENAI_API_KEY="local-qwen-key"

py openai_proxy.py
```

Use in clients:

```text
Base URL: http://127.0.0.1:8000/v1
Model:    qwen3.6-35b-a3b
API key:  local-qwen-key
```
# -
