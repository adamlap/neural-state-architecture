# OpenAI-compatible API and server

NSA sits between your code and a model. The model is served by any
OpenAI-compatible provider: Ollama (the default), vLLM, LM Studio or a hosted API.

## In your process

```bash
pip install -e ".[api]"
```

```python
from nsa.api import OpenAI, AsyncOpenAI

client = OpenAI()                      # local Ollama
client = OpenAI(base_url="https://api.example.com/v1", api_key="...",
                mode="intelligence", session="user-42",
                security=True, policy="policies/strict.json")
reply = client.chat.completions.create(model="qwen2.5:3b", messages=[...])
reply.model_extra["nsa"]               # what NSA did with this request
```

`OpenAI` is a subclass of `openai.OpenAI`, so code that takes an OpenAI client
takes it. `base_url` and `api_key` say where the model is, as usual.

## As a server

```bash
nsa serve --model qwen2.5:3b
```

`python -m nsa serve` does the same. `make binary` writes `dist/nsa.pyz`, one
file that runs on any machine with Python 3.10 or later, with nothing to install:

```bash
python3 dist/nsa.pyz serve --model qwen2.5:3b
```

The server listens on `127.0.0.1:11435`. It serves `/v1/chat/completions`,
`/v1/models`, `/v1/embeddings` and the Ollama routes `/api/chat`, `/api/tags`,
`/api/show` and `/api/version`. The model name `nsa` means the `--model` you
started it with. To listen on another address you must set `--api-key` (or
`NSA_API_KEY`). The server has no TLS; put a proxy in front of it on a network.


## Governed cognitive profile (experimental, in-process)

A separate in-process profile now connects chat to
`GovernedCognitiveRuntime` and `UnifiedCognitiveRuntime`. It is deliberately
single-principal, read-only and memory-only; it does not change the default
`nsa serve` path:

```python
from nsa.api import Engine, LocalGovernedChatAdapter, Settings

settings = Settings(model="qwen2.5:3b")
provider = Engine(settings)
adapter = LocalGovernedChatAdapter(provider, principal="local-operator")
api = Engine(settings, runtime_adapter=adapter)

try:
    reply = api.chat(
        {"model": "nsa", "messages": [{"role": "user", "content": "Hello"}]},
        session="conversation-1",
    )
finally:
    adapter.close()
```

The operator fixes the principal. A session id is only an in-memory conversation
lookup key, not an authentication credential; every session belongs to that one
configured principal. Sessions are isolated from one another but are lost on
process restart. Tools and external actions are disabled. The existing text
content guard remains active before and after governed execution. This profile
is not suitable for a multi-user server and is not yet wired into `nsa serve`.
It is an integration milestone, not a replacement for the default proxy path.

## Frameworks

LangGraph or LangChain, without a server:

```python
from langchain_openai import ChatOpenAI
from nsa.api import http_client, async_http_client

llm = ChatOpenAI(model="qwen2.5:3b", api_key="unused",
                 http_client=http_client(), http_async_client=async_http_client())
```

With a server, use `ChatOpenAI(model="nsa", base_url="http://127.0.0.1:11435/v1", api_key="unused")`.

Google ADK, through LiteLLM and a running server:

```python
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

agent = LlmAgent(name="assistant",
                 model=LiteLlm(model="openai/nsa", api_base="http://127.0.0.1:11435/v1", api_key="unused"))
```

## Modes

| | `performance` (default) | `intelligence` |
|---|---|---|
| Keeps recent turns, recalls matching older ones | yes | yes |
| Default context budget (estimated tokens) | 3000 | 12000 |
| Older messages recalled, at most | 8 | 24 |
| Remembers a session on disk | no | yes, with a session id |
| `deep_model` | ignored | used |
| Checks its draft before answering (`review`) | no | yes: a second model call |

Set the mode on the client or server, or for one request with
`extra_body={"nsa": {"mode": "intelligence"}}` or the `X-NSA-Mode` header. Give a
session id the same way (`session`, `X-NSA-Session`, or `OpenAI(session=...)`).
Without one, nothing is kept. Sessions are plaintext files under `~/.nsa/sessions`,
and anyone who can call the server can use any session id they know.

## Security

`security=False` (`--security off`) turns all checks off. A request can never do that.

With security on:

* **Text.** A new message or an answer that matches a prohibited pattern is
  refused, with `finish_reason="content_filter"`.
* **Tools.** A tool the request did not offer, or one listed in the policy's
  `restricted_actions` or `require_approval`, is removed from the reply.
* **Tool gate.** Once tool output is in the conversation, only tools that look
  read-only (`get_…`, `read_…`, `list_…`, `search_…`, `find_…`, `lookup_…`,
  `query_…`, `check_…`, `describe_…`, `show_…`, `count_…`) can be called. This
  stops instructions hidden in a web page or file from sending or changing things.

`policy="auto"` is a short built-in list of prohibited phrases plus the tool gate.
A policy of your own ([example](../policies/strict.json)) has the gate off unless
you set `tool_gate=True`. A policy's `protected_data` is not applied here: a chat
request does not say what kind of data it holds.

The gate will stop ordinary agents that write after they read. Name the tools
that are safe to call, such as LangGraph or ADK hand-offs, in `safe_tools`, and
tools whose output you trust in `trusted_tools`.

## Limits

* The text checks match phrases. A paraphrase gets through. They are not a content
  moderation system.
* The tool gate judges "read-only" by the tool's name. A badly named tool, or a
  read that sends data out (fetching a chosen URL), gets through.
* With security on, or with `review`, a streamed reply arrives in one piece after
  it has been checked.
* Recall matches words. It can miss an older message that is worded differently.
* Intelligence mode keeps and recalls conversation history. It does not yet run the
  `UnifiedCognitiveRuntime` loop (goals, predictions, information needs).
* Neither mode's effect on answer quality or speed has been measured through this
  API, and neither has `review`. Turn it off with `review=False` (`--no-review`).
* Not served: `/v1/responses`, `/v1/completions`, the legacy `functions` field
  with security on, and images on `/api/chat`.

The older [`NSAProxyRuntime` server](NSA_OLLAMA_SERVER.md) is separate and unchanged.

### Operator-owned tool registration foundation

The governed runtime now has an operator-side registry for binding approved
callables to the reference monitor and publishing their trusted capability,
risk and reversibility descriptors to the cognitive runtime:

```python
from nsa.api.governed_tools import GovernedTool, GovernedToolRegistry

registry = GovernedToolRegistry()
registry.register(runtime, GovernedTool(
    name="lookup_status",
    function=lookup_status,
    capability="ticket.read",
    parameters={
        "type": "object",
        "properties": {"ticket": {"type": "string"}},
        "required": ["ticket"],
        "additionalProperties": False,
    },
))
```

Registration is an operator/application setup operation. A model request cannot
register a callable or grant itself a capability. Tool declarations are emitted
only for names already registered. The monitor remains the execution authority;
the descriptor registry supplies trusted risk/capability metadata. Tools marked
`requires_trusted=True` are refused after the session has admitted untrusted
content. This is the A2 registration foundation, not yet an enabled HTTP tool
calling profile; the API adapter continues to reject tools until proposal
parsing, execution/result round-tripping, approval and replay handling are
integrated and tested end-to-end.
