# mcp-agent-demo

A small demo of a custom [Model Context Protocol](https://modelcontextprotocol.io) (MCP) server and an AI agent that uses it through the MCP client protocol. The server is a tiny "support desk" for an online shop (order lookup, refund policy, refunds), and the agent can only issue a refund after a human approves it.

It is a portfolio demo with fictional data, not a product. The [Limitations](#limitations) section says what it does not do.

## What is in here

- **An MCP server** (`server/`) built with the official `mcp` Python SDK (version 2, where the high-level server class is called `MCPServer`; it was called FastMCP in version 1). It exposes four tools, two resources and one prompt over the stdio transport, backed by a SQLite file.
- **An MCP client** (`agent/mcp_client.py`) that starts the server as a subprocess, and asks it at runtime which tools, resources and prompts it has.
- **An agent loop** (`agent/loop.py`): the model plans, asks for a tool call, sees the result, and decides the next step, up to a step limit. Every step is recorded in a trace.
- **A human-approval gate**: a tool the server marks as sensitive is not executed until a person approves it.
- **Two front ends**: a terminal chat (`agent/cli.py`) and a Streamlit web UI (`app.py`).
- **Two "models"**: Google Gemini (needs your own API key) and a scripted stand-in that needs no key and no network, used by the tests and by the offline demo mode.

## Architecture

```mermaid
flowchart LR
    UI["Front end<br/>Streamlit app.py<br/>or terminal agent/cli.py"]
    LOOP["Agent loop<br/>agent/loop.py<br/>step limit, trace, approval gate"]
    LLM["LLM<br/>agent/llm.py<br/>GeminiLLM or ScriptedLLM"]
    CLIENT["MCP client<br/>agent/mcp_client.py"]
    SERVER["MCP server<br/>server/main.py<br/>tools, resources, prompt"]
    DB[("SQLite<br/>data/shop.db")]

    UI -->|"user request, approve / reject"| LOOP
    LOOP -->|"trace of every step"| UI
    LOOP <-->|"messages + tool schemas / text or tool calls"| LLM
    LOOP -->|"list tools, call tool, read resource"| CLIENT
    UI -->|"list tools / resources / prompts, get prompt"| CLIENT
    CLIENT <-->|"MCP over stdio (subprocess)"| SERVER
    SERVER --> DB
```

The agent has no built-in knowledge of the shop. At the start of every turn it asks the server for its tool list, its sensitive-tool list and its resources, and passes those tool schemas to the model. One tool is added by the agent itself: `read_resource(uri)`, offered to the model when the server lists resources, so the model can read the refund policy. Its list of allowed URIs also comes from the server.

Both front ends also talk to the MCP client directly, to list what the server offers. The agent loop does not use the server's prompt. The terminal chat's `/prompt` command fetches it from the server and sends the rendered text as the user message; the web UI only lists it.

## What the MCP server exposes

| Kind | Name | What it does |
| --- | --- | --- |
| Tool | `search_orders(customer_email?, status?, limit=10)` | Finds orders by customer email (the whole address, case-insensitive) and/or status, newest first. `limit` must be 1 to 50. Read-only. |
| Tool | `get_order(order_id)` | Returns one order. Order ids are case-insensitive. Read-only. |
| Tool | `check_refund_eligibility(order_id)` | Applies the refund policy to an order and returns `eligible`, a `reason` and `max_refund_amount`. Read-only. |
| Tool | `create_refund(order_id, amount, reason)` | **Sensitive.** Writes a refund to the database and marks the order `refunded`. |
| Resource | `policy://refunds` | The refund policy as markdown. |
| Resource | `config://sensitive-tools` | JSON list of tool names that need human approval: `["create_refund"]`. |
| Prompt | `support_reply(order_id, tone="friendly")` | A prompt template for drafting a customer reply about an order. |

Tool inputs are typed and validated by the SDK (pydantic) before the tool code runs, and results are returned as structured JSON with an output schema.

`create_refund` itself checks that the order exists, is not cancelled, has not been refunded already, that the amount is at least 0.01 and not more than the order total, and that the reason is at least 3 characters long. The amount is rounded to cents and the reason is trimmed before these checks, so the values checked are the values stored. One refund per order: a partial refund also marks the order `refunded`.

`create_refund` does **not** enforce the refund policy (30-day window, final-sale items, orders in transit). The policy is applied by `check_refund_eligibility`, and the decision to go ahead is left to the agent and the human approver.

The seed data is 8 fictional orders (`ORD-1001` to `ORD-1008`) for fictional customers with `example.com` email addresses.

## How the human-approval gate works

1. The server marks `create_refund` as sensitive in three ways: the `destructiveHint` tool annotation, `_meta: {"sensitive": true}` on the tool (plus a `[SENSITIVE: requires human approval]` prefix in its description), and the `config://sensitive-tools` resource.
2. At the start of every turn the agent reads those markers from the server. A tool counts as sensitive if the annotation, the `_meta` flag or the resource says so; any one of them is enough. If a paused run is resumed by an `Agent` object that has not read the markers yet, it reads them before anything else runs.
3. When the model asks for a sensitive tool, the loop stops before calling the server. Its state becomes `awaiting_approval` and the pending call (tool name and exact arguments) is shown to the user.
4. **Approve**: the call is sent to the server and the result goes back to the model. **Reject**: the call is never sent; the model receives an error observation saying a human rejected it. If the caller provides no approval callback at all, sensitive calls are rejected. In the terminal, end of input at the approval question (Ctrl-D, or stdin is not a terminal) is also a rejection.

The gate lives in the agent (`agent/loop.py`), not in the server. The server's markers are metadata: if another MCP client calls `create_refund` directly, the server executes it. The gate also depends on the server marking its tools; a tool with no marker is treated as not sensitive.

## Safety notes

These describe what the code does today.

- **Sensitive actions need a person.** The approval decision is made in code from the server's metadata, not by the model. The model cannot approve its own call.
- **Tool results are passed to the model as data.** They are sent back as tool observations (function responses in the Gemini path), never added to the system prompt, and never executed. This is a structural separation only; it does not stop a model from being influenced by text inside a tool result. That is the reason the approval gate does not rely on the model.
- **The server's handshake `instructions` are trusted.** They are appended to the system prompt. The agent launches its own server, so this is the project's own text.
- **Inputs are validated twice for refunds.** The SDK rejects wrongly typed or out-of-range arguments, and the database layer checks the business rules inside a single SQLite transaction. There is also a unique constraint that allows at most one refund per order.
- **Tool errors do not crash the loop.** Tool errors, validation errors, unknown tools and MCP protocol errors (from a tool call or from `read_resource`) are returned to the model as `{"error": "..."}` observations, so it can correct the call or explain the problem. A failure of the model call itself (API error, no network) ends the turn with a "Model error" message in both front ends; the conversation stays open.
- **Step limit.** A turn stops after 8 model calls by default (`--max-steps` in the terminal chat, at least 1) and reports that it stopped. Tool calls requested by the last allowed model call are still carried out (sensitive ones only after approval); the stop message then names them with their outcome, because the model gets no further call to report on them.
- **Automatic function calling is disabled** in the Gemini SDK configuration, so every tool call goes through the loop and the gate.
- **Trace.** Every user message, tool call, approval decision, tool result and final answer is recorded as a trace event, and both front ends display them.
- **No secrets in the repository.** The Gemini key is read from the environment (or a local `.env`, which is git-ignored).

## Quick start

Requirements: Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). No API key is needed for the tests or the offline demo. Developed on macOS with Python 3.12; the tests also pass on Python 3.11. Not tried on Windows.

Run everything from the repository root.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Without uv, `python3 -m venv .venv`, then `source .venv/bin/activate` and `pip install -r requirements.txt` does the same.

### Run the tests

```bash
pytest
```

```text
tests/test_agent.py .........................                            [ 60%]
tests/test_server.py ................                                    [100%]

============================= 41 passed in 11.77s ==============================
```

The tests start the real server as a subprocess and talk to it over stdio, each with its own temporary database. They use no API key and no network. `tests/test_server.py` covers the tools, resources, prompt and refund validation. `tests/test_agent.py` covers runtime tool discovery, a multi-step run, the approval gate (blocked, approved, rejected, and resumed by a new `Agent` object), tool and resource errors, the step limit, the Streamlit approval flow, the terminal front end (end of input at the approval question, `--max-steps` validation, the `/prompt` command), and the Gemini adapter as far as it can be checked without a key: the conversion of the tool schemas into function declarations (built locally, not sent to the API) and a connection failure, provoked by pointing the client at a closed local port, being reported as a model error.

### Offline demo in the terminal

```bash
python -m agent.cli --offline
```

This runs one fixed scenario: "The customer says the item in order ORD-1001 arrived defective. Check the order and refund it if the policy allows." Shortened output:

```text
Connected to MCP server 'shop-support-desk' (protocol 2026-07-28).
Tools:
  - search_orders
  - get_order
  - check_refund_eligibility
  - create_refund  (needs approval)
Resources: policy://refunds, config://sensitive-tools
Prompts:   support_reply

OFFLINE MODE: a scripted model replays one fixed scenario. No LLM is called.

  [step 1] call get_order {"order_id": "ORD-1001"}
  [step 2] call check_refund_eligibility {"order_id": "ORD-1001"}
  [step 2] result: {"result": {"order_id": "ORD-1001", "eligible": true, "reason": "Delivered 5 days ago, within the 30-day refund window.", "max_refund_amount": 129.9}}
  [step 3] call create_refund {"order_id": "ORD-1001", "amount": 129.9, "reason": "Customer reported the item arrived defective"}

  ! APPROVAL NEEDED: create_refund {"order_id": "ORD-1001", "amount": 129.9, "reason": "Customer reported the item arrived defective"}
  Approve this action? [y/N] y
  [step 3] approved by human: create_refund

Agent: Refund #1 of 129.90 was issued for order ORD-1001. The order status is now 'refunded'.
```

Answer `n` and the refund is not issued. Anything other than `y` or `yes` counts as a rejection, and so does end of input (for example `python -m agent.cli --offline < /dev/null`).

What offline mode shows and does not show: the MCP server, the client, the tool calls, the loop and the approval gate are all real. The "model" is a script with fixed tool calls (it checks that the server offers those tools and reads the real results), so it does not demonstrate a model choosing tools on its own. That needs the Gemini mode.

### Web UI

```bash
streamlit run app.py
```

Streamlit prints a local URL (http://localhost:8501 by default). The first time Streamlit runs on a machine it may ask for an email address in the terminal; press Enter to skip.

The sidebar lists the tools (sensitive ones marked), resources and prompts discovered from the server. Without `GEMINI_API_KEY` the page says so and offers a "Run the scripted scenario" button. Each tool call is shown with its arguments and result, and a sensitive call shows an "Approval needed" box with Approve and Reject buttons.

### Resetting the demo data

The database file `data/shop.db` is created from the seed data in `server/db.py` the first time the server is used. After you approve the refund, `ORD-1001` stays refunded, so the next offline run ends with "cannot be refunded". To start again:

```bash
rm data/shop.db
```

In the web UI, click "Restart MCP server" after deleting the file. Order dates are stored relative to the day the file was created, so an old file also drifts out of the 30-day refund window over time; deleting it fixes that too. Set `SHOP_DB_PATH` to use a different file.

## Using a Gemini key

```bash
cp .env.example .env
```

Then edit `.env`:

```text
GEMINI_API_KEY=your-own-key
GEMINI_MODEL=gemini-2.5-flash
```

`GEMINI_MODEL` is optional; the code falls back to `gemini-2.5-flash` when it is unset. Model ids change over time, so set one that your key can currently use.

```bash
python -m agent.cli        # terminal chat; /tools, /resources, /prompts, /prompt NAME key=value, /quit
streamlit run app.py       # web UI with a chat box and a mode switch
```

Without a key, `python -m agent.cli` prints a message and exits with code 2.

**The Gemini path has not been run against the live API.** No key was available while this was built. `GeminiLLM` was written against the installed `google-genai` 3.8 SDK, and the tests check only that requests can be built (schema conversion, function declarations, function-response turns) and that a failed connection is reported as a model error. No request has reached the API and no model has chosen a tool here yet. Expect that it may need a fix on first real use.

## Project layout

```text
server/main.py        MCP server: tools, resources, prompt (python -m server.main)
server/db.py          SQLite schema, seed data and queries
agent/mcp_client.py   MCP client over stdio; BackgroundSession for Streamlit
agent/llm.py          LLM protocol, GeminiLLM, ScriptedLLM, the offline scenario
agent/loop.py         agent loop, trace, approval gate
agent/cli.py          terminal chat (python -m agent.cli)
app.py                Streamlit UI
tests/                integration tests for the server and the agent
```

`python -m server.main` starts the server on its own. It speaks MCP on stdin/stdout and waits for a client, so it prints nothing when run by hand. Only the client in this repository has been tested against it.

## Limitations

- This is a demo. It has not been used in production and is not hardened for it.
- The Gemini mode needs your own API key and is untested against the live API (see above). No other model provider is implemented.
- The offline mode is one fixed scenario with a scripted model. Free-text chat exists only in Gemini mode.
- stdio transport only. The server runs as a local subprocess of the agent; there is no HTTP transport.
- No authentication or authorisation anywhere. Whoever can run the server can call every tool, including `create_refund`.
- The approval gate is enforced by this agent, not by the server, and relies on the server's own sensitivity markers.
- `create_refund` does not enforce the refund policy; it only checks the order state and the amount.
- One refund per order; no multiple partial refunds, and no way to undo a refund other than deleting the database file.
- The Streamlit app keeps one MCP session and one server process for the whole Streamlit process, shared by every browser tab. It is a single-user local demo.
- All data is fictional seed data in a local SQLite file. Nothing connects to a real shop, payment provider or customer.
- No linting or type checking is configured in the repository.

## License

MIT. See [LICENSE](LICENSE).
