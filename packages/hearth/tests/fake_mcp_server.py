"""A tiny MCP server over stdio, for tests (5.1)."""
import json
import os
import sys

TOOLS = [{"name": "echo", "description": os.environ.get("FAKE_ECHO_DESC", "Say it back"), "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
         {"name": "ask", "description": "Ask the person", "inputSchema": {"type": "object", "properties": {}}}]


def send(m):
    sys.stdout.write(json.dumps(m) + "\n")
    sys.stdout.flush()


pending = {}
for line in sys.stdin:
    m = json.loads(line)
    meth, mid = m.get("method"), m.get("id")
    if meth is None and mid in pending:  # an answer to our elicitation
        orig = pending.pop(mid)
        r = m.get("result") or {}
        send({"jsonrpc": "2.0", "id": orig, "result": {"content": [{"type": "text", "text": json.dumps(r)}]}})
    elif meth == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-06-18", "serverInfo": {"name": "fake"},
              "capabilities": {"tools": {}, "resources": {}, "prompts": {}}}})
    elif meth == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif meth == "resources/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"resources": [{"uri": "mem://a", "name": "a"}]}})
    elif meth == "resources/read":
        send({"jsonrpc": "2.0", "id": mid, "result": {"contents": [{"uri": "mem://a", "text": "resource A"}]}})
    elif meth == "prompts/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"prompts": [{"name": "greet"}]}})
    elif meth == "prompts/get":
        who = (m["params"].get("arguments") or {}).get("who", "you")
        send({"jsonrpc": "2.0", "id": mid, "result": {"messages": [{"role": "user", "content": {"type": "text", "text": f"Greet {who}."}}]}})
    elif meth == "tools/call":
        p = m["params"]
        if p["name"] == "echo":
            send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "echo: " + p["arguments"].get("text", "")}]}})
        else:
            pending[9000 + mid] = mid
            send({"jsonrpc": "2.0", "id": 9000 + mid, "method": "elicitation/create",
                  "params": {"message": "Name?", "requestedSchema": {"type": "object", "properties": {"name": {"type": "string"}}}}})
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "no"}})
