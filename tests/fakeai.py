"""A stand-in AI service on this computer: answers like an OpenAI chat endpoint, and remembers what it was asked."""
import json, re, threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeAI:
    def __init__(self):
        self.requests, self.script = [], []          # script: callables(request_json) -> (status, body) tried in order, then the default
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                body["_auth"] = self.headers.get("Authorization")
                outer.requests.append(body)
                status, payload, headers = outer.script.pop(0)(body) if outer.script else outer.default(body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @staticmethod
    def reply(content, status=200, headers=None):
        return (status, {"choices": [{"message": {"content": content}}]}, headers or {})

    def default(self, body):
        """Translate every numbered line as 'EN(<japanese>)'."""
        user = body["messages"][1]["content"]
        tagged = re.findall(r"\[TRANSLATE_(\d+)\](.*?)\[/TRANSLATE_\1\]", user, flags=re.S)
        if tagged:
            return self.reply("\n".join(f"[TRANSLATE_{i}]EN({t})[/TRANSLATE_{i}]" for i, t in tagged))
        lines = re.findall(r"^(\d+): (.*)$", user.split("Translate these lines:")[-1], flags=re.M)
        return self.reply(json.dumps([{"i": int(i), "en": f"EN({t})"} for i, t in lines], ensure_ascii=False))

    def stop(self):
        self.server.shutdown()
        self.server.server_close()           # so a later connection is refused at once, not left waiting
