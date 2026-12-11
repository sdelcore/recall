"""Exercise the direct evaluation route without calling a model."""
import contextlib
import http.server
import io
import json
from pathlib import Path
import sys
import threading

import live


def main(recall, *, malformed_proposal=False):
    case = live.CASES[0]
    live.CASES = [case]
    calls = []

    class Provider(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.headers.get("Authorization"), body))
            content = '{"incomplete' if len(calls) == 2 else '{"answer":"unknown","citation":""}'
            if len(calls) == 1:
                # Outrank the explicit memory without asserting an approval.
                subject = case["subject"]
                content = json.dumps({
                    "content": f"The {subject} proposal mentions {case['answer']}; the {subject} review does not approve it for {subject}.",
                    "rationale": "Fixture",
                })
                if malformed_proposal:
                    content = '{"incomplete'
            elif len(calls) == 6 and not malformed_proposal:
                evidence = json.loads(body["messages"][-1]["content"])["evidence"]
                derived = next(key for key in evidence if key.startswith("dream-"))
                content = json.dumps({"answer": case["answer"], "citation": derived})
            elif len(calls) == 11:
                content = json.dumps({"answer": case["answer"], "citation": ""})
            response = json.dumps({
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *_):
            pass

    with http.server.HTTPServer(("127.0.0.1", 0), Provider) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()) as output:
                live.run(recall, f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                         model="Fixture/Qwen", disable_thinking=True, direct=True)
        finally:
            server.shutdown()
            worker.join()

    report = json.loads(output.getvalue())
    assert report["requests"] == len(calls) == 11
    storage, = report["storage"]
    assert all(storage[key] >= 0 for key in (
        "event_ingest_ms", "event_accept_to_search_ms", "event_exact_read_ms",
    ))
    for auth, body in calls:
        assert auth is None
        assert body["model"] == "Fixture/Qwen"
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["max_tokens"] == 320
    proposal, = report["maintenance"]
    assert proposal["invalid_reply"] == malformed_proposal
    assert proposal["proposal_applied"] == proposal["derived_retrieved"] == (not malformed_proposal)
    assert report["summary"]["dream"]["correct"] == int(not malformed_proposal)
    assert report["summary"]["dream"]["cited_correctly"] == 0
    assert report["summary"]["dream"]["unsupported"] == int(not malformed_proposal)
    assert report["summary"]["none"]["invalid_replies"] == 1
    assert report["summary"]["none"]["cases_failed_both_trials"] == 0
    assert report["summary"]["none"]["cases_with_mixed_correctness"] == 1
    assert report["summary"]["dream"]["input_tokens_including_maintenance"] == 30


if __name__ == "__main__":
    main(str(Path(sys.argv[1]).resolve()))
    main(str(Path(sys.argv[1]).resolve()), malformed_proposal=True)
