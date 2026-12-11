{ pkgs, package, module }:
pkgs.testers.runNixOSTest {
  name = "recall-hosted-restore";

  nodes.machine = { lib, pkgs, ... }: {
    imports = [ module ];
    system.stateVersion = "24.11";
    environment.systemPackages = [ package pkgs.curl ];
    environment.etc."recall/event.jsonl".source = ../tests/fixtures/http-event.jsonl;
    services.recall-http = {
      enable = true;
      inherit package;
      credentialsFile = "/run/recall-test-credentials.json";
      dreamPreview = {
        collection = "test";
        endpoint = "http://127.0.0.1:18081/propose";
        namespace = "test-ns";
        sourceId = "test-source";
        eventId = "event-allowed";
        revision = 1;
        maxTokens = 12;
        maxCostMicrousd = 3;
      };
    };
    services.recall-collector = {
      enable = true;
      inherit package;
      sources.fixture = {
        path = "/run/recall-event.jsonl";
        format = "normalized";
        sourceId = "test-source";
        namespace = "test-ns";
        collection = "test";
        tool = "fixture";
        policyPath = "/run/recall-policy.json";
        interval = "1d";
        remoteUrl = "http://127.0.0.1:8080/api/v1/ingest";
        tokenFile = "/run/recall-test-token";
      };
    };
    systemd.services.recall-http.wantedBy = lib.mkForce [ ];
    systemd.services.recall-test-provider = {
      serviceConfig.ExecStart = "${pkgs.python3}/bin/python3 ${pkgs.writeText "recall-test-provider.py" ''
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Provider(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                event = json.loads(request["untrusted_evidence"])
                assert self.path == "/propose" and request["version"] == 1
                assert event["event_id"] == "event-allowed" and event["revision"] == 1
                assert request["max_tokens"] == 12 and request["max_cost_microusd"] == 3
                body = json.dumps(dict(content="Fixture dream", rationale="Retained evidence",
                    usage=dict(model="fixture", prompt_version="v1", input_tokens=8,
                               output_tokens=4, cost_microusd=3))).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        HTTPServer(("127.0.0.1", 18081), Provider).serve_forever()
      ''}";
    };
  };

  testScript = ''
    import json
    import shlex

    state = "/var/lib/recall-http"
    token = "vm-fixture-token"
    credentials = {"principals": [{"principal": "vm", "token": token,
        "collections": ["test"], "origins": [], "capabilities": ["search", "ingest"],
        "ingest_grants": [{"namespace": "test-ns", "source_id": "test-source"}]}]}

    def local(command):
        return machine.succeed(f"runuser -u recall-http -- env RECALL_DB_PATH={state}/memory.sqlite recall {command}")

    def ingest():
        event = machine.succeed("cat /etc/recall/event.jsonl")
        body = json.dumps(dict(collection="test", namespace="test-ns", source_id="test-source", records=event))
        response = machine.succeed("curl --fail-with-body -sS -H 'Content-Type: application/json' "
            f"-H 'Authorization: Bearer {token}' --data-binary {shlex.quote(body)} http://127.0.0.1:8080/api/v1/ingest")
        result = json.loads(response)
        assert result["complete"], result
        return result["outcomes"][0]

    def search_note():
        args = ["curl", "--fail-with-body", "-sS", "-i", "--max-time", "10",
                "-H", f"Authorization: Bearer {token}", "-H", "Content-Type: application/json",
                "-H", "Accept: application/json, text/event-stream", "http://127.0.0.1:8080/mcp"]
        def rpc(method, params=None, request_id=None, session=None):
            body = dict(jsonrpc="2.0", method=method)
            if params is not None:
                body["params"] = params
            if request_id is not None:
                body["id"] = request_id
            headers = [] if session is None else ["-H", f"Mcp-Session-Id: {session}", "-H", "MCP-Protocol-Version: 2025-03-26"]
            return machine.succeed(shlex.join(args + headers + ["--data-binary", json.dumps(body)]))
        response = rpc("initialize", dict(protocolVersion="2025-03-26", capabilities={},
                       clientInfo=dict(name="nixos-test", version="1")), 1)
        session = next(line.split(":", 1)[1].strip() for line in response.splitlines()
                       if line.lower().startswith("mcp-session-id:"))
        rpc("notifications/initialized", session=session)
        response = rpc("tools/call", dict(name="recall_search", arguments=dict(query="quasar", collection="test")), 2, session)
        body = response.replace("\r\n", "\n").split("\n\n", 1)[1]
        frames = [line[5:].strip() for line in body.splitlines() if line.startswith("data:") and line[5:].strip()]
        payload = frames[-1] if frames else body
        return json.loads(payload)["result"]["structuredContent"]["results"][0]

    machine.start()
    machine.wait_for_unit("multi-user.target")
    machine.succeed("umask 077; printf '%s' " + shlex.quote(json.dumps(credentials)) + " > /run/recall-test-credentials.json")
    machine.succeed("umask 077; printf '%s' " + shlex.quote(token) + " > /run/recall-test-token")
    collector_event = json.loads(machine.succeed("cat /etc/recall/event.jsonl"))
    collector_event["event_id"] = "collector-retained"
    collector_event["lineage"]["root_event_id"] = "collector-retained"
    machine.succeed("printf '%s\\n' " + shlex.quote(json.dumps(collector_event)) + " > /run/recall-event.jsonl; "
        "printf '%s' '{\"allowed_sources\":[\"test\"],\"allowed_tools\":[\"fixture\"]}' > /run/recall-policy.json")
    machine.succeed("install -d -m 0755 /var/lib/recall-test-notes; printf '# Quasar\n\nRecorded decision.\n' > /var/lib/recall-test-notes/decision.md")
    machine.succeed(f"install -d -m 0700 -o recall-http -g recall-http {state}")
    local("collection add /var/lib/recall-test-notes --name test")
    local("index --collection test")
    machine.succeed("systemctl start recall-http.service")
    machine.wait_until_succeeds("test $(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/mcp) = 401", timeout=30)
    machine.succeed(f"test $(stat -c %a {state}) = 700")
    machine.fail(f"runuser -u recall-http -- env RECALL_DB_PATH={state}/memory.sqlite recall index --collection test")
    machine.wait_until_succeeds(f"runuser -u recall-http -- env RECALL_DB_PATH={state}/memory.sqlite recall status --json | ${pkgs.jq}/bin/jq -e '.embedded_count > 0'", timeout=30)
    before = search_note()
    assert before["path"] == "decision.md" and before["id"], before
    accepted = ingest()
    assert accepted["outcome"] == "Accepted", accepted
    duplicate = ingest()
    assert duplicate["outcome"] == "Duplicate" and duplicate["receipt"] == accepted["receipt"], duplicate
    machine.succeed("systemctl start recall-capture-fixture.service")
    identity = "--namespace test-ns --source-id test-source --event-id event-allowed"
    retained = json.loads(local(f"events --collection test get {identity} --revision 1"))
    assert retained["content"]["value"] == "secret fixture evidence payload", retained
    collector_identity = "--namespace test-ns --source-id test-source --event-id collector-retained"
    collected = json.loads(local(f"events --collection test get {collector_identity} --revision 1"))
    assert collected["content"] == retained["content"], collected
    machine.succeed("systemctl start recall-test-provider.service")
    machine.wait_until_succeeds("curl -sS -o /dev/null http://127.0.0.1:18081/propose")
    machine.succeed("systemctl start recall-dream-preview.service")
    proposal_path = "/var/lib/recall-dream-preview/proposal.json"
    proposal = json.loads(machine.succeed(f"cat {proposal_path}"))
    assert proposal["source"]["event_id"] == "event-allowed", proposal
    assert proposal["suggestion"]["content"] == "Fixture dream", proposal
    machine.succeed(f"test $(stat -c %a {proposal_path}) = 600")
    assert json.loads(local("memory --collection test list-current")) == []
    machine.succeed("systemctl stop recall-http.service")
    memory = "memory --collection test"
    event_ref = dict(namespace="test-ns", source_id="test-source", event_id="event-allowed", revision=1)
    citation = shlex.quote(json.dumps(dict(source="fixture", event=event_ref)))
    local(f"{memory} create derived --namespace project --content 'Derived from erased event' --idempotency-key derived --source-json {citation}")
    original = json.loads(local(f"{memory} create decision --namespace project --content 'Original decision' --idempotency-key original"))
    revision = original["revision"]
    updated = json.loads(local(f"{memory} update decision --namespace project --content 'Corrected decision' --idempotency-key correction --expected-revision {revision}"))
    assert updated["revision"] != revision, updated
    local(f"erase-event --collection test {identity}")
    machine.fail("systemctl start recall-dream-preview.service")
    machine.succeed(f"test ! -e {proposal_path}")

    local(f"archive export {state}/backup.json")
    local(f"archive restore {state}/backup.json {state}/restored")
    machine.succeed(f"cp -p {state}/memory.sqlite.manifest.json {state}/memory.identities.json {state}/restored/; "
        f"cp -a {state}/managed {state}/restored/; "
        f"mv {state} {state}-previous; mv {state}-previous/restored {state}; test ! -e {state}/memory.sqlite")
    local("index --collection test")
    machine.succeed("systemctl start recall-http.service")
    machine.wait_until_succeeds("test $(curl -sS --max-time 2 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/mcp) = 401", timeout=30)
    after = search_note()
    assert (after["id"], after["revision"]) == (before["id"], before["revision"]), after
    assert json.loads(local(f"events --collection test get {collector_identity} --revision 1")) == collected
    assert json.loads(local(f"{memory} read decision")) == updated
    assert json.loads(local(f"{memory} read-history decision {revision}")) == original
    machine.fail(f"runuser -u recall-http -- env RECALL_DB_PATH={state}/memory.sqlite recall {memory} read derived")
    suppressed = ingest()
    assert suppressed["outcome"] == "Suppressed", suppressed
    machine.fail(f"runuser -u recall-http -- env RECALL_DB_PATH={state}/memory.sqlite recall events --collection test get {identity} --revision 1")
  '';
}
