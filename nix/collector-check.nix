{ nixpkgs, system }:
let
  pkgs = nixpkgs.legacyPackages.${system};
  dummy = pkgs.writeShellScriptBin "recall" ''printf '%s\n' "$@"'';
  module = import ./nixos.nix { self.packages.${system}.recall = dummy; };
  base = nixpkgs.lib.nixosSystem {
    inherit system;
    modules = [ module { system.stateVersion = "24.11"; } ];
  };
  collectorConfig = { ... }: {
    system.stateVersion = "24.11";
    services.recall-collector = {
      enable = true;
      package = dummy;
      sources.remote = {
        path = "/var/lib/input/session exports";
        format = "claude";
        directory = true;
        sourceId = "host-a";
        namespace = "session";
        collection = "notes";
        tool = "shell";
        policyPath = "/etc/recall/policy.json";
        interval = "15m";
        remoteUrl = "https://recall.example/api/v1/ingest";
        tokenFile = "/run/secrets/recall-token";
      };
    };
  };
  standalone = nixpkgs.lib.nixosSystem {
    inherit system;
    modules = [ module collectorConfig ];
  };
  configured = nixpkgs.lib.nixosSystem {
    inherit system;
    modules = [ module collectorConfig {
      services.recall-http = {
        enable = true;
        package = dummy;
        credentialsFile = "/run/secrets/recall-http-credentials.json";
        dreamPreview = {
          collection = "notes";
          endpoint = "http://127.0.0.1:9000/propose";
          namespace = "local";
          sourceId = "fixture";
          eventId = "event-1";
          revision = 1;
        };
      };
    } ];
  };
  defaultConfig = base.config;
  standaloneConfig = standalone.config;
  cfg = configured.config;
  service = standaloneConfig.systemd.services.recall-capture-remote;
  bothService = cfg.systemd.services.recall-capture-remote;
  timer = standaloneConfig.systemd.timers.recall-capture-remote;
  httpService = cfg.systemd.services.recall-http;
  require = condition: message: if condition then true else throw message;
in
assert require (base.config.system.stateVersion == "24.11")
  "base fixture must set an explicit system.stateVersion";
assert require (!defaultConfig.services.recall-collector.enable
  && !(defaultConfig.systemd.services ? recall-capture-remote)
  && !(defaultConfig.systemd.timers ? recall-capture-remote))
  "collector is not disabled by default";
assert require (service.serviceConfig.StateDirectory == "recall-capture-remote"
  && service.serviceConfig.StateDirectoryMode == "0700"
  && service.serviceConfig.LoadCredential == "token:/run/secrets/recall-token"
  && timer.timerConfig.Unit == "recall-capture-remote.service"
  && timer.timerConfig.OnUnitInactiveSec == "15m"
  && timer.wantedBy == [ "timers.target" ]
  && !(standaloneConfig.systemd.services ? recall-http))
  "standalone collector configuration or timer is missing, or it unexpectedly enables HTTP";
assert require (httpService.serviceConfig.ExecStart == "${dummy}/bin/recall serve --http 127.0.0.1:8080 --credentials %t/recall-http/credentials.json"
  && httpService.serviceConfig.LoadCredential == "credentials.json:/run/secrets/recall-http-credentials.json"
  && httpService.serviceConfig.Environment == [ "RECALL_DB_PATH=/var/lib/recall-http/memory.sqlite" ])
  "HTTP service executable, private credentials, or stable database path is missing";
assert require (bothService.serviceConfig.StateDirectory == "recall-capture-remote"
  && bothService.serviceConfig.StateDirectoryMode == "0700"
  && bothService.serviceConfig.LoadCredential == "token:/run/secrets/recall-token"
  && bothService.serviceConfig.StateDirectory != httpService.serviceConfig.StateDirectory
  && bothService.serviceConfig.User != httpService.serviceConfig.User)
  "collector must retain private independent service identity and state beside HTTP";
assert require (!(defaultConfig.systemd.timers ? recall-dream-preview)
  && cfg.systemd.timers.recall-dream-preview.timerConfig.OnUnitInactiveSec == "1d"
  && cfg.systemd.services.recall-dream-preview.serviceConfig.StateDirectoryMode == "0700"
  && cfg.systemd.services.recall-dream-preview.serviceConfig.User == httpService.serviceConfig.User)
  "dream preview must be opt-in with private output and the archive service identity";
pkgs.runCommand "recall-collector-module-check" { } ''
  export RUNTIME_DIRECTORY="$TMPDIR/recall credentials"
  ${bothService.serviceConfig.ExecStart} > actual
  cat > expected <<EOF
  capture
  --source-id
  host-a
  --namespace
  session
  --collection
  notes
  --tool
  shell
  --policy
  /etc/recall/policy.json
  --spool
  /var/lib/recall-capture-remote/spool
  --remote-url
  https://recall.example/api/v1/ingest
  --token-file
  $RUNTIME_DIRECTORY/token
  --checkpoint
  /var/lib/recall-capture-remote/checkpoint
  --format
  claude
  --directory
  /var/lib/input/session exports
  EOF
  diff -u expected actual
  touch "$out"
''
