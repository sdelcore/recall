{ self }:
{ config, lib, pkgs, ... }:

let
  cfg = config.services.recall-http;
  collectorCfg = config.services.recall-collector;
  dream = cfg.dreamPreview;
  externalPath = lib.types.addCheck lib.types.str (value:
    lib.hasPrefix "/" value && value != "/nix/store" && !(lib.hasPrefix "/nix/store/" value));
  shQuote = lib.escapeShellArg;
  loopbackAddress = address:
    builtins.match "127[.][0-9]+[.][0-9]+[.][0-9]+:[0-9]+" address != null
    || builtins.match "[[]::1[]]:[0-9]+" address != null;
  collectorServices = lib.mapAttrs' (name: source: lib.nameValuePair "recall-capture-${name}" {
    description = "Capture ${name} into recall";
    after = [ "network.target" ];
    serviceConfig = {
      Type = "oneshot";
      User = "recall-capture-${name}";
      Group = "recall-capture-${name}";
      StateDirectory = "recall-capture-${name}";
      StateDirectoryMode = "0700";
      LoadCredential = "token:${source.tokenFile}";
      RuntimeDirectory = "recall-capture-${name}";
      RuntimeDirectoryMode = "0700";
      ExecStartPre = "${pkgs.coreutils}/bin/install -m 0600 %d/token %t/recall-capture-${name}/token";
      UMask = "0077";
      ProtectSystem = "strict";
      ProtectHome = true;
      PrivateTmp = true;
      PrivateDevices = true;
      NoNewPrivileges = true;
      RestrictSUIDSGID = true;
      ExecStart = pkgs.writeShellScript "recall-capture-${name}" ''
        exec ${collectorCfg.package}/bin/recall capture \
          --source-id ${shQuote source.sourceId} \
          --namespace ${shQuote source.namespace} \
          --collection ${shQuote source.collection} \
          --tool ${shQuote source.tool} \
          --policy ${shQuote source.policyPath} \
          --spool /var/lib/recall-capture-${name}/spool \
          --remote-url ${shQuote source.remoteUrl} --token-file "$RUNTIME_DIRECTORY/token" \
          --checkpoint /var/lib/recall-capture-${name}/checkpoint \
          --format ${shQuote source.format} \
          ${lib.optionalString (source.transcriptRoot != null) "--transcript-root ${shQuote source.transcriptRoot} "}${lib.optionalString source.directory "--directory "}${shQuote source.path}
      '';
    };
  }) collectorCfg.sources;
  collectorTimers = lib.mapAttrs' (name: source: lib.nameValuePair "recall-capture-${name}" {
    description = "Periodically capture ${name} into recall";
    wantedBy = [ "timers.target" ];
    timerConfig = {
      Unit = "recall-capture-${name}.service";
      OnBootSec = source.interval;
      OnUnitInactiveSec = source.interval;
    };
  }) collectorCfg.sources;
in
{
  options.services.recall-http = {
    enable = lib.mkEnableOption "the Recall authenticated HTTP service";

    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.system}.recall;
      defaultText = lib.literalExpression "inputs.recall.packages.\${pkgs.system}.recall";
      description = "Recall executable package to run.";
    };

    credentialsFile = lib.mkOption {
      type = lib.types.str;
      example = "/run/secrets/recall-credentials.json";
      description = ''
        External runtime path to a JSON credentials file. The file must be
        provisioned outside the Nix store; systemd loads it for the service.
      '';
    };

    address = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1:8080";
      description = "Loopback socket address for the HTTP service.";
    };

    dreamPreview = lib.mkOption {
      default = null;
      description = "Optional timer to preview one explicitly selected event; never applies a proposal.";
      type = lib.types.nullOr (lib.types.submodule {
        options = {
          interval = lib.mkOption { type = lib.types.str; default = "1d"; };
          collection = lib.mkOption { type = lib.types.str; };
          endpoint = lib.mkOption { type = lib.types.str; };
          namespace = lib.mkOption { type = lib.types.str; };
          sourceId = lib.mkOption { type = lib.types.str; };
          eventId = lib.mkOption { type = lib.types.str; };
          revision = lib.mkOption { type = lib.types.ints.positive; };
          maxTokens = lib.mkOption { type = lib.types.nullOr lib.types.ints.unsigned; default = null; };
          maxCostMicrousd = lib.mkOption { type = lib.types.nullOr lib.types.ints.unsigned; default = null; };
        };
      });
    };
  };

  options.services.recall-collector = {
    enable = lib.mkEnableOption "periodic capture from explicitly configured remote sources";
    package = lib.mkOption {
      type = lib.types.package;
      default = self.packages.${pkgs.system}.recall;
      defaultText = lib.literalExpression "inputs.recall.packages.\${pkgs.system}.recall";
      description = "Recall executable package to run.";
    };
    sources = lib.mkOption {
      default = { };
      description = "Explicitly authorized capture sources delivered to a remote Recall endpoint; each source runs under a dedicated system user and timer.";
      type = lib.types.attrsOf (lib.types.submodule {
        options = {
          path = lib.mkOption { type = externalPath; description = "Input file or explicitly enabled transcript directory, outside the Nix store."; };
          format = lib.mkOption { type = lib.types.enum [ "normalized" "omp" "claude" "claude-hook" "hermes" ]; description = "Input format accepted by recall capture."; };
          directory = lib.mkOption { type = lib.types.bool; default = false; description = "Reconcile direct JSONL children of an OMP or Claude transcript directory."; };
          transcriptRoot = lib.mkOption { type = lib.types.nullOr externalPath; default = null; description = "Absolute authorized agent transcript directory; required for claude-hook."; };
          sourceId = lib.mkOption { type = lib.types.str; description = "Authorized source identity."; };
          namespace = lib.mkOption { type = lib.types.str; description = "Event namespace."; };
          collection = lib.mkOption { type = lib.types.str; description = "Authorized collection name."; };
          tool = lib.mkOption { type = lib.types.str; description = "Tool identity checked by capture policy."; };
          policyPath = lib.mkOption { type = externalPath; description = "Required external capture policy JSON file."; };
          interval = lib.mkOption {
            type = lib.types.addCheck lib.types.str (value:
              builtins.match "(0*[1-9][0-9]*([.]?[0-9]+)?|0*[0-9]+[.]?[0-9]*[1-9][0-9]*)(us|ms|s|min|h|d|w|m|y)" value != null);
            description = "Positive systemd time span between captures.";
          };
          remoteUrl = lib.mkOption {
            type = lib.types.addCheck lib.types.str (value:
              builtins.match "https?://[^/@?#]+(/api/v1/ingest|/)?" value != null);
            description = "Remote Recall base URL for authenticated capture delivery.";
          };
          tokenFile = lib.mkOption { type = externalPath; description = "External bearer token file."; };
        };
      });
    };
  };

  config = lib.mkMerge [
    (lib.mkIf cfg.enable {
      assertions = [
        {
          assertion = cfg.credentialsFile != "/nix/store" && !(lib.hasPrefix "/nix/store/" cfg.credentialsFile);
          message = "services.recall-http.credentialsFile must not point into the Nix store.";
        }
        {
          assertion = loopbackAddress cfg.address;
          message = "services.recall-http.address must be a numeric IPv4 or IPv6 loopback address and port.";
        }
      ];
      users.groups.recall-http = { };
      users.users.recall-http = {
        isSystemUser = true;
        group = "recall-http";
        home = "/var/lib/recall-http";
        createHome = true;
        description = "Recall HTTP service";
      };

      systemd.services.recall-http = {
        description = "Recall authenticated HTTP service";
        wantedBy = [ "multi-user.target" ];
        after = [ "network.target" ];
        serviceConfig = {
          Type = "simple";
          User = "recall-http";
          Group = "recall-http";
          StateDirectory = "recall-http";
          StateDirectoryMode = "0700";
          WorkingDirectory = "/var/lib/recall-http";
          LoadCredential = "credentials.json:${cfg.credentialsFile}";
          RuntimeDirectory = "recall-http";
          RuntimeDirectoryMode = "0700";
          # LoadCredential controls directory access, but its file mode can be 0440.
          ExecStartPre = "${pkgs.coreutils}/bin/install -m 0600 %d/credentials.json %t/recall-http/credentials.json";
          Environment = [ "RECALL_DB_PATH=/var/lib/recall-http/memory.sqlite" ];
          ExecStart = "${cfg.package}/bin/recall serve --http ${cfg.address} --credentials %t/recall-http/credentials.json";
          RestartSec = "5s";
          NoNewPrivileges = true;
          PrivateTmp = true;
          PrivateDevices = true;
          ProtectHome = true;
          ProtectSystem = "strict";
          ProtectKernelTunables = true;
          ProtectKernelModules = true;
          ProtectControlGroups = true;
          RestrictAddressFamilies = [ "AF_INET" "AF_INET6" "AF_UNIX" ];
          LockPersonality = true;
          MemoryDenyWriteExecute = true;
          RestrictSUIDSGID = true;
          UMask = "0077";
        };
      };
    })
    (lib.mkIf (cfg.enable && dream != null) {
      systemd.services.recall-dream-preview = {
        description = "Generate a private Recall proposal for manual review";
        serviceConfig = {
          Type = "oneshot";
          User = "recall-http";
          Group = "recall-http";
          StateDirectory = "recall-dream-preview";
          StateDirectoryMode = "0700";
          Environment = [ "RECALL_DB_PATH=/var/lib/recall-http/memory.sqlite" ];
          UMask = "0077";
          ProtectHome = true;
          ProtectSystem = "strict";
          ReadWritePaths = [ "/var/lib/recall-http" ];
          PrivateTmp = true;
          NoNewPrivileges = true;
          ExecStart = pkgs.writeShellScript "recall-dream-preview" ''
            set -eu
            output="$STATE_DIRECTORY/proposal.json"
            # Never leave a previous draft looking current after a failed refresh.
            ${pkgs.coreutils}/bin/rm -f -- "$output"
            tmp="$(${pkgs.coreutils}/bin/mktemp "$STATE_DIRECTORY/.proposal.XXXXXX")"
            trap '${pkgs.coreutils}/bin/rm -f -- "$tmp"' EXIT
            ${cfg.package}/bin/recall dream --collection=${shQuote dream.collection} dry-run \
              --endpoint=${shQuote dream.endpoint} --namespace=${shQuote dream.namespace} \
              --source-id=${shQuote dream.sourceId} --event-id=${shQuote dream.eventId} \
              ${lib.optionalString (dream.maxTokens != null) "--max-tokens=${toString dream.maxTokens} "}${lib.optionalString (dream.maxCostMicrousd != null) "--max-cost-microusd=${toString dream.maxCostMicrousd} "}--revision=${toString dream.revision} > "$tmp"
            ${pkgs.coreutils}/bin/mv -T -- "$tmp" "$output"
          '';
        };
      };
      systemd.timers.recall-dream-preview = {
        wantedBy = [ "timers.target" ];
        timerConfig = { OnBootSec = dream.interval; OnUnitInactiveSec = dream.interval; };
      };
    })
    (lib.mkIf collectorCfg.enable {
      assertions = [
        {
          assertion = builtins.all (name: builtins.match "[a-zA-Z0-9_.-]{1,17}" name != null) (builtins.attrNames collectorCfg.sources);
          message = "services.recall-collector source names must contain 1 to 17 ASCII letters, digits, underscore, dot, or hyphen (so generated system users stay within 32 characters).";
        }
        {
          assertion = builtins.all (source: !source.directory || builtins.elem source.format [ "omp" "claude" ]) (builtins.attrValues collectorCfg.sources);
          message = "services.recall-collector directory sources require the omp or claude format.";
        }
        {
          assertion = builtins.all (source: (source.format == "claude-hook") == (source.transcriptRoot != null)) (builtins.attrValues collectorCfg.sources);
          message = "services.recall-collector requires transcriptRoot exactly for claude-hook sources.";
        }
      ];
      users.groups = lib.listToAttrs (map (name: lib.nameValuePair "recall-capture-${name}" { }) (builtins.attrNames collectorCfg.sources));
      users.users = lib.mapAttrs' (name: _: lib.nameValuePair "recall-capture-${name}" {
        isSystemUser = true;
        group = "recall-capture-${name}";
        home = "/var/empty";
        createHome = false;
        description = "Recall collector ${name}";
      }) collectorCfg.sources;
      systemd.services = collectorServices;
      systemd.timers = collectorTimers;
    })
  ];
}
