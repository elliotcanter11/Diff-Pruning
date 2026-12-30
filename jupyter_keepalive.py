#!/usr/bin/env python3
"""Standalone keep-alive daemon for JupyterHub / Jupyter Server.
Pings both the local single-user ServerApp and the central JupyterHub
to guarantee that jupyterhub-idle-culler never cancels the Slurm container.
"""

import os
import sys
import time
import json
import datetime
import urllib.request

INTERVAL = 30  # seconds

def main():
    token = os.environ.get("JUPYTERHUB_API_TOKEN")
    hub_url = os.environ.get("JUPYTERHUB_ACTIVITY_URL")
    service_url = os.environ.get("JUPYTERHUB_SERVICE_URL")
    server_name = os.environ.get("JUPYTERHUB_SERVER_NAME", "")

    if not token or (not hub_url and not service_url):
        print("[KeepAlive] Error: Not running inside JupyterHub (missing env vars).", file=sys.stderr)
        sys.exit(1)

    local_api_url = None
    if service_url:
        local_api_url = service_url.replace("0.0.0.0", "127.0.0.1").rstrip("/") + "/api/status"

    print(f"[KeepAlive] Starting keep-alive daemon (interval={INTERVAL}s)...", flush=True)

    while True:
        now_iso = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1. Ping local ServerApp so internal web_app.last_activity() advances
        if local_api_url:
            try:
                req = urllib.request.Request(
                    local_api_url,
                    headers={"Authorization": f"token {token}"},
                    method="GET",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    pass
            except Exception as e:
                print(f"[KeepAlive] Local ping warning: {e}", file=sys.stderr, flush=True)

        # 2. Ping central Hub with server activity payload
        if hub_url:
            try:
                payload = json.dumps({
                    "servers": {
                        server_name: {
                            "last_activity": now_iso
                        }
                    },
                    "last_activity": now_iso,
                }).encode("utf-8")
                req = urllib.request.Request(
                    hub_url,
                    data=payload,
                    headers={
                        "Authorization": f"token {token}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    pass
            except Exception as e:
                print(f"[KeepAlive] Hub ping warning: {e}", file=sys.stderr, flush=True)

        time.sleep(INTERVAL)

if __name__ == "__main__":
    main()
