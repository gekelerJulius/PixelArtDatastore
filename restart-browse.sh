#!/usr/bin/env bash
# Restart the review UI on the current code. Run it after editing browse.py or
# app.css: the server holds the page in the process (the HTML, the CSS and the
# JS are all built by `pad browse`, and `static()` reads the stylesheet once),
# so a reload in the browser re-serves the *old* view and the change looks like
# it did not work.
#
#   ./restart-browse.sh              # localhost only
#   ./restart-browse.sh --host 0.0.0.0   # ...and the LAN, for a phone
#
# gpu-job.sh does the detaching, for the reason written there: a plain
# background child dies with the shell that started it.
set -eu
cd "$(dirname "$0")"
systemctl --user stop pad-job-browse.scope 2>/dev/null || true
# the scope leaves on SIGTERM, but the port is only free once the process is
# actually gone - restarting into "Address already in use" is the whole failure
# this loop exists to avoid.
for _ in $(seq 20); do
    systemctl --user is-active --quiet pad-job-browse.scope || break
    sleep 0.2
done
# the LAN by default: labelling is done from the phone. serve() prints the
# warning about that - it serves files by path and has no auth.
[ $# -gt 0 ] || set -- --host 0.0.0.0
./gpu-job.sh browse .venv/bin/python -m pad browse "$@"
sleep 2
tail -3 logs/pad-job-browse.log
