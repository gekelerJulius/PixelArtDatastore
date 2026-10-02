#!/usr/bin/env bash
# Restart the review UI on the current code. Run it after editing browse.py:
# the server holds the HTML in the process, so a reload in the browser re-serves
# the *old* view and the change looks like it did not work. app.css, label.js
# and pair.js are read off disk per request by `static()` and need only a
# reload - but the html around them does not, so anything that touches both
# still wants this.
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
# PAD_DEVICE=cpu: "by meaning" on /images loads pixel_nouns for its text tower,
# and on the card it would sit beside the pipeline's model (embed loads with
# fallback=False). One phrase on the CPU is a fraction of a second.
./gpu-job.sh browse env PAD_DEVICE=cpu .venv/bin/python -m pad browse "$@"
sleep 2
tail -3 logs/pad-job-browse.log
