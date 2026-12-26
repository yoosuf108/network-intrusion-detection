#!/bin/sh
# Mac/Linux: first run installs everything, later runs just start the site.
cd "$(dirname "$0")" || exit 1
for py in python3.13 python3.12 python3.14 python3; do command -v "$py" >/dev/null && break; done
"$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))' || { echo "Install Python 3.12 or newer from python.org first."; exit 1; }
[ -d myenv ] || "$py" -m venv myenv
[ -f myenv/ready ] || { ./myenv/bin/pip install -r requirements.txt && touch myenv/ready; } || exit 1
exec ./myenv/bin/python app.py
