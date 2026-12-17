#!/bin/sh
# Static half of the NVIDIA build's check: every URL and host name in its shared libraries
# (strings), the words that usually mean telemetry, and every network call in its Python code.
#   usage: scan.sh <site> <report dir>
set -eu
site=$1; out=$2
mkdir -p "$out"
find "$site" -name '*.so*' -type f | sort > "$out/libraries.txt"
: > "$out/urls.txt"
while read -r lib; do
    strings -n 6 "$lib" | grep -Eo '(https?|wss?|ftp)://[A-Za-z0-9._~:/?#@!$&+,;=%-]+' | sed "s|^|$(basename "$lib")	|" >> "$out/urls.txt" || true
done < "$out/libraries.txt"
cut -f2 "$out/urls.txt" | sed -E 's|^[a-z]+://([^/:?#]+).*|\1|' | sort | uniq -c | sort -rn > "$out/hosts.txt"
: > "$out/words.txt"
while read -r lib; do
    strings -n 6 "$lib" | grep -Eio '[a-z_]*(telemetry|analytics|crashreport|sentry|phone.?home|usage.?stat|metrics.?upload)[a-z_]*' \
        | sort -u | sed "s|^|$(basename "$lib")	|" >> "$out/words.txt" || true
done < "$out/libraries.txt"
grep -rlE --include='*.py' '\b(urllib|urlopen|http\.client|requests\.|socket\.|httpx|aiohttp)' "$site" \
    | grep -v '/torch/' | sort > "$out/python-network.txt" || true
echo "$(wc -l < "$out/libraries.txt") libraries, $(cut -f2 "$out/urls.txt" | sort -u | wc -l) distinct URLs, $(wc -l < "$out/hosts.txt") hosts, $(wc -l < "$out/words.txt") telemetry-like words, $(wc -l < "$out/python-network.txt") Python files outside torch naming network modules"
