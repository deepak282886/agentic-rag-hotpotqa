#!/usr/bin/env bash
# Pre-publish scan. Exits non-zero if anything must not be published is found in tracked files.
set -uo pipefail
ROOT=${1:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$ROOT" || exit 1
fail=0

files=$(git ls-files 2>/dev/null)
[ -z "$files" ] && files=$(find . -type f -not -path "./.git/*" -not -path "*/venv*/*" -not -path "*/__pycache__/*")

echo "== scanning $(echo "$files" | wc -l) files in $ROOT"

# 1. secret-shaped strings
hits=$(echo "$files" | xargs -r grep -nIE '(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)' 2>/dev/null)
if [ -n "$hits" ]; then echo "$hits" | head -20; echo "FAIL: secret-shaped string"; fail=1; else echo "ok  no secret-shaped strings"; fi

# 2. .env files anywhere (an .env.example is safe)
envs=$(echo "$files" | grep -E '(^|/)\.env($|\.)' | grep -vE '\.env\.(example|sample|template)$' || true)
if [ -n "$envs" ]; then echo "$envs"; echo "FAIL: .env file present"; fail=1; else echo "ok  no .env files"; fi

# 3. absolute host paths
paths=$(echo "$files" | xargs -r grep -nIE '([A-Za-z]:[/\\\\]+Users|/mnt/c/Users/[^/]+|Users__[a-z]+)' 2>/dev/null | grep -v -e 'examples/' -e 'scan_publish' )
if [ -n "$paths" ]; then echo "$paths" | head -20; echo "FAIL: absolute host path"; fail=1; else echo "ok  no absolute host paths"; fi

# 4. personal data
pers=$(echo "$files" | xargs -r grep -nIE '([A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail)\.[a-z]{2,}|\+91[ -]?[0-9]{10})' 2>/dev/null)
if [ -n "$pers" ]; then echo "$pers" | head -10; echo "FAIL: personal data"; fail=1; else echo "ok  no personal data"; fi

# 5. benchmark corpus / per-question dumps committed
big=$(echo "$files" | xargs -r ls -l 2>/dev/null | awk '$5 > 2000000 {print $5, $9}')
if [ -n "$big" ]; then echo "$big"; echo "FAIL: file over 2 MB tracked"; fail=1; else echo "ok  no tracked file over 2 MB"; fi

echo "== result: $([ $fail -eq 0 ] && echo CLEAN || echo BLOCKED)"
exit $fail
