#!/usr/bin/env bash
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

PASS=0
FAIL=0

log_pass() {
    echo -e "${GREEN}✓${NC} $1"
    PASS=$((PASS + 1))
}

log_fail() {
    echo -e "${RED}✗${NC} $1"
    FAIL=$((FAIL + 1))
}

section() {
    echo ""
    echo "== $1 =="
}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

section "1. Critical File Existence"

REQUIRED_FILES=(
    "docker-compose.yml"
    "backend/Dockerfile"
    "frontend/Dockerfile"
    "backend/api/requirements.txt"
    "frontend/requirements.txt"
    "backend/api/main.py"
    "frontend/app.py"
    "data/Telco-Customer-Churn.csv"
    "postgres/create_schema.sql"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        log_pass "$file exists"
    else
        log_fail "$file MISSING"
    fi
done

section "2. Python Syntax Check"

check_python_syntax() {
    local dir="$1"
    shopt -s nullglob
    for pyfile in $(find "$dir" -name "*.py" -type f); do
        if python3 -m py_compile "$pyfile" 2>/dev/null; then
            log_pass "$pyfile"
        else
            log_fail "$pyfile has syntax errors"
        fi
    done
    shopt -u nullglob
}

check_python_syntax "backend"
check_python_syntax "frontend"

section "3. Requirements Format Validation"

validate_requirements() {
    local req_file="$1"
    if [ ! -f "$req_file" ]; then
        log_fail "$req_file not found"
        return 1
    fi

    local invalid=0
    while IFS= read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        line="$(echo "$line" | xargs)"
        [ -z "$line" ] && continue
        if ! [[ "$line" =~ ^[a-zA-Z0-9_.-]+(\[.*\])?([<>=!~].+)?$ ]]; then
            log_fail "Invalid line in $req_file: '$line'"
            invalid=1
        fi
    done < "$req_file"

    if [ "$invalid" -eq 0 ]; then
        log_pass "$req_file format valid"
    fi
}

validate_requirements "backend/api/requirements.txt"
validate_requirements "frontend/requirements.txt"

section "4. Docker Compose Validation"

if command -v docker-compose &> /dev/null; then
    if docker-compose -f docker-compose.yml config --quiet 2>&1; then
        log_pass "docker-compose.yml valid"
    else
        log_fail "docker-compose.yml has errors"
    fi
elif command -v docker &> /dev/null; then
    if docker compose -f docker-compose.yml config --quiet 2>&1; then
        log_pass "docker-compose.yml valid"
    else
        log_fail "docker-compose.yml has errors"
    fi
else
    if python3 -c "
import re
with open('docker-compose.yml', 'r') as f:
    content = f.read()
if not content.strip(): exit(1)
for key in ['version', 'services']:
    if not re.search(rf'^{key}\s*:', content, re.MULTILINE): exit(1)
if not re.search(r'postgres:|backend:|frontend:', content, re.MULTILINE): exit(1)
" 2>&1; then
        log_pass "docker-compose.yml basic validation passed"
    else
        log_fail "docker-compose.yml validation failed"
    fi
fi

section "5. Dependencies Install Check"

CHECK_INSTALL="${CHECK_INSTALL:-false}"

if [ "$CHECK_INSTALL" = "true" ]; then
    install_deps() {
        local req_file="$1"
        local name="$2"
        if [ ! -f "$req_file" ]; then
            log_fail "$req_file not found"
            return 1
        fi
        echo "Installing $name dependencies..."
        if python3 -m pip install --quiet -r "$req_file" 2>&1; then
            log_pass "$name dependencies installed successfully"
        else
            log_fail "$name dependencies failed to install"
        fi
    }

    install_deps "backend/api/requirements.txt" "backend"
    install_deps "frontend/requirements.txt" "frontend"
else
    echo "Skipping dependency install (use CHECK_INSTALL=true to enable)"
fi

echo ""
echo "Result: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ] && exit 0 || exit 1
