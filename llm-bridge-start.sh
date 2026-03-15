#!/bin/bash
# llm-bridge-start.sh — Demarre le pont SMS <-> LLM (Ollama)
# VERSION HOST-SIDE : tourne sur l'hote, pas dans le container
#
# Prerequis :
#   1. Ollama tourne : ollama serve (ou OLLAMA_HOST=0.0.0.0 ollama serve)
#   2. Modeles installes : ollama pull llama3.1 && ollama pull granite3.2
#   3. Container osmo-operator-1 running avec proto-smsc-daemon actif
#   4. MO log disponible dans /tmp/osmocom-logs/op1/mo-sms-op1.log
#
# Usage :
#   ./llm-bridge-start.sh                     (demarrage normal, op1)
#   ./llm-bridge-start.sh --check             (test connectivite Ollama)
#   ./llm-bridge-start.sh --operator-id 2     (operateur 2)

set -euo pipefail

GREEN='\033[0;32m'; CYAN='\033[0;36m'; YELLOW='\033[1;33m'
RED='\033[0;31m'; NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OPERATOR_ID="${OPERATOR_ID:-1}"
BRIDGE_CONF="${SCRIPT_DIR}/sms-llm-bridge.conf"
BRIDGE_SCRIPT="${SCRIPT_DIR}/sms-llm-bridge.py"
CONTAINER="osmo-operator-${OPERATOR_ID}"

# -- Parse args --
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check)
            python3 "$BRIDGE_SCRIPT" --config "$BRIDGE_CONF" --check
            exit $?
            ;;
        --operator-id)
            OPERATOR_ID="$2"
            CONTAINER="osmo-operator-${OPERATOR_ID}"
            shift 2
            ;;
        *)
            shift
            ;;
    esac
done

MO_LOG="/tmp/osmocom-logs/op${OPERATOR_ID}/mo-sms-op${OPERATOR_ID}.log"

# -- Verifications --
echo -e "${GREEN}╔══════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║  SMS <-> LLM Bridge (HOST-SIDE)              ║${NC}"
echo -e "${GREEN}║  Operateur ${OPERATOR_ID} — Container ${CONTAINER}    ║${NC}"
echo -e "${GREEN}╚══════════════════════════════════════════════╝${NC}"
echo ""

# Script Python existe ?
if [ ! -f "$BRIDGE_SCRIPT" ]; then
    echo -e "${RED}[ERREUR] $BRIDGE_SCRIPT introuvable${NC}"
    exit 1
fi

# Config existe ?
if [ ! -f "$BRIDGE_CONF" ]; then
    echo -e "${YELLOW}[WARN] Config absente ($BRIDGE_CONF), utilisation des defauts${NC}"
fi

# Container Docker running ?
echo -e "${CYAN}[1/4] Verification container Docker...${NC}"
if docker inspect "$CONTAINER" --format '{{.State.Running}}' 2>/dev/null | grep -q true; then
    echo -e "  ${GREEN}[OK]${NC} $CONTAINER running"
else
    echo -e "  ${RED}[FAIL]${NC} $CONTAINER non running!"
    echo -e "  ${YELLOW}Lancer: sudo ./start.sh${NC}"
    exit 1
fi

# Ollama accessible ?
echo -e "${CYAN}[2/4] Verification Ollama...${NC}"
if python3 "$BRIDGE_SCRIPT" --config "$BRIDGE_CONF" --check 2>/dev/null; then
    echo -e "  ${GREEN}[OK]${NC} Ollama accessible"
else
    echo -e "  ${YELLOW}[WARN] Ollama inaccessible -- le bridge demarrera quand meme${NC}"
    echo -e "  ${YELLOW}  Lancer: ollama serve${NC}"
fi

# proto-smsc-daemon actif dans le container ?
echo -e "${CYAN}[3/4] Verification proto-smsc-daemon...${NC}"
if docker exec "$CONTAINER" pgrep -f proto-smsc >/dev/null 2>&1; then
    echo -e "  ${GREEN}[OK]${NC} proto-smsc-daemon actif"
else
    echo -e "  ${YELLOW}[WARN] proto-smsc-daemon non detecte dans $CONTAINER${NC}"
fi

# MO log existe ?
echo -e "${CYAN}[4/4] Verification MO log...${NC}"
if [ -f "$MO_LOG" ]; then
    LINES=$(wc -l < "$MO_LOG")
    echo -e "  ${GREEN}[OK]${NC} $MO_LOG ($LINES lignes)"
else
    echo -e "  ${YELLOW}[WARN] $MO_LOG n'existe pas encore (sera cree au premier SMS)${NC}"
fi

# -- Lancer le bridge --
echo ""
echo -e "${GREEN}[START] Demarrage du bridge...${NC}"
echo -e "  MO log    : $MO_LOG"
echo -e "  Container : $CONTAINER"
echo -e "  Config    : $BRIDGE_CONF"
echo ""

exec python3 "$BRIDGE_SCRIPT" \
    --config "$BRIDGE_CONF" \
    --operator-id "$OPERATOR_ID" \
    --mo-log "$MO_LOG"
