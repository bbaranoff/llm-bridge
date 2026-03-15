#!/usr/bin/env python3
"""
sms-llm-bridge.py — Pont SMS <-> LLM (Ollama)

VERSION HOST-SIDE : tourne sur l'hote Linux, pas dans le container.
  - Lit les MO logs depuis /tmp/osmocom-logs/opN/mo-sms-opN.log
  - Injecte les MT SMS via docker exec
  - Appelle Ollama sur localhost:11434
  - Decode les TPDU via docker exec sms-pdu-decode (fallback GSM-7 Python)

Architecture :
    MS envoie SMS -> proto-smsc-daemon (MO log sur hote via bind mount)
                  -> sms-llm-bridge.py (ce script, sur l'hote)
                  -> Ollama API localhost (llama3.1 / granite3.2 / ...)
                  -> docker exec proto-smsc-sendmt (MT SMS -> MS)

Usage :
    python3 sms-llm-bridge.py --config sms-llm-bridge.conf --operator-id 1
    python3 sms-llm-bridge.py --config sms-llm-bridge.conf --operator-id 1 \
        --mo-log /tmp/osmocom-logs/op1/mo-sms-op1.log
    python3 sms-llm-bridge.py --config sms-llm-bridge.conf --check
"""

import os
import sys
import json
import time
import signal
import logging
import argparse
import threading
import subprocess
import urllib.request
import urllib.error
from pathlib import Path
from typing import Optional, Dict, List

# ===========================================================================
# Configuration
# ===========================================================================

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 120
DEFAULT_MAX_TOKENS = 256
DEFAULT_MAX_SMS_CHARS = 160
DEFAULT_MAX_PARTS = 3
MO_LOG_POLL_INTERVAL = 0.5
DEFAULT_CONTAINER = "osmo-operator-1"
DEFAULT_SC_ADDRESS = "19990011444"
DEFAULT_SENDMT_SOCKET = "/tmp/sendmt_socket"
CONVERSATION_TTL = 3600  # 1h sans message -> reset contexte
MAX_HISTORY = 10  # max messages en contexte

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [LLM-BRIDGE] %(levelname)s %(message)s',
    datefmt='%H:%M:%S'
)
log = logging.getLogger("sms-llm-bridge")


# ===========================================================================
# Config Parser
# ===========================================================================

class BridgeConfig:
    def __init__(self, config_path: str):
        self.ollama_host = DEFAULT_OLLAMA_HOST
        self.timeout = DEFAULT_TIMEOUT
        self.max_tokens = DEFAULT_MAX_TOKENS
        self.max_sms_chars = DEFAULT_MAX_SMS_CHARS
        self.multi_part = True
        self.max_parts = DEFAULT_MAX_PARTS
        self.prefix = ""
        self.models: Dict[str, str] = {}           # msisdn -> model
        self.system_prompts: Dict[str, str] = {}    # model -> prompt
        self.default_system_prompt = (
            "Tu es un assistant accessible par SMS. "
            "Reponds de maniere concise (max 160 caracteres). "
            "Pas de markdown, pas de listes. Texte brut uniquement."
        )
        # Docker section (host-side)
        self.container = DEFAULT_CONTAINER
        self.sc_address = DEFAULT_SC_ADDRESS
        self.sendmt_socket = DEFAULT_SENDMT_SOCKET
        self._load(config_path)

    def _load(self, path: str):
        section = None
        try:
            with open(path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if line.startswith('[') and line.endswith(']'):
                        section = line[1:-1].lower()
                        continue
                    if '=' not in line:
                        continue

                    key, val = line.split('=', 1)
                    key = key.strip()
                    val = val.split('#')[0].strip()

                    if section == 'ollama':
                        if key == 'host':
                            self.ollama_host = val
                        elif key == 'timeout':
                            self.timeout = int(val)
                        elif key == 'max_tokens':
                            self.max_tokens = int(val)

                    elif section == 'sms':
                        if key == 'max_response_chars':
                            self.max_sms_chars = int(val)
                        elif key == 'multi_part':
                            self.multi_part = val.lower() in ('true', '1', 'yes')
                        elif key == 'max_parts':
                            self.max_parts = int(val)
                        elif key == 'prefix':
                            self.prefix = val

                    elif section == 'models':
                        self.models[key] = val

                    elif section == 'system_prompts':
                        if key == 'default':
                            self.default_system_prompt = val
                        else:
                            self.system_prompts[key] = val

                    elif section == 'docker':
                        if key == 'container':
                            self.container = val
                        elif key == 'sc_address':
                            self.sc_address = val
                        elif key == 'sendmt_socket':
                            self.sendmt_socket = val

        except FileNotFoundError:
            log.warning(f"Config not found: {path}, using defaults")

    def get_model(self, msisdn: str) -> Optional[str]:
        """Retourne le nom du modele pour ce MSISDN, ou None."""
        clean = msisdn.lstrip('+')
        if clean in self.models:
            model_spec = self.models[clean]
            return model_spec.split(':')[0] if ':' in model_spec and '/' in model_spec else model_spec
        return None

    def get_system_prompt(self, msisdn: str) -> str:
        """Retourne le system prompt pour ce MSISDN/modele."""
        clean = msisdn.lstrip('+')
        model_spec = self.models.get(clean, "")

        if ':' in model_spec and '/' in model_spec.split(':', 1)[1]:
            prompt_path = model_spec.split(':', 1)[1]
            try:
                return Path(prompt_path).read_text().strip()
            except FileNotFoundError:
                log.warning(f"Prompt file not found: {prompt_path}")

        model_name = self.get_model(msisdn)
        if model_name and model_name in self.system_prompts:
            return self.system_prompts[model_name]

        return self.default_system_prompt

    def is_llm_endpoint(self, msisdn: str) -> bool:
        return self.get_model(msisdn) is not None


# ===========================================================================
# Ollama Client
# ===========================================================================

class OllamaClient:
    def __init__(self, config: BridgeConfig):
        self.config = config
        self.base_url = config.ollama_host.rstrip('/')

    def chat(self, model: str, messages: List[Dict], system: str = "") -> str:
        """Appelle Ollama /api/chat et retourne la reponse texte."""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": self.config.max_tokens,
            }
        }

        if system:
            payload["messages"] = [{"role": "system", "content": system}] + messages

        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            url, data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        try:
            log.info(f"-> Ollama {model} ({len(messages)} msg, system={len(system)}c)")
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                result = json.loads(resp.read().decode('utf-8'))
                content = result.get("message", {}).get("content", "")
                log.info(f"<- Ollama {model}: {len(content)} chars")
                return content.strip()

        except urllib.error.URLError as e:
            log.error(f"Ollama connection failed: {e}")
            return "[Erreur: LLM inaccessible]"
        except TimeoutError:
            log.error(f"Ollama timeout ({self.config.timeout}s)")
            return "[Erreur: timeout LLM]"
        except Exception as e:
            log.error(f"Ollama error: {e}")
            return f"[Erreur: {str(e)[:80]}]"

    def check_health(self) -> bool:
        try:
            url = f"{self.base_url}/api/tags"
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                models = [m.get("name", "") for m in data.get("models", [])]
                log.info(f"Ollama OK -- {len(models)} modeles: {', '.join(models[:5])}")
                return True
        except Exception as e:
            log.error(f"Ollama health check failed: {e}")
            return False

    def list_models(self) -> List[str]:
        try:
            url = f"{self.base_url}/api/tags"
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode('utf-8'))
                return [m.get("name", "") for m in data.get("models", [])]
        except Exception:
            return []


# ===========================================================================
# Conversation Manager -- historique par IMSI
# ===========================================================================

class ConversationManager:
    """Maintient l'historique de conversation par IMSI+modele."""

    def __init__(self):
        self._conversations: Dict[str, Dict] = {}
        self._lock = threading.Lock()

    def _key(self, imsi: str, model: str) -> str:
        return f"{imsi}:{model}"

    def add_user_message(self, imsi: str, model: str, text: str) -> List[Dict]:
        key = self._key(imsi, model)
        with self._lock:
            if key not in self._conversations:
                self._conversations[key] = {
                    "messages": [],
                    "last_activity": time.time()
                }

            conv = self._conversations[key]

            if time.time() - conv["last_activity"] > CONVERSATION_TTL:
                log.info(f"Conversation reset (TTL): {key}")
                conv["messages"] = []

            conv["messages"].append({"role": "user", "content": text})
            conv["last_activity"] = time.time()

            if len(conv["messages"]) > MAX_HISTORY * 2:
                conv["messages"] = conv["messages"][-MAX_HISTORY * 2:]

            return list(conv["messages"])

    def add_assistant_message(self, imsi: str, model: str, text: str):
        key = self._key(imsi, model)
        with self._lock:
            if key in self._conversations:
                self._conversations[key]["messages"].append(
                    {"role": "assistant", "content": text}
                )

    def reset(self, imsi: str, model: str = ""):
        with self._lock:
            if model:
                key = self._key(imsi, model)
                self._conversations.pop(key, None)
            else:
                to_remove = [k for k in self._conversations if k.startswith(f"{imsi}:")]
                for k in to_remove:
                    del self._conversations[k]

    def stats(self) -> Dict:
        with self._lock:
            return {
                "active_conversations": len(self._conversations),
                "total_messages": sum(
                    len(c["messages"]) for c in self._conversations.values()
                )
            }


# ===========================================================================
# SMS MT Injection -- via docker exec (HOST-SIDE)
# ===========================================================================

def split_sms(text: str, max_chars: int = 160, max_parts: int = 3) -> List[str]:
    """Decoupe un texte long en SMS de max_chars."""
    if len(text) <= max_chars:
        return [text]

    # Reserve espace header "(N/N) " = 6-7 chars
    header_reserve = len(f"({max_parts}/{max_parts}) ")
    usable = max_chars - header_reserve

    # Premier pass : decouper en chunks sans header
    chunks = []
    remaining = text
    while remaining and len(chunks) < max_parts:
        if len(remaining) <= usable:
            chunks.append(remaining)
            remaining = ""
        else:
            cut = remaining[:usable].rfind(' ')
            if cut < usable // 2:
                cut = usable
            chunks.append(remaining[:cut])
            remaining = remaining[cut:].lstrip()

    # Si 1 seul chunk, pas besoin de header
    if len(chunks) == 1:
        return chunks

    # Deuxieme pass : ajouter les headers avec le vrai total
    total = len(chunks)
    return [f"({i+1}/{total}) {chunk}" for i, chunk in enumerate(chunks)]

# Dans sms-llm-bridge.py, juste avant inject_mt_sms

GSM7_VALID = set(
    "@£$¥èéùìòÇ\nØø\rÅå"
    "Δ_ΦΓΛΩΠΨΣΘΞ ÆæßÉ"
    " !\"#¤%&'()*+,-./"
    "0123456789:;<=>?"
    "¡ABCDEFGHIJKLMNO"
    "PQRSTUVWXYZÄÖÑÜÅ"
    "¿abcdefghijklmno"
    "pqrstuvwxyzäöñüà"
)

GSM7_REPLACE = {
    'à': 'a', 'â': 'a', 'ä': 'a', 'á': 'a',
    'ê': 'e', 'ë': 'e', 'é': 'e', 'è': 'e',
    'î': 'i', 'ï': 'i', 'í': 'i', 'ì': 'i',
    'ô': 'o', 'ö': 'o', 'ó': 'o', 'ò': 'o',
    'û': 'u', 'ü': 'u', 'ú': 'u', 'ù': 'u',
    'ç': 'c', 'ñ': 'n',
    '\u2019': "'", '\u2018': "'",  # smart quotes
    '\u201c': '"', '\u201d': '"',
    '\u2013': '-', '\u2014': '-',  # dashes
    '\u2026': '...', '\u00ab': '"', '\u00bb': '"',
    '\u2022': '-',  # bullet
}
import unicodedata

def sanitize_gsm7(text: str) -> str:
    """Translitere en ASCII pur pour compatibilite sms-encode-text."""
    # Decompose unicode (e.g. é -> e + combining accent), garde la base
    nfkd = unicodedata.normalize('NFKD', text)
    ascii_text = nfkd.encode('ascii', 'ignore').decode('ascii')
    # Nettoyer les caracteres de controle sauf \n
    out = []
    for ch in ascii_text:
        if ch == '\n':
            out.append(' ')
        elif 32 <= ord(ch) < 127:
            out.append(ch)
    return ''.join(out).strip()

def inject_mt_sms(dest_imsi: str, text: str, from_number: str,
                  sc_address: str, container: str = DEFAULT_CONTAINER,
                  sendmt_socket: str = DEFAULT_SENDMT_SOCKET) -> bool:
    try:
        text = sanitize_gsm7(text)  # <-- ajouter ici
        if not text:
            log.error("MT text empty after GSM-7 sanitize")
            return False
        safe_msg = text.replace("'", "'\\''")
        cmd = (
            f"docker exec {container} bash -c \""
            f"sms-encode-text '{safe_msg}' "
            f"| gen-sms-deliver-pdu {from_number} "
            f"| proto-smsc-sendmt {sc_address} {dest_imsi} {sendmt_socket}\""
        )
        log.debug(f"MT cmd: {cmd[:120]}...")
        result = subprocess.run(cmd, shell=True, capture_output=True,
                                text=True, timeout=15)
        if result.returncode == 0:
            log.info(f"MT SMS -> IMSI {dest_imsi}: {text[:50]}...")
            return True
        else:
            log.error(f"MT inject failed (rc={result.returncode}): {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        log.error("MT inject timeout (15s)")
        return False
    except Exception as e:
        log.error(f"MT inject error: {e}")
        return False


# ===========================================================================
# TPDU Parser -- decode via docker exec ou fallback GSM-7 Python
# ===========================================================================

def decode_bcd_number(hex_bytes: bytes, num_digits: int) -> str:
    number = ""
    for byte in hex_bytes:
        lo = byte & 0x0F
        hi = (byte >> 4) & 0x0F
        if lo <= 9:
            number += str(lo)
        if hi <= 9 and len(number) < num_digits:
            number += str(hi)
    return number[:num_digits]


GSM7_BASIC = (
    "@\u00a3$\u00a5\u00e8\u00e9\u00f9\u00ec\u00f2\u00c7\n\u00d8\u00f8\r\u00c5\u00e5"
    "\u0394_\u03a6\u0393\u039b\u03a9\u03a0\u03a8\u03a3\u0398\u039e\x1b\u00c6\u00e6\u00df\u00c9"
    " !\"#\u00a4%&'()*+,-./"
    "0123456789:;<=>?"
    "\u00a1ABCDEFGHIJKLMNO"
    "PQRSTUVWXYZ\u00c4\u00d6\u00d1\u00dc\u00a7"
    "\u00bfabcdefghijklmno"
    "pqrstuvwxyz\u00e4\u00f6\u00f1\u00fc\u00e0"
)


def decode_gsm7(data: bytes, num_chars: int) -> str:
    chars = []
    for i in range(num_chars):
        byte_offset = (i * 7) // 8
        bit_offset = (i * 7) % 8
        if byte_offset >= len(data):
            break
        val = (data[byte_offset] >> bit_offset) & 0x7F
        if bit_offset > 1 and byte_offset + 1 < len(data):
            val = ((data[byte_offset] >> bit_offset) |
                   (data[byte_offset + 1] << (8 - bit_offset))) & 0x7F
        if val < len(GSM7_BASIC):
            chars.append(GSM7_BASIC[val])
        else:
            chars.append('?')
    return ''.join(chars)


def extract_text_via_docker(tpdu_hex: str, container: str) -> str:
    """Decode le texte du TPDU via docker exec sms-pdu-decode."""
    try:
        cmd = (
            f"docker exec {container} bash -c "
            f"\"echo '{tpdu_hex}' | sms-pdu-decode -n\""
        )
        result = subprocess.run(cmd, shell=True, capture_output=True,
                                text=True, timeout=5)
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            text_lines = []
            found = False
            for line in lines:
                if found and line.strip():
                    text_lines.append(line)
                if line.strip().startswith('Length:'):
                    found = True
            if text_lines:
                return '\n'.join(text_lines).strip()
    except (subprocess.TimeoutExpired, Exception) as e:
        log.debug(f"docker sms-pdu-decode failed: {e}")
    return ""


def extract_text_fallback_gsm7(tpdu_hex: str) -> str:
    """Fallback: decode GSM-7 en Python pur."""
    try:
        data = bytes.fromhex(tpdu_hex.strip())
        if len(data) < 4:
            return ""
        first = data[0]
        if (first & 0x03) != 0x01:
            return ""
        # MR byte at [1]
        da_len = data[2]
        da_bytes = (da_len + 1) // 2
        offset = 4 + da_bytes  # skip first + MR + DA_len + DA_TOA + DA_digits
        if offset < len(data):
            offset += 1  # PID
        if offset < len(data):
            dcs = data[offset]
            offset += 1
        else:
            return ""
        # VP field
        vpf = (first >> 3) & 0x03
        if vpf == 2 and offset < len(data):
            offset += 1  # VP relative
        elif vpf in (1, 3) and offset + 7 <= len(data):
            offset += 7  # VP absolute/enhanced
        if offset < len(data):
            udl = data[offset]
            offset += 1
            if offset < len(data):
                return decode_gsm7(data[offset:], udl)
    except Exception:
        pass
    return ""


def extract_text_from_tpdu(tpdu_hex: str, container: str) -> str:
    """Essaie docker exec sms-pdu-decode, puis fallback GSM-7 Python."""
    text = extract_text_via_docker(tpdu_hex, container)
    if text:
        return text
    return extract_text_fallback_gsm7(tpdu_hex)


def parse_sms_submit_dest(tpdu_hex: str) -> str:
    """Extrait le numero de destination d'un SMS-SUBMIT TPDU."""
    try:
        data = bytes.fromhex(tpdu_hex.strip())
        if len(data) < 4:
            return ""
        if (data[0] & 0x03) != 0x01:
            return ""
        da_len = data[2]
        da_bytes = (da_len + 1) // 2
        if len(data) < 4 + da_bytes:
            return ""
        return decode_bcd_number(data[4:4 + da_bytes], da_len)
    except Exception:
        return ""


# ===========================================================================
# MO Log Parser
# ===========================================================================

class MOEntry:
    def __init__(self, container: str = DEFAULT_CONTAINER):
        self.imsi = ""
        self.sender_number = ""
        self.tpdu_hex = ""
        self._container = container

    @property
    def dest_number(self) -> str:
        return parse_sms_submit_dest(self.tpdu_hex)

    @property
    def text(self) -> str:
        return extract_text_from_tpdu(self.tpdu_hex, self._container)


def parse_mo_block(lines: list, container: str = DEFAULT_CONTAINER) -> Optional[MOEntry]:
    entry = MOEntry(container)
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("IMSI:"):
            entry.imsi = line.split(":", 1)[1].strip()
        elif line.startswith("SM-RP-OA:"):
            parts = line.split()
            if parts:
                entry.sender_number = parts[-1]
        elif all(c in "0123456789abcdefABCDEF" for c in line) and len(line) >= 4:
            entry.tpdu_hex = line
    if entry.imsi and entry.tpdu_hex:
        return entry
    return None


# ===========================================================================
# Bridge Core
# ===========================================================================

class SMSLLMBridge:
    def __init__(self, config: BridgeConfig, operator_id: str):
        self.config = config
        self.operator_id = operator_id
        self.sc_address = config.sc_address or f"1999001{operator_id}444"
        self.container = config.container
        self.sendmt_socket = config.sendmt_socket
        self.ollama = OllamaClient(config)
        self.conversations = ConversationManager()
        self.running = True
        self._stats = {"received": 0, "responded": 0, "errors": 0}

    def _inject(self, dest_imsi: str, text: str, from_number: str) -> bool:
        """Wrapper injection MT avec les params du bridge."""
        return inject_mt_sms(
            dest_imsi, text, from_number,
            self.sc_address, self.container, self.sendmt_socket
        )

    def handle_mo_sms(self, entry: MOEntry):
        """Traite un SMS MO destine a un endpoint LLM."""
        dest = entry.dest_number
        model = self.config.get_model(dest)
        if not model:
            return

        sender = entry.sender_number
        text = entry.text
        imsi = entry.imsi

        if not text:
            log.warning(f"SMS vide depuis {sender} -> {dest}")
            return

        self._stats["received"] += 1
        log.info(f"SMS LLM: {sender} -> {dest} ({model}): {text[:80]}")

        # Commandes speciales
        if text.strip().lower() in ("/reset", "/clear", "/new"):
            self.conversations.reset(imsi, model)
            self._inject(imsi, "Conversation reinitialisee.", dest)
            return

        if text.strip().lower() in ("/help", "/aide"):
            help_text = (
                f"SMS->{model}. Envoyez votre question. "
                f"/reset=nouvelle conv, /stats=infos, /models=liste"
            )
            self._inject(imsi, help_text, dest)
            return

        if text.strip().lower() == "/stats":
            stats = self.conversations.stats()
            stats_text = (
                f"Recus:{self._stats['received']} "
                f"Repondus:{self._stats['responded']} "
                f"Erreurs:{self._stats['errors']} "
                f"Conv:{stats['active_conversations']}"
            )
            self._inject(imsi, stats_text, dest)
            return

        if text.strip().lower() == "/models":
            models = self.ollama.list_models()
            models_text = "Modeles: " + ", ".join(models[:8]) if models else "Ollama inaccessible"
            self._inject(imsi, models_text[:160], dest)
            return

        # Construire le contexte de conversation
        system_prompt = self.config.get_system_prompt(dest)
        messages = self.conversations.add_user_message(imsi, model, text)

        # Appel LLM (dans un thread pour ne pas bloquer le watcher)
        thread = threading.Thread(
            target=self._process_llm_response,
            args=(imsi, sender, dest, model, messages, system_prompt),
            daemon=True
        )
        thread.start()

    def _process_llm_response(self, imsi: str, sender: str, dest: str,
                               model: str, messages: List[Dict], system: str):
        """Thread: appelle Ollama et envoie la reponse en SMS."""
        try:
            response = self.ollama.chat(model, messages, system)

            if not response:
                response = "[Pas de reponse du LLM]"
                self._stats["errors"] += 1

            self.conversations.add_assistant_message(imsi, model, response)

            if self.config.prefix:
                response = f"{self.config.prefix} {response}"

            if self.config.multi_part:
                parts = split_sms(response, self.config.max_sms_chars,
                                  self.config.max_parts)
            else:
                parts = [response[:self.config.max_sms_chars]]

            for i, part in enumerate(parts):
                success = self._inject(imsi, part, dest)
                if success:
                    self._stats["responded"] += 1
                else:
                    self._stats["errors"] += 1
                if i < len(parts) - 1:
                    time.sleep(1)

            log.info(f"LLM -> {sender}: {len(parts)} SMS ({len(response)} chars)")

        except Exception as e:
            log.error(f"LLM processing error: {e}")
            self._stats["errors"] += 1
            self._inject(imsi, f"[Erreur: {str(e)[:100]}]", dest)


# ===========================================================================
# MO Log Watcher
# ===========================================================================

class LLMLogWatcher(threading.Thread):
    def __init__(self, log_path: str, bridge: SMSLLMBridge):
        super().__init__(daemon=True)
        self.log_path = log_path
        self.bridge = bridge
        self.running = True
        self._position = 0

    def run(self):
        log.info(f"Watching MO log: {self.log_path}")

        while self.running and not Path(self.log_path).exists():
            log.info(f"Waiting for MO log: {self.log_path}")
            time.sleep(2)
        if not self.running:
            return

        # Se positionner a la fin (ignorer les anciens SMS)
        with open(self.log_path, 'r') as f:
            f.seek(0, 2)
            self._position = f.tell()

        log.info(f"MO watcher started (pos={self._position})")

        while self.running:
            try:
                self._poll()
            except Exception as e:
                log.error(f"Watcher error: {e}")
            time.sleep(MO_LOG_POLL_INTERVAL)

    def _poll(self):
        try:
            with open(self.log_path, 'r') as f:
                f.seek(self._position)
                new_data = f.read()
                self._position = f.tell()
        except FileNotFoundError:
            return

        if not new_data:
            return

        # Parser les blocs MO
        blocks = []
        current = []
        for line in new_data.split('\n'):
            if "Rx MO SM" in line and current:
                blocks.append(current)
                current = [line]
            else:
                current.append(line)
        if current:
            blocks.append(current)

        for block in blocks:
            entry = parse_mo_block(block, self.bridge.container)
            if not entry:
                continue

            dest = entry.dest_number
            if self.bridge.config.is_llm_endpoint(dest):
                log.info(f"MO intercepte: {entry.sender_number} -> {dest}")
                self.bridge.handle_mo_sms(entry)


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description='SMS <-> LLM Bridge (Ollama) -- HOST-SIDE')
    parser.add_argument('--config', '-c',
                        default='./sms-llm-bridge.conf')
    parser.add_argument('--mo-log',
                        help='Path to MO SMS log (host path)')
    parser.add_argument('--operator-id',
                        default=os.environ.get('OPERATOR_ID', '1'))
    parser.add_argument('--check', action='store_true',
                        help='Check Ollama connectivity and exit')
    args = parser.parse_args()

    op_id = args.operator_id
    mo_log = args.mo_log or f"/tmp/osmocom-logs/op{op_id}/mo-sms-op{op_id}.log"

    config = BridgeConfig(args.config)

    if args.check:
        client = OllamaClient(config)
        if client.check_health():
            models = client.list_models()
            print(f"OK -- {len(models)} modeles: {', '.join(models)}")
            print("Endpoints configures:")
            for msisdn, model in config.models.items():
                available = any(model.split(':')[0] in m for m in models)
                status = "[OK]" if available else "[NOT INSTALLED]"
                print(f"  {msisdn} -> {model} {status}")
            print(f"\nDocker container: {config.container}")
            print(f"SC address: {config.sc_address}")
            sys.exit(0)
        else:
            print(f"ERREUR: Ollama inaccessible ({config.ollama_host})")
            sys.exit(1)

    # -- Demarrage --------------------------------------------------------
    log.info("=== SMS <-> LLM Bridge (HOST-SIDE) ===")
    log.info(f"  Operator  : {op_id}")
    log.info(f"  Container : {config.container}")
    log.info(f"  Ollama    : {config.ollama_host}")
    log.info(f"  MO log    : {mo_log}")
    log.info(f"  SC addr   : {config.sc_address}")
    log.info(f"  Endpoints :")
    for msisdn, model in config.models.items():
        log.info(f"    {msisdn} -> {model}")

    bridge = SMSLLMBridge(config, op_id)

    # Health check Ollama
    if not bridge.ollama.check_health():
        log.warning("Ollama non accessible -- les reponses echoueront")
        log.warning(f"Verifier: ollama serve (doit ecouter sur {config.ollama_host})")

    # Verifier que le container Docker est accessible
    try:
        result = subprocess.run(
            f"docker inspect {config.container} --format '{{{{.State.Running}}}}'",
            shell=True, capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and 'true' in result.stdout.lower():
            log.info(f"  Docker    : {config.container} [OK] running")
        else:
            log.warning(f"  Docker    : {config.container} [FAIL] not running!")
    except Exception:
        log.warning(f"  Docker    : cannot check {config.container}")

    # Watcher
    watcher = LLMLogWatcher(mo_log, bridge)
    watcher.start()

    def signal_handler(sig, frame):
        log.info("Shutting down...")
        watcher.running = False
        bridge.running = False
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    log.info("Bridge running. Ctrl+C to stop.")
    log.info(f"  Envoyer SMS a {', '.join(config.models.keys())} pour tester")
    while True:
        time.sleep(10)


if __name__ == '__main__':
    main()
