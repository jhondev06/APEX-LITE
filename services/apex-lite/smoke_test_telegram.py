#!/usr/bin/env python3
"""
Smoke Test Telegram

Testa envio de mensagem para o Telegram usando variaveis de ambiente.

Uso:
    export TELEGRAM_BOT_TOKEN="seu_token_aqui"
    export TELEGRAM_CHAT_ID="seu_chat_id_aqui"
    python smoke_test_telegram.py
"""

import os
import requests
import sys


def main():
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "")

    if not bot_token or not chat_id:
        print("ERRO: Defina TELEGRAM_BOT_TOKEN e TELEGRAM_CHAT_ID como variaveis de ambiente.")
        print("  export TELEGRAM_BOT_TOKEN='seu_token'")
        print("  export TELEGRAM_CHAT_ID='seu_chat_id'")
        sys.exit(1)

    try:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = {"chat_id": chat_id, "text": "[APEX-Lite] Smoke test"}

        response = requests.post(url, json=payload, timeout=5)

        if response.ok:
            print("OK")
            print(f"Mensagem enviada com sucesso para chat {chat_id}")
            sys.exit(0)
        else:
            print(f"ERRO {response.status_code}: {response.text}")
            sys.exit(1)

    except Exception as e:
        print(f"ERRO: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
