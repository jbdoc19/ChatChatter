#!/usr/bin/env python3
"""
Stage 1: WhatsApp transcript detector
Scans all conversations-*.json files in AllChatFiles/
Flags conversations containing WhatsApp-style transcripts with Caro.
"""

import json
import re
import glob
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
INPUT_FOLDER = BASE_DIR / 'AllChatFiles'
OUTPUT_FILE = BASE_DIR / 'whatsapp_chats.json'


def load_all_conversations(folder):
    all_conversations = []
    files = sorted(glob.glob(str(folder / 'conversations-*.json')))
    print("Found " + str(len(files)) + " conversation files...")
    for filepath in files:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                all_conversations.extend(data)
            elif isinstance(data, dict):
                all_conversations.append(data)
    print("Total conversations loaded: " + str(len(all_conversations)))
    return all_conversations


def extract_full_text(conversation):
    text_parts = []
    title = conversation.get('title', 'Untitled Conversation')
    mapping = conversation.get('mapping', {})
    for msg_id, msg_data in mapping.items():
        if 'message' in msg_data:
            message = msg_data['message']
            if message is None:
                continue
            content = message.get('content')
            if content is None:
                continue
            parts = content.get('parts', [])
            for part in parts:
                if isinstance(part, str):
                    text_parts.append(part)
    return title, '\n'.join(text_parts)


def detect_whatsapp_indicators(text):
    indicators = {
        'caro_speaker': 0,
        'whatsapp_lines': 0
    }

    # Primary signal: "Caro:" anywhere as a speaker label
    caro_pattern = re.compile(r'\bCaro\s*:', re.IGNORECASE)
    indicators['caro_speaker'] = len(re.findall(caro_pattern, text))

    # Secondary signal: WhatsApp timestamp format (loose)
    timestamp_pattern = re.compile(
        r'\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s*-',
        re.MULTILINE
    )
    indicators['whatsapp_lines'] = len(re.findall(timestamp_pattern, text))

    return indicators


def is_whatsapp_conversation(indicators):
    # Flag if Caro appears as a speaker at least twice
    # OR if there are WhatsApp timestamps + at least one Caro mention
    return (
        indicators['caro_speaker'] >= 2
        or
        (indicators['whatsapp_lines'] >= 2 and indicators['caro_speaker'] >= 1)
    )


def main():
    conversations = load_all_conversations(INPUT_FOLDER)

    flagged_chats = []
    total = len(conversations)
    print("Scanning " + str(total) + " conversations...")

    for i, conv in enumerate(conversations, 1):
        title, full_text = extract_full_text(conv)
        indicators = detect_whatsapp_indicators(full_text)

        if is_whatsapp_conversation(indicators):
            flagged_chats.append({
                'title': title,
                'indicators': indicators,
                'full_text': full_text[:5000] + '...' if len(full_text) > 5000 else full_text
            })
            print("  FLAGGED [" + str(i) + "/" + str(total) + "]: " + title)
        elif i % 100 == 0:
            print("  Processed " + str(i) + "/" + str(total) + "...")

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(flagged_chats, f, indent=2, ensure_ascii=False)

    print("Found " + str(len(flagged_chats)) + " WhatsApp conversations")
    print("Saved to " + OUTPUT_FILE)


if __name__ == "__main__":
    main()
