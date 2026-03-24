# ChatChatter

Searches through local exported chat history, including indexed conversation search.

## Main Files

- `stage1_whatsapp_detector.py` scans exported conversations and flags WhatsApp-style chats
- `stage2_semantic_search.py` builds and searches a conversation index
- `run_stage2.sh` is the helper script for setting up and running stage 2

## Stage 2 Quick Start

From the project folder:

```bash
./run_stage2.sh setup
./run_stage2.sh build
./run_stage2.sh query "Caro WhatsApp conversation"
```

For full setup and usage details, see:

- `STAGE2_INSTRUCTIONS.md`
