#!/usr/bin/env bash
# Downloads synthetic.py, unmodified, from the body of QwenLM/Qwen4#16 (Suaroman's repro).
set -euo pipefail
cd "$(dirname "$0")"
gh issue view 16 -R QwenLM/Qwen4 --json body -q .body |
  awk '/^```python$/{f=1;next} /^```$/{if(f){exit}} f' >synthetic.py
python3 -c "import ast; ast.parse(open('synthetic.py').read())"
shasum -a 256 synthetic.py
