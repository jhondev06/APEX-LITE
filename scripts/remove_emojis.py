#!/usr/bin/env python3
import os
import re
from pathlib import Path

ROOT = Path(r"c:\Users\JHON-PC\Desktop\APEX")
EXTS = {".py", ".md", ".sh", ".yaml", ".yml", ".toml"}

# Unicode ranges for common emoji/symbols used in docs/logs
emoji_re = re.compile(
    r"[\u2600-\u26FF\u2700-\u27BF\U0001F300-\U0001F6FF\U0001F900-\U0001F9FF]"
)
# Variation Selector-16 often used to style emoji
vs16_re = re.compile("\uFE0F")

changed = 0
removed_chars = 0

for dirpath, dirnames, filenames in os.walk(ROOT):
    for fn in filenames:
        fp = Path(dirpath) / fn
        if fp.suffix.lower() in EXTS:
            try:
                text = fp.read_text(encoding="utf-8")
            except Exception:
                # Skip files that cannot be read as UTF-8
                continue
            new = emoji_re.sub("", text)
            new = vs16_re.sub("", new)
            if new != text:
                fp.write_text(new, encoding="utf-8")
                changed += 1
                removed_chars += (len(text) - len(new))

print(f"Sanitization complete. Files changed: {changed}, total emoji chars removed: {removed_chars}")