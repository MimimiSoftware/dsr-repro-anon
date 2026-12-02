import re, sys
from pypdf import PdfReader

path = sys.argv[1]
out = sys.argv[2]
r = PdfReader(path)
txt = []
for i, p in enumerate(r.pages, 1):
    t = p.extract_text() or ""
    txt.append(f"\n===== PAGE {i} =====\n" + t)
full = "".join(txt)
open(out, "w", encoding="utf-8").write(full)
print("pages:", len(r.pages), "chars:", len(full))

print("\n--- table captions ---")
for m in re.finditer(r"(表|Table)\s*([A-Z]?\d+(?:[-–.]\d+)?)\s*[:：]?\s*([^\n]{0,80})", full):
    line_num = full[:m.start()].count("\n") + 1
    print(f"L{line_num}: {m.group(0)[:100]}")

print("\n--- figure captions ---")
for m in re.finditer(r"(图|Figure)\s*(\d+)\s*[:：]?\s*([^\n]{0,70})", full):
    print(f"{m.group(0)[:90]}")

print("\n--- 0.4137 / 0.4073 occurrences ---")
for m in re.finditer(r"0\.4137|0\.4073", full):
    line_num = full[:m.start()].count("\n") + 1
    print(f"L{line_num}: {m.group(0)}")
