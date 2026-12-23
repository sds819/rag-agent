"""Resolve the conflicts of a file by keeping both sides, in the order asked for."""

import sys

path, order = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as file:
    lines = file.read().split("\n")

out = []
block_head: list[str] = []
block_theirs: list[str] = []
mode = "none"
for line in lines:
    if line.startswith("<<<<<<<"):
        mode = "head"
        block_head, block_theirs = [], []
        continue
    if line.startswith("======="):
        mode = "theirs"
        continue
    if line.startswith(">>>>>>>"):
        mode = "none"
        out.extend(block_theirs + block_head if order == "theirs-first" else block_head + block_theirs)
        continue
    if mode == "head":
        block_head.append(line)
    elif mode == "theirs":
        block_theirs.append(line)
    else:
        out.append(line)

with open(path, "w", encoding="utf-8") as file:
    file.write("\n".join(out))
print("resolved", path, order)
