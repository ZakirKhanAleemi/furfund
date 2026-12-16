"""Turn a '# %%' script into a Jupyter notebook."""
import sys, re, nbformat
src = open(sys.argv[1], encoding="utf-8").read()
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in chunk.split("\n")[1:])
        cells.append(nbformat.v4.new_markdown_cell(body.strip()))
    else:
        cells.append(nbformat.v4.new_code_cell(chunk.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, sys.argv[2])
print(len(cells), "cells ->", sys.argv[2])
