"""Build a Kaggle notebook from a '# %%'-cell Python script.
Usage: python make_notebook.py script.py out.ipynb [--gpu]
"""
import sys, json, re

def build(src_path, out_path, gpu=False):
    src = open(src_path, encoding="utf-8").read()
    chunks = re.split(r"^# %%(.*)$", src, flags=re.M)
    cells = []
    head = chunks[0].strip()
    if head:
        cells.append(("code", head))
    for i in range(1, len(chunks), 2):
        tag, body = chunks[i].strip(), chunks[i + 1].strip("\n")
        if tag == "[markdown]":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
            cells.append(("markdown", text.strip()))
        elif body.strip():
            cells.append(("code", body))
    nb = {"cells": [], "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4" if gpu else "none", "isInternetEnabled": True,
                                  "isGpuEnabled": gpu, "language": "python", "sourceType": "notebook"}}}
    for i, (kind, text) in enumerate(cells):
        lines = text.splitlines(keepends=True)
        c = {"cell_type": kind, "id": f"c{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    json.dump(nb, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{out_path}: {len(cells)} cells")

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], gpu="--gpu" in sys.argv)
