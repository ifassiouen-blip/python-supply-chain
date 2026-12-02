"""Convertit un fichier .py au format « percent » (# %% / # %% [markdown]) en notebook, puis l'exécute.
Usage : python percent2nb.py sources/01_pourquoi_python.py notebooks/01_pourquoi_python.ipynb
Affiche les sorties texte pour contrôle."""
import sys, re, nbformat as nbf
from nbclient import NotebookClient
src, dst = sys.argv[1], sys.argv[2]
txt = open(src, encoding="utf-8").read()
blocs = re.split(r"^# %%(.*)$", txt, flags=re.M)
cells = []
for i in range(1, len(blocs), 2):
    entete, corps = blocs[i], blocs[i + 1].strip("\n")
    if "[markdown]" in entete:
        lignes = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in corps.splitlines()]
        cells.append(nbf.v4.new_markdown_cell("\n".join(lignes).strip()))
    elif corps.strip():
        cells.append(nbf.v4.new_code_cell(corps.strip()))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
import os
nbf.write(nb, dst)
run = nbf.read(dst, as_version=4)
NotebookClient(run, timeout=900, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(os.path.abspath(dst))}}).execute()
for k, c in enumerate(run.cells):
    if c.cell_type != "code":
        continue
    for o in c.outputs:
        if o.output_type == "stream":
            print(f"--[{k}]", o.text[:2500])
        elif o.output_type == "execute_result":
            print(f"--[{k}] =>", o["data"].get("text/plain", "")[:2500])
        elif o.output_type == "error":
            print(f"!! ERREUR [{k}]", o.ename, o.evalue)
nbf.write(run, dst.replace(".ipynb", "_execute.ipynb"))
