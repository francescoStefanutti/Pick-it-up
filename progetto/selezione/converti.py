import os
import pycolmap

src = "counter/sparse/0"
dst = "counter/sparse_txt"

os.makedirs(dst, exist_ok=True)
pycolmap.Reconstruction(src).write_text(dst)