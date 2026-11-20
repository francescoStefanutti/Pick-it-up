"""Coppie da confrontare per registrare le immagini nuove: ogni nuova contro tutte le vecchie e contro le nuove
vicine nel tempo (+/- VICINE). Uso: python coppie.py LISTA_VECCHIE LISTA_NUOVE USCITA"""
import sys
VICINE = 10
vecchie = open(sys.argv[1]).read().split(); nuove = open(sys.argv[2]).read().split()
with open(sys.argv[3], "w") as f:
    for i, a in enumerate(nuove):
        for b in vecchie:
            f.write(f"{a} {b}\n")
        for b in nuove[i + 1:i + 1 + VICINE]:
            f.write(f"{a} {b}\n")
print(f"{len(nuove)} nuove, {len(vecchie)} vecchie")
