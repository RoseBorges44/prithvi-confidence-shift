#!/usr/bin/env python3
"""Tests of E11 on the synthetic margins of analysis/gerador_sintetico.py.

1. The frozen analysis runs first (small B). E11 then runs; its own checks require tau, the point unflagged
   error rates and the Delta_shift intervals of the frozen run to be reproduced from the same draws.
2. The unflagged error rate of one run on the source test equals a computation from the files that does not
   use nucleo.py; differences and ratios agree with the rates; the tables exist; the two-stage scheme has no
   per-event values.
3. A Delta_shift interval changed in a copy of resultados.json, and a non-empty output folder, must stop it.

Usage: python analysis/exploratoria/teste_e11.py
"""
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
sys.path.insert(0, AQUI)
import analise_congelada as AC  # noqa: E402
import e11_nao_sinalizado as E11  # noqa: E402
import gerador_sintetico as G  # noqa: E402

falhas = []


def checar(cond, msg):
    if not cond:
        falhas.append(msg)
        print("FALHA:", msg)


def taxa_direta(margens, cod, sem):
    """Unflagged error rate on the source test, from the files, without nucleo.py."""
    zv = np.load(os.path.join(margens, f"run_{cod}_s{sem}_val.npz"))
    yv = np.load(os.path.join(margens, "labels_val.npz"))["rotulo"].astype(bool)
    mv = zv["margem"].astype(np.float64)
    s = np.where(yv, 1.0 / (1.0 + np.exp(mv)), 1.0 / (1.0 + np.exp(-mv)))
    n = s.size
    k = math.ceil((n + 1) * 0.9)
    q = np.sort(s)[min(k, n) - 1]
    tau = 1.0 - q
    zt = np.load(os.path.join(margens, f"run_{cod}_s{sem}_teste.npz"))
    yt = np.load(os.path.join(margens, "labels_teste.npz"))["rotulo"].astype(bool)
    mt = zt["margem"].astype(np.float64)
    err = (mt > 0) != yt
    msp = 1.0 / (1.0 + np.exp(-np.abs(mt)))
    return float((err & (msp >= tau)).sum() / err.sum())


def main():
    raiz = tempfile.mkdtemp(prefix="e11_")
    try:
        dados = G.gerar(os.path.join(raiz, "dados"), semente=23, escala=1.0)
        conf = os.path.join(raiz, "conf")
        AC.main(["--repo", dados["repo"], "--margens", dados["margens"], "--chave", dados["chave"],
                 "--saida", conf, "--B", "200"])
        with open(os.path.join(conf, "resultados.json"), encoding="utf-8") as f:
            res_c = json.load(f)
        reg2cod = res_c["meta"]["chave"]
        base = ["--repo", dados["repo"], "--margens", dados["margens"], "--chave", dados["chave"]]

        # 1 and 2
        out = E11.main(base + ["--confirmatoria", conf, "--saida", os.path.join(raiz, "s1")])
        res, pts = out["resultados"], out["pontos"]
        direta = taxa_direta(dados["margens"], reg2cod["R3"], 1)
        checar(abs(pts["R3"]["por_semente"]["un_src"][0] - direta) < 1e-12,
               f"U_src of R3 s1: {pts['R3']['por_semente']['un_src'][0]} against {direta} computed directly")
        for esq in E11.ESQUEMAS:
            for reg, d in res[esq].items():
                t, c = d["taxas"], d["contrastes"]
                checar(abs(c["alvo_menos_fonte_pp"]["estimativa"]
                           - 100 * (t["alvo"]["estimativa"] - t["fonte"]["estimativa"])) < 1e-12, f"difference {reg}")
                checar(abs(c["alvo_sobre_fonte"]["estimativa"]
                           - t["alvo"]["estimativa"] / t["fonte"]["estimativa"]) < 1e-12, f"ratio {reg}")
                for nome, v in list(t.items()) + list(c.items()):
                    checar(v["ic90"][0] <= v["estimativa"] <= v["ic90"][1] or v["replicas_nan"] > 0
                           or nome.startswith("val"), f"{esq} {reg} {nome}: estimate outside its 90% interval")
                    checar(v["ic95"][0] <= v["ic90"][0] and v["ic90"][1] <= v["ic95"][1],
                           f"{esq} {reg} {nome}: 90% interval not inside the 95% one")
        for e in AC.EVENTOS_PRIMARIOS:
            checar(f"{e}_sobre_fonte" in res["estrato"]["R3"]["contrastes"], f"per-event ratio of {e} missing")
            checar(f"{e}_sobre_fonte" not in res["dois_estagios"]["R3"]["contrastes"],
                   f"per-event ratio of {e} should not exist in the two-stage scheme")
        for nome in ("e11_taxas", "e11_contrastes", "e11_por_semente"):
            checar(os.path.exists(os.path.join(raiz, "s1", "tabelas", nome + ".csv")), f"table {nome} missing")

        # 3. refusals
        conf2 = os.path.join(raiz, "conf_alterada")
        shutil.copytree(conf, conf2)
        res_c["cenarios"]["primaria"]["agregadores"]["pool"]["delta_shift"]["R3"]["ic90"][0] += 1e-6
        with open(os.path.join(conf2, "resultados.json"), "w", encoding="utf-8") as f:
            json.dump(res_c, f)
        try:
            E11.main(base + ["--confirmatoria", conf2, "--saida", os.path.join(raiz, "s2")])
            checar(False, "a changed Delta_shift interval should stop the script")
        except ValueError:
            pass
        try:
            E11.main(base + ["--confirmatoria", conf, "--saida", os.path.join(raiz, "s1")])
            checar(False, "a non-empty output folder should stop the script")
        except ValueError:
            pass
    finally:
        shutil.rmtree(raiz, ignore_errors=True)
    print(f"{len(falhas)} falha(s)")
    sys.exit(1 if falhas else 0)


if __name__ == "__main__":
    main()
