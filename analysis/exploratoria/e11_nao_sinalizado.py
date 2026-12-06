#!/usr/bin/env python3
"""E11: change of the unflagged error rate from the source test to the target (prereg/plano_exploratorio_3.md).

Per regime: the unflagged error rate P(MSP >= tau | error) on the validation set, the source test, the pooled
primary target, each target event and the four T2 events pooled; the difference (percentage points) and the
ratio between each target set and the source test; U_T2 - U_Bolivia; and U_tgt / U_val for reference.

Intervals come from the bootstrap of section 6 of the pre-registration with the draws of the confirmatory run
reproduced exactly (numpy.random.default_rng(0); seeds of R1 and R3, source units, target units, seeds of R2;
B of the confirmatory run). Two schemes: units within events (primary) and the two-stage scheme (events, then
units). Before writing, the script checks against resultados.json of the confirmatory run: tau of every run,
the point unflagged error rate per regime and set, and the 90% and 95% intervals of Delta_shift (AUROC_e) of
every regime, pooled and per event, recomputed from the same draws. Any difference above 1e-9 stops it.

The frozen scripts are imported read-only and their SHA-256 is checked first.

Usage: python analysis/exploratoria/e11_nao_sinalizado.py --repo . --margens M --chave K --confirmatoria C \
           --saida S
"""
import argparse
import json
import os
import platform
import re
import sys

import numpy as np
import scipy

AQUI = os.path.dirname(os.path.abspath(__file__))
ANALISE = os.path.dirname(AQUI)
sys.path.insert(0, ANALISE)
sys.path.insert(0, AQUI)
import analise_congelada as AC  # noqa: E402
import exploratorias as X  # noqa: E402
import nucleo as N  # noqa: E402
import reamostragem as R  # noqa: E402

ESQUEMAS = ("estrato", "dois_estagios")
CENARIO_CONF = {"estrato": "primaria", "dois_estagios": "reamostra_eventos"}
REGIMES = AC.REGIMES
log = AC.log


def bins_da_rodada(texto):
    m = re.fullmatch(r"Bins\(width=([0-9.e+-]+), vmax=([0-9.e+-]+), n=(\d+)\)", texto)
    if not m:
        raise ValueError(f"Bins of the confirmatory run not recognized: {texto!r}")
    b = N.Bins(float(m[1]), float(m[2]))
    if b.n != int(m[3]):
        raise ValueError(f"Bins rebuilt with n={b.n}, the confirmatory run had {m[3]}")
    return b


# ----------------------------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------------------------

def processar_corrida(arq, ctx, uni, px, bins):
    """tau, per-unit counts and per-unit histograms of |m| on the source test and the primary target."""
    rv = ctx["rot"]["val"]
    m_v = AC.ler_margens(arq["val"], rv)
    _, tau = N.conformal_threshold(m_v, rv["rotulo"])
    out = {"tau": tau, "cont_val": N.unit_counts(np.zeros(m_v.size, dtype=np.int64), m_v, rv["rotulo"], tau, 1)[0]}
    del m_v
    for qual, u, m in (("fonte", ctx["fonte"], AC.margens_universo(arq, ctx, "fonte")),
                       ("alvo", uni, AC.margens_universo(arq, ctx, "alvo")[px])):
        y = u.rotulo.astype(bool)
        err = (m > 0) != y
        he, hc = N.unit_histograms(u.unit_id, np.abs(m), err, u.n, bins)
        out[qual] = {"cont": N.unit_counts(u.unit_id, m, y, tau, u.n), "he": he, "hc": hc}
        del m, err
    return out


def taxa(c):
    return float(N.count_metrics(np.asarray(c, dtype=np.float64))["erro_nao_sinalizado"])


# ----------------------------------------------------------------------------------------------
# Draws of the confirmatory run
# ----------------------------------------------------------------------------------------------

def sorteios(esquema, fonte, uni, B, com_r2):
    """Replays the draws of analise_congelada.rodar_cenario for the primary target selection."""
    ev_s = sorted(set(fonte.evento))
    ev_t = sorted(set(uni.evento))
    est_s = [np.flatnonzero(fonte.evento == e) for e in ev_s]
    est_t = [np.flatnonzero(uni.evento == e) for e in ev_t]
    rng = R.make_rng()
    S = {reg: R.seed_draw(rng, B, AC.N_SEMENTES) for reg in ("R1", "R3")}
    sortear = R.two_stage_counts if esquema == "dois_estagios" else R.stratified_counts
    cnt_s = sortear(rng, est_s, fonte.n, B)
    cnt_t = sortear(rng, est_t, uni.n, B)
    if com_r2:
        S["R2"] = R.seed_draw(rng, B, AC.N_SEMENTES)
    return S, cnt_s, cnt_t, ev_t, est_t


def replicas_regime(runs, S_reg, cnt_s, cnt_t, ev_t, est_t, t2, com_eventos):
    """Seed-averaged replicates of one regime. runs: list of per-run outputs in seed order."""
    por = {}

    def guardar(chave, v):
        por.setdefault(chave, []).append(v)

    for r in runs:
        cf, ca = r["fonte"]["cont"], r["alvo"]["cont"]
        guardar("un_src", R.count_metrics_replicates(cnt_s, cf)["erro_nao_sinalizado"])
        guardar("un_tgt", R.count_metrics_replicates(cnt_t, ca)["erro_nao_sinalizado"])
        guardar("auc_src", R.hist_metrics(cnt_s, r["fonte"]["he"], r["fonte"]["hc"])[0])
        guardar("auc_tgt", R.hist_metrics(cnt_t, r["alvo"]["he"], r["alvo"]["hc"])[0])
        guardar("un_val", np.full(cnt_s.shape[0], taxa(r["cont_val"])))
        if com_eventos:
            guardar("un_T2", R.count_metrics_replicates(cnt_t[:, t2], ca[t2])["erro_nao_sinalizado"])
            for e, idx in zip(ev_t, est_t):
                ce = cnt_t[:, idx]
                guardar(f"un|{e}", R.count_metrics_replicates(ce, ca[idx])["erro_nao_sinalizado"])
                guardar(f"auc|{e}", R.hist_metrics(ce, r["alvo"]["he"][idx], r["alvo"]["hc"][idx])[0])
    return {k: R.seed_mean(np.array(v), S_reg) for k, v in por.items()}


# ----------------------------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------------------------

def resumo(ponto, rep, escala=1.0):
    rep = np.asarray(rep, dtype=np.float64) * escala
    ok = rep[~np.isnan(rep)]
    return {"estimativa": float(ponto) * escala,
            "ic90": [float(v) for v in R.quantile_interval(rep, 0.90)],
            "ic95": [float(v) for v in R.quantile_interval(rep, 0.95)],
            "ep": float(np.std(ok, ddof=1)) if ok.size > 1 else float("nan"),
            "replicas_nan": int(np.isnan(rep).sum())}


def conferir_intervalo(meu, deles, o_que):
    for k in ("ic90", "ic95"):
        for a, b in zip(meu[k], deles[k]):
            X.igual(a, b, f"{o_que} {k}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--margens", required=True)
    ap.add_argument("--chave", required=True)
    ap.add_argument("--confirmatoria", required=True)
    ap.add_argument("--saida", required=True)
    args = ap.parse_args(argv)

    log("E11 start")
    shas = X.conferir_congelados()
    conf, saida = os.path.abspath(args.confirmatoria), os.path.abspath(args.saida)
    if saida == conf or saida.startswith(conf + os.sep):
        raise ValueError("--saida must be outside the folder of the confirmatory run")
    if os.path.isdir(saida) and os.listdir(saida):
        raise ValueError(f"{saida} is not empty; choose a new folder")
    with open(os.path.join(conf, "resultados.json"), encoding="utf-8") as f:
        res_c = json.load(f)
    B = int(res_c["meta"]["B"])
    bins = bins_da_rodada(res_c["meta"]["bins"])
    ctx = AC.montar_contexto(args.repo, args.margens, usar_nuvem050=not res_c["meta"]["sem_nuvem050"])
    corridas = AC.listar_corridas(args.margens)
    codigos = AC.verificar_corridas(corridas)
    reg2cod = AC.ler_chave(args.chave, codigos)
    if reg2cod != res_c["meta"]["chave"]:
        raise ValueError("The key differs from the one recorded by the confirmatory run")
    regimes = [r for r in REGIMES if r in reg2cod]
    uni, px = X.universo_primario(ctx["alvo"])
    fonte = ctx["fonte"]
    t2 = np.flatnonzero(uni.evento != "Bolivia")
    execs = {(e["codigo"], int(e["semente"])): e for e in res_c["execucoes"]}
    log(f"B = {B}, {bins}; source units {fonte.n}, primary target units {uni.n}")

    # runs, with the checks of tau and of the point values
    est = {}
    for reg in regimes:
        cod = reg2cod[reg]
        est[reg] = []
        for sem in sorted(corridas[cod]):
            r = processar_corrida(corridas[cod][sem], ctx, uni, px, bins)
            X.igual(r["tau"], execs[(cod, sem)]["tau"], f"tau of {reg} s{sem}")
            r["semente"] = sem
            est[reg].append(r)
        log(f"  {reg}: {len(est[reg])} runs, tau equal to the confirmatory run")

    ev_t = sorted(set(uni.evento))
    pontos = {}
    for reg in regimes:
        p = {"un_val": [taxa(r["cont_val"]) for r in est[reg]],
             "un_src": [taxa(r["fonte"]["cont"].sum(0)) for r in est[reg]],
             "un_tgt": [taxa(r["alvo"]["cont"].sum(0)) for r in est[reg]],
             "un_T2": [taxa(r["alvo"]["cont"][t2].sum(0)) for r in est[reg]]}
        for e in ev_t:
            p[f"un|{e}"] = [taxa(r["alvo"]["cont"][uni.evento == e].sum(0)) for r in est[reg]]
        pontos[reg] = {k: float(np.mean(v)) for k, v in p.items()}
        pontos[reg]["por_semente"] = p
        tab = res_c["regimes"][reg]
        X.igual(pontos[reg]["un_val"], tab["val"]["erro_nao_sinalizado"]["media"], f"U_val of {reg}")
        X.igual(pontos[reg]["un_src"], tab["teste"]["erro_nao_sinalizado"]["media"], f"U_src of {reg}")
        X.igual(pontos[reg]["un_tgt"], tab["alvo"]["erro_nao_sinalizado"]["media"], f"U_tgt of {reg}")
        for e in ev_t:
            X.igual(pontos[reg][f"un|{e}"], tab[f"alvo|{e}"]["erro_nao_sinalizado"]["media"], f"U_{e} of {reg}")
    log("  point values of the unflagged error rate equal to the confirmatory run")

    # bootstrap, both schemes, with the Delta_shift check
    resultados = {}
    for esquema in ESQUEMAS:
        com_ev = esquema == "estrato"
        S, cnt_s, cnt_t, ev_d, est_t = sorteios(esquema, fonte, uni, B, "R2" in reg2cod)
        if ev_d != ev_t:
            raise ValueError("Target events differ between the draws and the universe")
        cen = res_c["cenarios"][CENARIO_CONF[esquema]]
        out = {}
        for reg in regimes:
            rp = replicas_regime(est[reg], S[reg], cnt_s, cnt_t, ev_t, est_t, t2, com_ev)
            conferir_intervalo(resumo(0.0, rp["auc_tgt"] - rp["auc_src"]),
                               cen["agregadores"]["pool"]["delta_shift"][reg], f"Delta_shift {reg} {esquema}")
            if com_ev:
                for e in ev_t:
                    conferir_intervalo(resumo(0.0, rp[f"auc|{e}"] - rp["auc_src"]),
                                       cen["eventos"][e]["delta_shift"][reg], f"Delta_shift {reg} {e}")
            pt = pontos[reg]
            d = {"taxas": {"val": resumo(pt["un_val"], rp["un_val"]), "fonte": resumo(pt["un_src"], rp["un_src"]),
                           "alvo": resumo(pt["un_tgt"], rp["un_tgt"])},
                 "contrastes": {}}
            alvos = [("alvo", "un_tgt")]
            if com_ev:
                d["taxas"]["T2"] = resumo(pt["un_T2"], rp["un_T2"])
                for e in ev_t:
                    d["taxas"][e] = resumo(pt[f"un|{e}"], rp[f"un|{e}"])
                alvos += [("T2", "un_T2")] + [(e, f"un|{e}") for e in ev_t]
            for nome, k in alvos:
                d["contrastes"][f"{nome}_menos_fonte_pp"] = resumo(pt[k] - pt["un_src"], rp[k] - rp["un_src"], 100.0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    d["contrastes"][f"{nome}_sobre_fonte"] = resumo(pt[k] / pt["un_src"], rp[k] / rp["un_src"])
            if com_ev:
                d["contrastes"]["T2_menos_Bolivia_pp"] = resumo(pt["un_T2"] - pt["un|Bolivia"],
                                                                rp["un_T2"] - rp["un|Bolivia"], 100.0)
                d["contrastes"]["alvo_sobre_validacao"] = resumo(pt["un_tgt"] / pt["un_val"],
                                                                 rp["un_tgt"] / rp["un_val"])
            out[reg] = d
        log(f"  scheme {esquema}: Delta_shift intervals equal to the confirmatory run")
        resultados[esquema] = out
        for reg in regimes:
            c = out[reg]["contrastes"]["alvo_sobre_fonte"]
            log(f"    {reg} U_tgt/U_src {c['estimativa']:.3f} [{c['ic90'][0]:.3f}; {c['ic90'][1]:.3f}]")

    # tables
    tab = os.path.join(saida, "tabelas")
    os.makedirs(tab, exist_ok=True)
    cab = ["regime", "esquema", "medida", "estimativa", "ic90_inf", "ic90_sup", "ic95_inf", "ic95_sup", "ep",
           "replicas_nan"]

    def linha(reg, esq, nome, d):
        return [reg, esq, nome, AC.fmt(d["estimativa"]), AC.fmt(d["ic90"][0]), AC.fmt(d["ic90"][1]),
                AC.fmt(d["ic95"][0]), AC.fmt(d["ic95"][1]), AC.fmt(d["ep"]), d["replicas_nan"]]

    AC.escrever_csv(os.path.join(tab, "e11_taxas.csv"), cab,
                    [linha(reg, esq, nome, d) for esq in ESQUEMAS for reg in regimes
                     for nome, d in resultados[esq][reg]["taxas"].items()])
    AC.escrever_csv(os.path.join(tab, "e11_contrastes.csv"), cab,
                    [linha(reg, esq, nome, d) for esq in ESQUEMAS for reg in regimes
                     for nome, d in resultados[esq][reg]["contrastes"].items()])
    linhas_s = []
    for reg in regimes:
        for i, r in enumerate(est[reg]):
            p = pontos[reg]["por_semente"]
            linhas_s.append([reg, r["semente"], AC.fmt(r["tau"])] +
                            [AC.fmt(p[k][i]) for k in ["un_val", "un_src", "un_tgt", "un_T2"] +
                             [f"un|{e}" for e in ev_t]])
    AC.escrever_csv(os.path.join(tab, "e11_por_semente.csv"),
                    ["regime", "semente", "tau", "validacao", "fonte", "alvo", "T2"] + list(ev_t), linhas_s)

    meta = {"plano": "prereg/plano_exploratorio_3.md", "B": B, "bins": repr(bins),
            "esquemas": {e: CENARIO_CONF[e] for e in ESQUEMAS}, "congelados_sha256": shas,
            "e11_sha256": AC.sha256_arquivo(os.path.abspath(__file__)), "chave": reg2cod,
            "unidades": {"fonte": fonte.n, "alvo": uni.n, "T2": int(t2.size),
                         "por_evento": {e: int((uni.evento == e).sum()) for e in ev_t}},
            "versoes": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "conferencias": ("tau das 15 execucoes; taxa de erro nao sinalizado por regime na validacao, no teste "
                             "da fonte, no alvo e por evento; IC90 e IC95 do Delta_shift de cada regime, agregado "
                             "nos dois esquemas e por evento no esquema principal; todos iguais aos da rodada "
                             "confirmatoria dentro de 1e-9")}
    with open(os.path.join(saida, "e11.json"), "w", encoding="utf-8") as f:
        json.dump(AC.para_json({"meta": meta, "resultados": resultados}), f, indent=1, ensure_ascii=False)
    log("done")
    return {"resultados": resultados, "pontos": pontos}


if __name__ == "__main__":
    main()
