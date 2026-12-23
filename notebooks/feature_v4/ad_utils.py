import io
import os
import json
import zipfile
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

GRUPPI = ("fit", "thr", "normal", "anom")


def percorso_job(job, cartella):
    return f"{cartella}/punteggi_knn_{job}.zip"


def leggi_job(project, job, cartella):
    """un job: (ids per gruppo, {chiave: {"thr", "test"}}, componenti, parametri).
    Lo zip resta in cartella: dalla seconda volta non viene riscaricato"""
    zp = percorso_job(job, cartella)
    if not os.path.exists(zp):
        os.makedirs(cartella, exist_ok=True)
        # scarico con un nome provvisorio: se il download si interrompe non resta uno zip rotto
        tmp = project.get_artifact(f"punteggi_knn_{job}").download(f"{cartella}/tmp_{job}.zip", overwrite=True)
        os.replace(tmp, zp)

    with zipfile.ZipFile(zp) as z:
        comp = pd.DataFrame(json.loads(z.read("componenti.json")))
        par = json.loads(z.read("parametri.json"))
        with np.load(io.BytesIO(z.read("scores.npz"))) as npz:
            ids = {gr: npz[f"{gr}_ids"].astype(str) for gr in GRUPPI}
            score = {c: {"thr": npz[f"{c}__thr"].astype(np.float64), "test": npz[f"{c}__test"].astype(np.float64)}
                     for c in comp["chiave"]}
    return ids, score, comp, par


def nomi_spazi(comp, par):
    """nome leggibile dello spazio. pca<m> diventa "pca 80%", "pca 95%": m cambia tra OPT e SAR,
    la quota di varianza no, quindi solo così la configurazione ha lo stesso nome nei due blocchi"""
    nomi = comp["spazio"].copy()
    pca = comp["spazio"].str.startswith("pca")
    fattori = sorted(par["fattori_m"])
    for b, g in comp[pca].groupby("blocco"):
        ms = sorted({int(sp[3:]) for sp in g["spazio"]})
        if not len(ms) == len(fattori):
            raise Exception(f"{b}: {len(ms)} spazi pca ma {len(fattori)} quote di varianza in fattori_m")
        for m, f in zip(ms, fattori):
            nomi[g.index[g["spazio"] == f"pca{m}"]] = f"pca {f:.0%}"
    return nomi


def carica_distanze(project, jobs, versione, punto, cartella):
    """tutti i job di un punto ({prova: job}): (SCORE, TAB, IDS).

    SCORE[chiave] = {"thr", "test"}; test = normali, poi anomale
    TAB = una riga per chiave: blocco, griglia, spazio, score, k, conf, D
    conf = griglia + spazio + score + k: è la configurazione che OPT e SAR devono avere uguale

    La griglia è quella effettiva: per lw l'handler può ridurla. Se due prove finiscono sulla stessa
    griglia lo score è lo stesso, e viene tenuto una volta sola"""
    SCORE, righe, IDS = {}, [], None
    for prova, job in jobs.items():
        ids, score, comp, par = leggi_job(project, job, cartella)
        if not (par["versione"] == versione and par["punto"] == punto):
            raise Exception(f"{job}: contiene {par['versione']} / {par['punto']}, attesi {versione} / {punto}")
        if IDS is None:
            IDS = ids
        for gr in GRUPPI:
            if not np.array_equal(ids[gr], IDS[gr]):
                raise Exception(f"{job}: serie {gr} diverse dalle altre prove")

        comp["spazio"] = nomi_spazi(comp, par)
        doppioni = 0
        for r in comp.to_dict("records"):
            c = r["chiave"]
            if c in SCORE:
                if not np.allclose(score[c]["test"], SCORE[c]["test"], rtol=1e-2):
                    raise Exception(f"{c}: score diversi in due prove, i job non sono coerenti")
                doppioni += 1
                continue
            SCORE[c] = score[c]
            k = int(r["parametro"][1:]) if r["parametro"].startswith("k") else 0
            nome = f"{r['griglia']}x{r['griglia']} {r['spazio']} {r['score']}" + (f" k{k}" if k else "")
            righe.append({"chiave": c, "blocco": r["blocco"], "griglia": r["griglia"], "spazio": r["spazio"],
                          "score": r["score"], "k": k, "conf": nome, "D": r["D"]})
        print(f"{prova}: {len(comp)} score" + (f", {doppioni} già presenti in un'altra prova" if doppioni else ""))

    TAB = pd.DataFrame(righe).set_index("chiave")
    if TAB.duplicated(["blocco", "conf"]).any():
        raise Exception("la stessa configurazione compare due volte nello stesso blocco")
    return SCORE, TAB, IDS


def controlla_gruppi(ids):
    """nessun ID ripetuto in un gruppo, nessuna serie normale in due gruppi"""
    for gr in GRUPPI:
        if not len(set(ids[gr])) == len(ids[gr]):
            raise Exception(f"ID duplicati dentro {gr}")
    for a, b in (("fit", "thr"), ("fit", "normal"), ("thr", "normal")):
        if set(ids[a]) & set(ids[b]):
            raise Exception(f"serie in comune tra {a} e {b}")


def pesi_kfold(y, n_fold, n_ripetizioni, seed):
    """(W_scelta, W_verifica), una riga per giro (n_fold x n_ripetizioni).
    In ogni giro: verifica = un fold, scelta = gli altri n_fold - 1"""
    rkf = RepeatedStratifiedKFold(n_splits=n_fold, n_repeats=n_ripetizioni, random_state=seed)
    W_verifica = np.zeros((n_fold * n_ripetizioni, len(y)), np.float32)
    for giro, (_, verifica) in enumerate(rkf.split(np.zeros(len(y)), y)):
        W_verifica[giro, verifica] = 1
    return 1 - W_verifica, W_verifica


def pesi_bootstrap(y, n_boot, seed):
    """(n_boot, serie): ricampiona con ripetizione normali e anomale separatamente"""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(y)), np.float32)
    for classe in (0, 1):
        idx = np.flatnonzero(y == classe)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return W


def auroc_pesi(s, y, W):
    """AUROC dello score s in ogni giro di W: (giri,).
    AUROC = probabilità che un'anomala abbia score più alto di una normale; i pari merito valgono 0.5"""
    norm, anom = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    norm = norm[np.argsort(s[norm])]                        # normali dallo score più basso al più alto
    anom = anom[np.argsort(s[anom])]
    # cum[:, i] = peso delle i normali con score più basso
    cum = np.zeros((len(W), len(norm) + 1), W.dtype)
    np.cumsum(W[:, norm], axis=1, out=cum[:, 1:])
    sotto = np.searchsorted(s[norm], s[anom], side="left")          # normali con score < di ogni anomala
    fino_a = np.searchsorted(s[norm], s[anom], side="right")        # normali con score <=
    battute = cum[:, sotto]
    if not np.array_equal(sotto, fino_a):                           # ci sono pari merito
        battute = (battute + cum[:, fino_a]) / 2
    Wa = W[:, anom]
    return np.einsum("ij,ij->i", Wa, battute, dtype=np.float64) / (Wa.sum(1, dtype=np.float64) * cum[:, -1])


def auroc_tutti(SCORE, y, W):
    """AUROC di tutti gli score in tutti i giri: tabella (chiave, giro)"""
    chiavi = list(SCORE)
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        righe = list(ex.map(lambda c: auroc_pesi(SCORE[c]["test"], y, W), chiavi))
    return pd.DataFrame(np.stack(righe), index=pd.Index(chiavi, name="chiave"))


def indici_riferimento(n_thr, seed):
    """metà delle normali thr, usata per i percentili (l'altra metà resta per le soglie)"""
    return np.sort(np.random.default_rng(seed).permutation(n_thr)[:n_thr // 2])


def in_percentile(s, idx_rif):
    """score {"thr", "test"} -> stesso formato, in percentile rispetto alle normali di riferimento"""
    rif = np.sort(s["thr"][idx_rif])
    return {gr: (np.searchsorted(rif, s[gr], side="right") + 0.5) / (len(rif) + 1) for gr in ("thr", "test")}


def score_candidato(parti, SCORE, idx_rif):
    """parti = [[chiave, peso], ...]: una parte per uno score singolo, due (OPT e SAR) per una late fusion.
    Restituisce lo score in percentile, {"thr", "test"}"""
    perc = [(peso, in_percentile(SCORE[chiave], idx_rif)) for chiave, peso in parti]
    somma = {gr: sum(peso * p[gr] for peso, p in perc) for gr in ("thr", "test")}
    # la media di due percentili non è più un percentile: la riporto sulla stessa scala degli altri
    return in_percentile(somma, idx_rif) if len(parti) > 1 else somma


def plot_istogramma(ax, s, y, regole, titolo, xlabel):
    """istogramma degli score di normali e anomale, con una linea per soglia"""
    lo, hi = np.quantile(s, [0.005, 0.995])
    bins = np.linspace(lo, hi, 100)
    ax.hist(s[y == 0], bins=bins, alpha=0.6, density=True, label=f"normali ({(y == 0).sum()})")
    ax.hist(s[y == 1], bins=bins, alpha=0.6, density=True, label=f"anomale ({(y == 1).sum()})")
    for nome, r in regole.items():
        if lo <= r["soglia"] <= hi:
            ax.axvline(r["soglia"], color="gray", ls="--", lw=1)
            ax.text(r["soglia"], ax.get_ylim()[1] * 0.97, nome, rotation=90, va="top", ha="right", fontsize=8)
    ax.set_xlabel(xlabel); ax.set_title(titolo); ax.legend(loc="upper right")


def plot_confusioni(regole, titolo):
    """una matrice di confusione per soglia (righe: verità, colonne: predetto; % per riga)"""
    fig, axs = plt.subplots(1, len(regole), figsize=(3.6 * len(regole), 3.8), squeeze=False)
    for ax, (nome, r) in zip(axs[0], regole.items()):
        mat = np.array([[r["TN"], r["FP"]], [r["FN"], r["TP"]]])
        pct = mat / mat.sum(axis=1, keepdims=True) * 100
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks([0, 1], ["Normale", "Anomala"]); ax.set_yticks([0, 1], ["Normale", "Anomala"])
        ax.set_xlabel("Predetto"); ax.set_ylabel("Verità")
        ax.set_title(f"{nome} (reale {r['FA reale']:.1%})", fontsize=9)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{mat[i, j]}\n({pct[i, j]:.1f}%)", ha="center", va="center",
                        color="white" if pct[i, j] > 55 else "black", fontsize=9)
    fig.suptitle(titolo, fontsize=11, fontweight="bold")
    plt.tight_layout(); plt.show()
