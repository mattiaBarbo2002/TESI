"""Funzioni comuni ai notebook di anomaly detection (progetto floods).

Ogni funzione fa una cosa sola e controlla i propri input con
`if not condizione: raise Exception("...")`.
"""
import io
import os
import json
import zipfile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.covariance import ledoit_wolf
from sklearn.metrics import roc_auc_score
import shutil

GRUPPI = ("fit", "thr", "normal", "anom")
MODALITA = {"OPT": "q", "SAR": "k"}                  # nome -> suffisso della chiave nel npz

# famiglie di score prodotti da punteggi_ad; l'ordine dentro la famiglia = dal più semplice
FAMIGLIE = {
    "locale": ["knn_std", "knn_rel", "knn_lw", "knn_lw_rel", "knn_pca", "knn_pca_rel"],
    "globale": ["dist_media", "dist_media_2lati", "angolo", "angolo_std", "t2", "spe"],
    "coerenza": ["coerenza"],
}
FAMIGLIA_DI = {s: f for f, ss in FAMIGLIE.items() for s in ss}
PREF_K = {"k1": 0, "k5": 1, "k10": 2}                # a parità di AUROC, k più piccolo prima


# =====================================================================================
# caricamento
# =====================================================================================

def scarica_punto(project, versione, punto, cartella):
    """estrae <punto>/embeddings.npz e summary.json del job estrai_vettori in cartella/versione (se mancano)"""
    dest = f"{cartella}/{versione}"
    npz = f"{dest}/{punto}/embeddings.npz"
    summary = f"{dest}/summary.json"
    if os.path.exists(npz) and os.path.exists(summary):
        return npz, summary
    os.makedirs(cartella, exist_ok=True)
    zp = project.get_artifact(f"anomaly_results_vec_emb_{versione}").download(
        f"{cartella}/_tmp_{versione}.zip", overwrite=True)
    with zipfile.ZipFile(zp) as z:
        nomi = set(z.namelist())
        if f"{punto}/embeddings.npz" not in nomi:
            disponibili = sorted({n.split("/")[0] for n in nomi if n.endswith("embeddings.npz")})
            raise Exception(f"{punto} non presente in anomaly_results_vec_emb_{versione}: disponibili {disponibili}")
        z.extract(f"{punto}/embeddings.npz", dest)
        z.extract("summary.json", dest)
    os.remove(zp)
    return npz, summary


def leggi_ids(percorso_npz):
    """ID dei quattro gruppi e % allagata delle anomale, senza caricare i vettori"""
    with np.load(percorso_npz) as npz:
        attese = {f"{gr}_ids" for gr in GRUPPI} | {"anom_flood"}
        if attese - set(npz.files):
            raise Exception(f"chiavi mancanti nel npz: {sorted(attese - set(npz.files))}")
        ids = {gr: npz[f"{gr}_ids"].astype(str) for gr in GRUPPI}
        flood = npz["anom_flood"].astype(np.float64)
    if not len(flood) == len(ids["anom"]):
        raise Exception("anom_flood non allineato alle anomale")
    return ids, flood


def controlla_gruppi(ids):
    """nessun ID duplicato dentro un gruppo, nessuna serie normale in due gruppi"""
    for gr in GRUPPI:
        if not len(set(ids[gr])) == len(ids[gr]):
            raise Exception(f"ID duplicati dentro {gr}")
    for a, b in (("fit", "thr"), ("fit", "normal"), ("thr", "normal")):
        if set(ids[a]) & set(ids[b]):
            raise Exception(f"serie in comune tra {a} e {b}")


def carica_punteggi(project, job_name, ids, prefisso="punteggi_ad", cartella="."):
    """artifact <prefisso>_<job_name> (punteggi_ad o punteggi_knn): ({chiave: {"thr", "test"}}, componenti,
    parametri). Controlla che le serie siano le stesse (e nello stesso ordine) di ids"""
    zp = project.get_artifact(f"{prefisso}_{job_name}").download(
        f"{cartella}/{prefisso}_{job_name}.zip", overwrite=True)
    with zipfile.ZipFile(zp) as z:
        with np.load(io.BytesIO(z.read("scores.npz"))) as npz:
            for gr in GRUPPI:
                if not np.array_equal(npz[f"{gr}_ids"].astype(str), ids[gr]):
                    raise Exception(f"{prefisso}_{job_name}: serie {gr} diverse da quelle del notebook")
            S = {k[:-len("__thr")]: None for k in npz.files if k.endswith("__thr")}
            for k in S:
                S[k] = {"thr": npz[f"{k}__thr"].astype(np.float64), "test": npz[f"{k}__test"].astype(np.float64)}
        comp = pd.DataFrame(json.loads(z.read("componenti.json")))
        par = json.loads(z.read("parametri.json"))
    os.remove(zp)
    return S, comp, par


# =====================================================================================
# divisioni
# =====================================================================================

def meta_casuale(n, seed):
    """due metà disgiunte di range(n), ordinate"""
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(perm[:n // 2]), np.sort(perm[n // 2:])


def divisione_stratificata(y, seed):
    """due metà del test con la stessa quota di normali e anomale: (A, B) indici ordinati"""
    rng = np.random.default_rng(seed)
    A, B = [], []
    for classe in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == classe))
        A.append(idx[:len(idx) // 2])
        B.append(idx[len(idx) // 2:])
    return np.sort(np.concatenate(A)), np.sort(np.concatenate(B))


# =====================================================================================
# metriche
# =====================================================================================

def auroc(y, s):
    if not ((y == 0).any() and (y == 1).any()):
        raise Exception("auroc: servono sia normali sia anomale")
    return float(roc_auc_score(y, s))


def auroc_fascia(y, s, flood, lo, hi):
    """AUROC con tutte le normali e solo le anomale con lo < % allagata <= hi (nan se la fascia è vuota)"""
    tieni = (y == 0) | ((flood > lo) & (flood <= hi))
    if not (y[tieni] == 1).any():
        return np.nan
    return auroc(y[tieni], s[tieni])


def pesi_bootstrap(y, n_boot, seed):
    """(n_boot, len(y)): quante volte ogni serie è estratta, ricampionando normali e anomale separatamente
    (ogni ricampionamento ha lo stesso numero di normali e anomale del campione)"""
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(y)))
    for classe in (0, 1):
        idx = np.flatnonzero(y == classe)
        W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=n_boot)
    return W


def auroc_pesato(s, y, W):
    """AUROC per ogni riga di pesi W (n_boot, N): (n_boot,). I pari merito sono ordinati in modo arbitrario,
    trascurabile con score continui"""
    o = np.argsort(s, kind="stable")
    ys, Ws = y[o], W[:, o]
    neg = Ws * (ys == 0)
    pos = Ws * (ys == 1)
    neg_prima = np.cumsum(neg, axis=1) - neg             # peso delle normali con score più basso
    return (pos * neg_prima).sum(1) / (pos.sum(1) * neg.sum(1))


def confronto(s1, s2, y, W):
    """s1 contro s2 sulle stesse serie: (Δ AUROC, quota di ricampionamenti W in cui s1 batte s2;
    i pari merito contano metà, quindi due score uguali danno 0.5)"""
    delta = auroc(y, s1) - auroc(y, s2)
    diff = auroc_pesato(s1, y, W) - auroc_pesato(s2, y, W)
    p = float((diff > 0).mean() + 0.5 * (diff == 0).mean())
    return delta, p


def ic(v, livello=0.90):
    """intervallo dei quantili centrali come testo"""
    a = (1 - livello) / 2
    return f"{np.quantile(v, a):.3f}–{np.quantile(v, 1 - a):.3f}"


# =====================================================================================
# scelta e fusione degli score
# =====================================================================================

def semplicita(score, parametro):
    """chiave di ordinamento: più piccola = più semplice (score, poi m, poi k)"""
    pezzi = parametro.split("_")
    m = next((int(p[1:]) for p in pezzi if p.startswith("m") and p[1:].isdigit()), 0)
    k = next((PREF_K.get(p, 9) for p in pezzi if p.startswith("k") and p[1:].isdigit()), 0)
    return (FAMIGLIE[FAMIGLIA_DI[score]].index(score), m, k)


def percentile_rif(s_rif, s):
    """percentile di s rispetto agli score di riferimento, sempre in (0, 1) (serve a norm.ppf nella gls)"""
    r = np.sort(s_rif)
    return (np.searchsorted(r, s, side="right") + 0.5) / (len(r) + 1)


def pesi_fondi(P_thr, regola, idx_rif, forze=None):
    """pesi della fusione degli z, normalizzati a somma 1.
    media_z: uguali | gls: Σ⁻¹·1 (meno peso agli score ridondanti) | fisher: Σ⁻¹·d (anche la forza di ciascuno).
    Σ = correlazione degli z sulle normali di riferimento (Ledoit-Wolf), d = separazione di ogni score"""
    m = P_thr.shape[1]
    if regola == "media_z":
        return np.full(m, 1 / m)
    S = ledoit_wolf(norm.ppf(P_thr[idx_rif]))[0]
    if regola == "gls":
        b = np.ones(m)
    elif regola == "fisher":
        if forze is None or not len(forze) == m:
            raise Exception("fisher: serve la separazione d di ogni score (forze)")
        b = np.asarray(forze, dtype=float)
    else:
        raise Exception(f"regola senza pesi: {regola}")
    w = np.clip(np.linalg.solve(S, b), 0, None)          # nessun peso negativo: uno score non deve "sottrarre"
    if not w.sum() > 0:
        raise Exception(f"{regola}: pesi tutti nulli")
    return w / w.sum()


def fondi(P_thr, P_te, regola, idx_rif, forze=None):
    """fusione di m score già in percentile, P_thr (N_thr, m) e P_te (N_test, m): (score thr, score test).
    media: media dei percentili | max: il più alto | media_z, gls, fisher: media pesata degli z dei percentili,
    con i pesi di pesi_fondi"""
    if not P_thr.shape[1] == P_te.shape[1]:
        raise Exception("fondi: numero di score diverso tra thr e test")
    if P_thr.shape[1] == 1 or regola == "media":
        return P_thr.mean(1), P_te.mean(1)
    if regola == "max":
        return P_thr.max(1), P_te.max(1)
    w = pesi_fondi(P_thr, regola, idx_rif, forze)
    return norm.ppf(P_thr) @ w, norm.ppf(P_te) @ w

def ids_locali(project, versione, punto, cartella):
    """ID e % allagata in un file piccolo (cartella/ids_<versione>.npz); i vettori vengono scaricati, letti e cancellati"""
    piccolo = f"{cartella}/ids_{versione}.npz"
    if not os.path.exists(piccolo):
        npz, _ = scarica_punto(project, versione, punto, cartella)
        ids, flood = leggi_ids(npz)
        np.savez(piccolo, **{f"{gr}_ids": ids[gr] for gr in GRUPPI}, anom_flood=flood)
        shutil.rmtree(f"{cartella}/{versione}", ignore_errors=True)        # vettori e summary: non servono più
    with np.load(piccolo) as f:
        return {gr: f[f"{gr}_ids"].astype(str) for gr in GRUPPI}, f["anom_flood"].astype(np.float64)


def griglia_pesi(m, passo=0.05):
    """tutti i vettori di m pesi >= 0 a passo fisso con somma 1"""
    n = int(round(1 / passo))
    def gen(resto, k):
        if k == 1:
            yield (resto,)
            return
        for i in range(resto + 1):
            for t in gen(resto - i, k - 1):
                yield (i,) + t
    return np.array(list(gen(n, m)), dtype=float) / n

# =====================================================================================
# soglie
# =====================================================================================

def soglia_fa(s_cal, fa):
    """quantile (1 - fa) degli score delle normali di calibrazione"""
    return float(np.quantile(s_cal, 1 - fa, method="higher"))


def metriche_soglia(s, y, t, flood=None, fasce=None):
    """FA reale, recall e, se date, recall per fascia di % allagata (anomale con lo < % <= hi)"""
    al = s > t
    out = {"soglia": t, "FA reale": al[y == 0].mean(), "recall": al[y == 1].mean(),
           "TP": int((al & (y == 1)).sum()), "FP": int((al & (y == 0)).sum()),
           "FN": int((~al & (y == 1)).sum()), "TN": int((~al & (y == 0)).sum())}
    if flood is not None and fasce is not None:
        for lo, hi in zip(fasce[:-1], fasce[1:]):
            sel = (y == 1) & (flood > lo) & (flood <= hi)
            out[f"recall {lo}-{hi}%"] = al[sel].mean() if sel.any() else np.nan
    return out


def regole_fa(s_cal, s_test, y, fas, flood=None, fasce=None):
    """per ogni FA obiettivo: soglia dalle normali di calibrazione e metriche sul test, {"FA 5%": {...}}"""
    out = {}
    for fa in fas:
        m = metriche_soglia(s_test, y, soglia_fa(s_cal, fa), flood, fasce)
        m["precisione"] = m["TP"] / (m["TP"] + m["FP"]) if m["TP"] + m["FP"] else 0.0
        m["F1"] = 2 * m["precisione"] * m["recall"] / (m["precisione"] + m["recall"]) if m["TP"] else 0.0
        out[f"FA {fa:.0%}"] = m
    return out


# =====================================================================================
# grafici
# =====================================================================================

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


# =====================================================================================
# divisioni salvate: tutti i notebook dei punti usano le stesse
# =====================================================================================

def salva_divisioni(percorso, versione, seed, ids, idx_rif, idx_cal, test_a):
    test_ids = np.r_[ids["normal"], ids["anom"]]
    with open(percorso, "w") as f:
        json.dump({"versione": versione, "seed": seed,
                   "thr_riferimento": ids["thr"][idx_rif].tolist(), "thr_calibrazione": ids["thr"][idx_cal].tolist(),
                   "test_A": test_ids[test_a].tolist()}, f, indent=1)


def verifica_divisioni(percorso, ids, idx_rif, idx_cal, test_a):
    """controlla che le divisioni calcolate qui coincidano con quelle salvate da un altro notebook
    (stessi ID nelle stesse metà). Si confrontano gli ID come liste ordinate: nel test una località può
    comparire sia tra le normali sia tra le anomale, quindi un ID non basta a individuare la riga"""
    with open(percorso) as f:
        d = json.load(f)
    test_ids = np.r_[ids["normal"], ids["anom"]]
    for nome, qui in (("thr_riferimento", ids["thr"][idx_rif]), ("thr_calibrazione", ids["thr"][idx_cal]),
                      ("test_A", test_ids[test_a])):
        if not sorted(d[nome]) == sorted(qui.tolist()):
            raise Exception(f"{nome}: divisione diversa da quella salvata in {percorso} "
                            f"(seed {d['seed']}, versione {d['versione']})")


# =====================================================================================
# analisi di un punto: tabelle a partire dagli score {chiave: {"thr", "test"}} e dai componenti
# =====================================================================================

def panoramica(comp, S, y, idx):
    """componenti con l'AUROC sul sottoinsieme idx del test, indicizzati per chiave"""
    P = comp.copy()
    P["score_k"] = P["score"] + " " + P["parametro"].str.replace("-", "", regex=False)
    P["AUROC A"] = [auroc(y[idx], S[k]["test"][idx]) for k in P["chiave"]]
    return P.set_index("chiave")


def migliore(P, sel):
    """chiave con AUROC A più alto tra le righe selezionate"""
    r = P[sel]
    if not len(r) > 0:
        raise Exception("nessuno score per questa selezione")
    return r["AUROC A"].idxmax()


def nome_score(P, c):
    return f"{P.at[c, 'spazio']} {P.at[c, 'score_k']}"


def riga_confronto(P, S, c1, c2, y, idx, W, **etichette):
    """una riga di confronto appaiato tra due score (chiavi di S) sul sottoinsieme idx"""
    d, p = confronto(S[c1]["test"][idx], S[c2]["test"][idx], y[idx], W)
    return {**etichette, "primo": nome_score(P, c1), "AUROC primo": auroc(y[idx], S[c1]["test"][idx]),
            "secondo": nome_score(P, c2), "AUROC secondo": auroc(y[idx], S[c2]["test"][idx]), "Δ": d, "P(Δ>0)": p}


def in_percentile(s, idx_rif):
    """(thr, test) di uno score {"thr", "test"} in percentile rispetto alle normali di riferimento"""
    rif = s["thr"][idx_rif]
    return percentile_rif(rif, s["thr"]), percentile_rif(rif, s["test"])


def score_late(s_opt, s_sar, w, idx_rif, regola="media"):
    """late fusion di uno score OPT e uno SAR: {"thr", "test"}. media: w * p_OPT + (1 - w) * p_SAR"""
    p_o, p_s = in_percentile(s_opt, idx_rif), in_percentile(s_sar, idx_rif)
    if regola == "media":
        return {"thr": w * p_o[0] + (1 - w) * p_s[0], "test": w * p_o[1] + (1 - w) * p_s[1]}
    if regola == "max":
        return {"thr": np.maximum(p_o[0], p_s[0]), "test": np.maximum(p_o[1], p_s[1])}
    raise Exception(f"regola non valida: {regola}")


def tabella_late(P, S, punto, y, idx, W, idx_rif):
    """late fusion di un punto: per ogni spazio e score presente su OPT e SAR, media e max dei percentili,
    contro l'early (OPT+SAR) dello stesso spazio e score; poi i migliori OPT e SAR contro il migliore OPT+SAR"""
    Pp = P[P["punto"] == punto]
    righe = []
    def aggiungi(nome, s_late, c_early):
        d, p = confronto(s_late["test"][idx], S[c_early]["test"][idx], y[idx], W)
        righe.append({"late": nome, "AUROC late": auroc(y[idx], s_late["test"][idx]),
                      "early": nome_score(P, c_early), "AUROC early": P.at[c_early, "AUROC A"],
                      "Δ late-early": d, "P(Δ>0)": p})
    mono = Pp[Pp["blocco"].isin(["OPT", "SAR"])]
    for (sp, sk), g in mono.groupby(["spazio", "score_k"]):
        if not set(g["blocco"]) == {"OPT", "SAR"}:
            continue
        c_o, c_s = g.index[g["blocco"] == "OPT"][0], g.index[g["blocco"] == "SAR"][0]
        early = Pp[(Pp["blocco"] == "OPT+SAR") & (Pp["spazio"] == sp) & (Pp["score_k"] == sk)]
        if not len(early) == 1:
            continue
        for regola in ("media", "max"):
            aggiungi(f"{sp} {sk} | {regola}", score_late(S[c_o], S[c_s], 0.5, idx_rif, regola), early.index[0])
    c_o, c_s = migliore(Pp, Pp["blocco"] == "OPT"), migliore(Pp, Pp["blocco"] == "SAR")
    c_cat = migliore(Pp, Pp["blocco"] == "OPT+SAR")
    for regola in ("media", "max"):
        aggiungi(f"migliori: {nome_score(P, c_o)} + {nome_score(P, c_s)} | {regola}",
                 score_late(S[c_o], S[c_s], 0.5, idx_rif, regola), c_cat)
    return pd.DataFrame(righe).set_index("late")


def curva_pesi(s_opt, s_sar, idx_rif, y, idx, W, pesi):
    """AUROC della late fusion w * p_OPT + (1 - w) * p_SAR per ogni w, sul sottoinsieme idx:
    (auroc (n_pesi,), bootstrap (n_pesi, n_boot), w vincente in ogni ricampionamento)"""
    tests = [score_late(s_opt, s_sar, w, idx_rif)["test"][idx] for w in pesi]
    auc = np.array([auroc(y[idx], t) for t in tests])
    boot = np.stack([auroc_pesato(t, y[idx], W) for t in tests])
    return auc, boot, np.asarray(pesi)[boot.argmax(0)]


def riga_migliore(nome, S, chiave, descrizione, y, idx, W, flood, fasce, **extra):
    """riga di riepilogo di uno score: AUROC e IC sul sottoinsieme idx, AUROC per fascia"""
    s = S[chiave]["test"][idx]
    r = {"configurazione": nome, "score": descrizione, "AUROC": auroc(y[idx], s),
         "IC 90%": ic(auroc_pesato(s, y[idx], W)), **extra}
    for lo, hi in zip(fasce[:-1], fasce[1:]):
        r[f"{lo}-{hi}%"] = auroc_fascia(y[idx], s, flood[idx], lo, hi)
    r["chiave"] = chiave
    return r


# =====================================================================================
# combinazione tra punti
# =====================================================================================

def carica_scelta(project, percorso, ids, idx_rif, cartella="."):
    """rappresentanti salvati da un notebook di punto: {nome: {"thr", "test"}} e info.
    Ogni rappresentante usa il suo "job" se lo ha, altrimenti quello del file.
    La late viene ricostruita dai componenti e dal peso salvati."""
    with open(percorso) as f:
        d = json.load(f)

    cache = {}                                          # ogni job viene scaricato una volta sola
    def score_di(job):
        if job not in cache:
            a, b, job_name = job.split("_", 2)          # "punteggi_knn_<job>" -> "punteggi", "knn", "<job>"
            cache[job] = carica_punteggi(project, job_name, ids, prefisso=f"{a}_{b}", cartella=cartella)[0]
        return cache[job]

    rep, info = {}, {}
    for conf, m in d["migliori"].items():
        nome = conf if conf.startswith(d["punto"]) else f"{d['punto']} {conf}"
        if m["chiave"].startswith("late|"):
            L = d["late"]
            job = L.get("job", d["job"])
            S = score_di(job)
            for c in (L["OPT"], L["SAR"]):
                if c not in S:
                    raise Exception(f"{percorso}: componente della late {c} non presente nel job {job}")
            s = score_late(S[L["OPT"]], S[L["SAR"]], L["w_ottico"], idx_rif)
        else:
            job = m.get("job", d["job"])
            S = score_di(job)
            if m["chiave"] not in S:
                raise Exception(f"{percorso}: {m['chiave']} non presente nel job {job}")
            s = S[m["chiave"]]
        rep[nome] = {"thr": s["thr"], "test": s["test"]}
        info[nome] = {"punto": d["punto"], "versione": d["versione"], "score": m["score"], "chiave": m["chiave"],
                      "job": job, "AUROC A salvato": m["AUROC A"]}
    return rep, info


def d_da_auroc(a):
    """separazione (in deviazioni standard) di due gaussiane di uguale varianza con questo AUROC"""
    return np.sqrt(2) * norm.ppf(np.clip(a, 1e-6, 1 - 1e-6))


def auroc_prevista_media(a1, a2, rho):
    """AUROC attesa della media di due score con AUROC a1, a2 e correlazione rho (stessa nelle due classi),
    nel modello gaussiano: d_media = (d1 + d2) / sqrt(2 (1 + rho))"""
    d = (d_da_auroc(a1) + d_da_auroc(a2)) / np.sqrt(2 * (1 + rho))
    return float(norm.cdf(d / np.sqrt(2)))


def quota_minima_debole(rho):
    """quanto deve valere il più debole (d2 / d1) perché la media batta il più forte"""
    return float(np.sqrt(2 * (1 + rho)) - 1)