import io, os, json, time, shutil, zipfile
import numpy as np
import torch
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.metrics import roc_auc_score
from digitalhub_runtime_python import handler
import digitalhub as dh


# =====================================================================================
# parti comuni ai due handler
# =====================================================================================

CANALI = {"encoder": 16, "encoder_fine": 16, "pre_proj": 128, "pre_proj_fine": 128, "pre_proj_ms": 128}
GRUPPI = ("fit", "thr", "normal", "anom")
MODALITA = {"OPT": "q", "SAR": "k"}                 # nome -> suffisso della chiave nel npz
BLOCCHI = {"OPT": 1, "SAR": 1, "OPT+SAR": 2}        # blocco -> numero di modalità
VALIDE = {"euc", "coseno", "lw", "coseno_mod", "lw_blocchi"}
SOLO_CONCAT = {"coseno_mod", "lw_blocchi"}          # distanze che hanno senso solo su OPT+SAR
BLOCCHI_VALIDI = ("OPT", "SAR", "OPT+SAR")
EPS = 1e-6                                          # sotto questa std una dimensione (o un canale) è morta


def lista(s, sep=","):
    return [x.strip() for x in str(s).split(sep) if x.strip()]


def carica_embedding(project, versione, sorgenti):
    """emb[punto] = {"X": {gruppo: {"OPT": array, "SAR": array}}, "C", "g"} e IDS[gruppo]"""
    zp = project.get_artifact(f"anomaly_results_vec_emb_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)
    emb, IDS = {}, None
    with zipfile.ZipFile(zp) as z:
        for pt, cart in sorgenti.items():
            nome = f"{cart}/embeddings.npz"
            if nome not in z.namelist():
                raise Exception(f"{nome} non presente in anomaly_results_vec_emb_{versione}")
            if cart not in CANALI:
                raise Exception(f"{cart}: numero di canali non presente in CANALI")
            with np.load(io.BytesIO(z.read(nome))) as npz:
                X = {gr: {mod: npz[f"{gr}_{s}"].astype(np.float32) for mod, s in MODALITA.items()} for gr in GRUPPI}
                ids = {gr: npz[f"{gr}_ids"].astype(str) for gr in GRUPPI}

            C = CANALI[cart]
            D = X["fit"]["OPT"].shape[1]
            g = int(round(np.sqrt(D / C)))
            if C * g * g != D:
                raise Exception(f"{pt}: {D} dimensioni non sono {C} canali x griglia quadrata")
            if IDS is None:
                IDS = ids
            elif any(not np.array_equal(ids[gr], IDS[gr]) for gr in GRUPPI):
                raise Exception(f"{pt}: serie diverse dagli altri punti")
            emb[pt] = {"X": X, "C": C, "g": g}
            print(f"{pt} (da {cart}): {C} canali, griglia {g}x{g}, {D} dimensioni per modalità", flush=True)
    os.remove(zp)
    return emb, IDS


def riduci_griglia(X, C, g, G):
    """(N, C*g*g) -> (N, C*G*G): media su blocchi fb x fb (colonne ordinate canale -> riga -> colonna)"""
    if G == g:
        return X
    if g % G:
        raise Exception(f"griglia {g}x{g} non riducibile a {G}x{G}")
    fb = g // G
    return X.reshape(len(X), C, G, fb, G, fb).mean(axis=(3, 5)).reshape(len(X), -1)


def unisci(Xg, gr, blocco):
    """vettori di un gruppo per un blocco: una modalità, oppure [OPT | SAR] affiancate"""
    if blocco in MODALITA:
        return Xg[gr][blocco]
    return np.concatenate([Xg[gr]["OPT"], Xg[gr]["SAR"]], axis=1)


def dim_lw_ok(D, N, max_dim_lw, rapporto_min_lw):
    return D <= min(max_dim_lw, N / rapporto_min_lw)


def standardizza(F):
    """trasformazione (X - mu) / sd con mu e sd stimati su F"""
    mu, sd = F.mean(0), F.std(0) + 1e-8
    return lambda X: ((X - mu) / sd).astype(np.float32)


def prepara(F, dist, Dm):
    """trasformazione stimata su fit_knn, dopo la quale la distanza è euclidea: (trasformazione, info).
    Dm = dimensioni di una modalità (per coseno_mod e lw_blocchi)"""
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if dist == "coseno":
        return (lambda X: nrm(X).astype(np.float32)), {}
    if dist == "coseno_mod":
        return (lambda X: np.concatenate([nrm(X[:, :Dm]), nrm(X[:, Dm:])], axis=1).astype(np.float32)), {}
    if dist == "lw_blocchi":
        t_o, i_o = prepara(F[:, :Dm], "lw", Dm)
        t_s, i_s = prepara(F[:, Dm:], "lw", Dm)
        return ((lambda X: np.concatenate([t_o(X[:, :Dm]), t_s(X[:, Dm:])], axis=1)),
                {"shrinkage_OPT": i_o["shrinkage"], "shrinkage_SAR": i_s["shrinkage"]})

    std = standardizza(F)
    if dist == "euc":
        return std, {}
    if dist == "lw":
        Z = std(F)
        sub = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 5000), replace=False)].astype(np.float64)
        alpha = float(ledoit_wolf_shrinkage(sub))
        Z64 = Z.astype(np.float64)
        lam, V = np.linalg.eigh(Z64.T @ Z64 / len(Z))
        lam = (1 - alpha) * lam + alpha * lam.mean()            # autovalori schiacciati verso la media
        W = (V / np.sqrt(lam)).astype(np.float32)
        return (lambda X: std(X) @ W), {"shrinkage": alpha, "autovalore_min": float(lam.min()),
                                         "autovalore_max": float(lam.max())}
    raise Exception(f"distanza non valida: {dist}")


def knn_multi(T, F, ks, blocco, device):
    """per ogni k: media delle distanze dai k vicini in F (su GPU, a blocchi)"""
    kmax = max(ks)
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    nF = (Fg ** 2).sum(1)
    div = torch.arange(1, kmax + 1, device=device, dtype=torch.float32)
    out = {k: [] for k in ks}
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        d = ((t ** 2).sum(1, keepdim=True) + nF[None] - 2 * t @ Fg.T).clamp_min(0)
        v = torch.topk(d, kmax, dim=1, largest=False).values.sqrt()
        m = (torch.cumsum(v, 1) / div).cpu().numpy()
        for k in ks:
            out[k].append(m[:, k - 1])
    del Fg, nF
    if device == "cuda":
        torch.cuda.empty_cache()
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


def knn_indici(T, F, k, blocco, device):
    """indici dei k vicini in F di ogni riga di T, (N, k)"""
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    nF = (Fg ** 2).sum(1)
    out = []
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        d = (t ** 2).sum(1, keepdim=True) + nF[None] - 2 * t @ Fg.T
        out.append(torch.topk(d, k, dim=1, largest=False).indices.cpu().numpy())
    del Fg, nF
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def contributi(T, F, idx, blocco, device):
    """per ogni riga di T: differenza al quadrato da ciascuno dei suoi vicini, colonna per colonna,
    mediata sui vicini, (N, D). La somma sulle colonne è la distanza al quadrato media dai vicini"""
    Fg = torch.as_tensor(F, dtype=torch.float32, device=device)
    out = []
    for i in range(0, len(T), blocco):
        t = torch.as_tensor(T[i:i + blocco], dtype=torch.float32, device=device)
        v = Fg[torch.as_tensor(idx[i:i + blocco], device=device)]          # (b, k, D)
        out.append(((t[:, None, :] - v) ** 2).mean(1).cpu().numpy())
    del Fg
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def pubblica(project, nome_artifact, out_root):
    shutil.make_archive(out_root, "zip", out_root)
    project.log_artifact(name=nome_artifact, source=f"{out_root}.zip", kind="artifact")
    shutil.rmtree(out_root, ignore_errors=True)
    os.remove(f"{out_root}.zip")


# =====================================================================================
# handler 1: score kNN per punto, griglia, blocco, distanza e k
# =====================================================================================

@handler()
def knn_punteggi(
    job_name: str = "test",
    versione: str = "",
    sorgenti: str = "encoder=encoder_fine,pre_proj=pre_proj",   # nome del punto = cartella nello zip
    multigriglia: str = "encoder,pre_proj",                     # punti su cui provare anche le griglie più grossolane
    griglie: str = "16,8,4",                                    # griglie candidate (se più grossolane di quella del training)
    griglia_min: int = 4,                                       # nessun punto scende sotto questa griglia
    distanze: str = "euc,coseno,lw",                            # su OPT, SAR e OPT+SAR
    distanze_concat: str = "coseno_mod,lw_blocchi",             # solo su OPT+SAR
    ks: str = "1,2,5,10,20",
    max_dim_lw: int = 4096,                                     # limite di calcolo della lw
    rapporto_min_lw: float = 5.0,                               # almeno rapporto_min_lw serie di fit per dimensione
    blocco: int = 2000,                                         # serie per blocco nel calcolo delle distanze su GPU
):
    SORGENTI = dict(x.split("=") for x in lista(sorgenti))
    MULTIGRIGLIA = set(lista(multigriglia))
    GRIGLIE = [int(x) for x in lista(griglie)]
    DISTANZE, DISTANZE_CONCAT = lista(distanze), lista(distanze_concat)
    KS = sorted(int(x) for x in lista(ks))
    max_dim_lw, rapporto_min_lw, blocco, griglia_min = int(max_dim_lw), float(rapporto_min_lw), int(blocco), int(griglia_min)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if set(DISTANZE + DISTANZE_CONCAT) - VALIDE:
        raise Exception(f"distanze non valide: {set(DISTANZE + DISTANZE_CONCAT) - VALIDE}")
    print(f"device {device} | versione {versione} | sorgenti {SORGENTI} | griglie {GRIGLIE} su {sorted(MULTIGRIGLIA)} "
          f"(minima {griglia_min}x{griglia_min}) | distanze {DISTANZE} + {DISTANZE_CONCAT} (solo OPT+SAR) | k {KS}",
          flush=True)

    project = dh.get_project("floods")
    emb, IDS = carica_embedding(project, versione, SORGENTI)
    N_fit = len(IDS["fit"])
    y = np.r_[np.zeros(len(IDS["normal"])), np.ones(len(IDS["anom"]))]
    print(f"fit_knn {N_fit} | thr {len(IDS['thr'])} | test {len(y)} ({len(IDS['normal'])} normali, "
          f"{len(IDS['anom'])} anomale)", flush=True)

    # ---------- piano: quali componenti calcolare ----------
    def griglie_da_provare(pt, g):
        """griglia del training + quelle più grossolane in GRIGLIE che dividono g, mai sotto griglia_min"""
        if pt not in MULTIGRIGLIA:
            return [g]
        return sorted({g} | {G for G in GRIGLIE if griglia_min <= G < g and g % G == 0}, reverse=True)

    def piano(pt, C, g):
        out = []
        gr_prova = griglie_da_provare(pt, g)
        for nome_b, n_mod in BLOCCHI.items():
            for dist in DISTANZE + (DISTANZE_CONCAT if nome_b == "OPT+SAR" else []):
                if dist not in ("lw", "lw_blocchi"):
                    out += [(pt, G, nome_b, dist) for G in gr_prova]
                    continue
                n_sb = 1 if dist == "lw_blocchi" else n_mod        # lw_blocchi sbianca una modalità alla volta
                ok = [G for G in gr_prova if dim_lw_ok(n_sb * C * G * G, N_fit, max_dim_lw, rapporto_min_lw)]
                saltate = [G for G in gr_prova if G not in ok]
                if saltate:
                    print(f"{pt} {nome_b} {dist}: saltata a {', '.join(f'{G}x{G}' for G in saltate)} "
                          f"(troppe dimensioni)", flush=True)
                out += [(pt, G, nome_b, dist) for G in ok]
        return out

    # ---------- score ----------
    risultati, componenti = {}, []
    for pt, e in emb.items():
        C, g = e["C"], e["g"]
        comp = piano(pt, C, g)
        for G in sorted({c[1] for c in comp}, reverse=True):
            Xg = {gr: {mod: riduci_griglia(e["X"][gr][mod], C, g, G) for mod in MODALITA} for gr in GRUPPI}
            Dm = C * G * G
            for nome_b in BLOCCHI:
                dist_b = [c[3] for c in comp if c[1] == G and c[2] == nome_b]
                if not dist_b:
                    continue
                F, Th = unisci(Xg, "fit", nome_b), unisci(Xg, "thr", nome_b)
                T = np.concatenate([unisci(Xg, "normal", nome_b), unisci(Xg, "anom", nome_b)])   # normali, poi anomale

                for dist in dist_b:
                    tr, inf = prepara(F, dist, Dm)
                    Ft = tr(F)
                    s_thr, s_test = knn_multi(tr(Th), Ft, KS, blocco, device), knn_multi(tr(T), Ft, KS, blocco, device)
                    chiave = f"{pt}__g{G}__{nome_b}__{dist}"
                    for k in KS:
                        risultati[f"{chiave}__k{k}__thr"] = s_thr[k]
                        risultati[f"{chiave}__k{k}__test"] = s_test[k]
                    auc = float(roc_auc_score(y, s_test[KS[0]]))
                    componenti.append({"punto": pt, "griglia": G, "blocco": nome_b, "distanza": dist,
                                       "D": int(F.shape[1]), "N/D": N_fit / F.shape[1], **inf,
                                       f"AUROC k{KS[0]}": auc})
                    print(f"{pt} {G}x{G} {nome_b} {dist}: D {F.shape[1]} | AUROC k{KS[0]} {auc:.3f}"
                          + (f" | shrinkage {inf['shrinkage']:.3f}" if "shrinkage" in inf else ""), flush=True)
                    del Ft
                del F, Th, T
            del Xg
    print(f"totale {len(componenti)} componenti", flush=True)

    # ---------- salvataggio ----------
    out_root = f"/data/knn_punteggi_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/scores.npz", **{f"{gr}_ids": IDS[gr] for gr in GRUPPI}, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(componenti, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "sorgenti": SORGENTI, "multigriglia": sorted(MULTIGRIGLIA),
                   "griglie": GRIGLIE, "griglia_min": griglia_min, "distanze": DISTANZE,
                   "distanze_concat": DISTANZE_CONCAT, "ks": KS, "max_dim_lw": max_dim_lw,
                   "rapporto_min_lw": rapporto_min_lw, "n_fit_knn": N_fit, "device": device}, f, indent=2)
    pubblica(project, f"knn_punteggi_{job_name}", out_root)
    return f"TERMINATO -> knn_punteggi_{job_name} ({len(componenti)} componenti x {len(KS)} k)"


# =====================================================================================
# handler 2: quota_modalita -> INCOLLA QUI il tuo handler quota_modalita (non era nel file che ho)
# =====================================================================================

# @handler()
# def quota_modalita(...):
#     ...


# =====================================================================================
# handler 3: geometria delle normali (varianza per canale, spettro, struttura spaziale, CCA OPT<->SAR)
# =====================================================================================

SPAZI_VALIDI = ("grezzo", "std", "std_canale")


def leggi_configurazioni(s):
    """'encoder_fine:16,8,4;pre_proj:4' -> {"encoder_fine": [16, 8, 4], "pre_proj": [4]}"""
    out = {}
    for parte in lista(s, ";"):
        if ":" not in parte:
            raise Exception(f"configurazione non valida: {parte} (atteso punto:griglia,griglia)")
        pt, gg = parte.split(":")
        out[pt.strip()] = sorted({int(x) for x in lista(gg)}, reverse=True)
    return out


def leggi_fit(z, punto):
    """vettori di fit di un punto: {"OPT": (N, D), "SAR": (N, D)} e ID"""
    nome = f"{punto}/embeddings.npz"
    if nome not in z.namelist():
        raise Exception(f"{nome} non presente nello zip")
    with np.load(io.BytesIO(z.read(nome))) as npz:
        X = {mod: npz[f"fit_{s}"].astype(np.float32) for mod, s in MODALITA.items()}
        ids = npz["fit_ids"].astype(str)
    for mod in MODALITA:
        if not len(X[mod]) == len(ids):
            raise Exception(f"{punto} {mod}: {len(X[mod])} righe, {len(ids)} ID")
        if not np.isfinite(X[mod]).all():
            raise Exception(f"{punto} {mod}: NaN o inf")
    return X, ids


def momenti(X, meta, device, blocco):
    """due passate su X (N, D) in float64:
    1) media esatta mu
    2) per ogni metà h: n_h, s_h = somma(x - mu), M_h = somma (x - mu)(x - mu)^T
       per dimensione: momenti centrali 3 e 4, numero di zeri esatti nei valori grezzi"""
    N, D = X.shape
    mu = torch.zeros(D, dtype=torch.float64, device=device)
    for i in range(0, N, blocco):
        mu += torch.as_tensor(X[i:i + blocco], device=device).double().sum(0)
    mu /= N

    M = [torch.zeros(D, D, dtype=torch.float64, device=device) for _ in range(2)]
    s = [torch.zeros(D, dtype=torch.float64, device=device) for _ in range(2)]
    n = [0, 0]
    m3 = torch.zeros(D, dtype=torch.float64, device=device)
    m4 = torch.zeros(D, dtype=torch.float64, device=device)
    zeri = torch.zeros(D, dtype=torch.float64, device=device)
    for i in range(0, N, blocco):
        grezzo = torch.as_tensor(X[i:i + blocco], device=device)
        x = grezzo.double() - mu
        h = torch.as_tensor(meta[i:i + blocco], device=device)
        for k in (0, 1):
            xk = x[h == k]
            M[k] += xk.T @ xk
            s[k] += xk.sum(0)
            n[k] += len(xk)
        x2 = x * x
        m3 += (x2 * x).sum(0)
        m4 += (x2 * x2).sum(0)
        zeri += (grezzo == 0).sum(0).double()
    return {"mu": mu, "M": M, "s": s, "n": n, "m3": m3 / N, "m4": m4 / N, "zeri": zeri / N, "N": N}


def covarianza(mom, quali):
    """covarianza (D, D) float64 dell'insieme: "tutte", "A" (metà 0) o "B" (metà 1)"""
    ks = {"tutte": (0, 1), "A": (0,), "B": (1,)}[quali]
    n = sum(mom["n"][k] for k in ks)
    M = sum(mom["M"][k] for k in ks)
    s = sum(mom["s"][k] for k in ks)
    return (M - torch.outer(s, s) / n) / (n - 1)          # s/n = scarto della media dell'insieme da mu


def trasformazione_spettro(var, mu, canale, spazio):
    """per un blocco: (colonne tenute, scala per colonna) stimate su tutte le fit"""
    if spazio == "grezzo":
        tenute = np.ones(len(var), bool)
        return tenute, np.ones(len(var))
    if spazio == "std":
        sd = np.sqrt(var)
        tenute = sd > EPS
        return tenute, sd[tenute]
    if spazio == "std_canale":
        # varianza di tutti i valori del canale (celle e serie insieme) = media delle varianze + varianza delle medie
        sd_c = {}
        for c in np.unique(canale):
            m = canale == c
            sd_c[c] = np.sqrt(var[m].mean() + mu[m].var())
        sd = np.array([sd_c[c] for c in canale])
        tenute = sd > EPS
        return tenute, sd[tenute]
    raise Exception(f"spazio non valido: {spazio}")


def autovalori(C, colonne, tenute, scala, device):
    """autovalori decrescenti del blocco, dopo aver tolto le colonne morte e diviso per la scala"""
    idx = torch.as_tensor(colonne[tenute], device=device)
    S = C.index_select(0, idx).index_select(1, idx)
    sc = torch.as_tensor(scala, device=device, dtype=torch.float64)
    S = S / sc[:, None] / sc[None, :]
    lam = torch.linalg.eigvalsh(S).flip(0).clamp_min(0).cpu().numpy()
    del S, idx, sc
    return lam


def blocco_cov(C, righe, colonne, device, su_cpu=False):
    """sottomatrice C[righe][:, colonne] (float64)"""
    r = torch.as_tensor(righe, device=device)
    c = torch.as_tensor(colonne, device=device)
    S = C.index_select(0, r).index_select(1, c)
    return S.cpu() if su_cpu else S


def spaziale(Cv, mu, C, G, offset, device):
    """per ogni canale di una modalità (colonne da offset): varianza globale (media sulle celle), locale
    (scarti delle celle dalla loro media), pattern fisso (varianza tra celle delle medie) e correlazione
    media tra coppie di celle per distanza (in celle, arrotondata)"""
    n = G * G
    yy, xx = np.divmod(np.arange(n), G)
    dist = np.rint(np.sqrt((yy[:, None] - yy[None]) ** 2 + (xx[:, None] - xx[None]) ** 2)).astype(int)
    distanze = np.arange(1, dist.max() + 1)
    vg, vl, vp, corr = np.zeros(C), np.zeros(C), np.zeros(C), np.full((C, len(distanze)), np.nan)
    for c in range(C):
        idx = offset + c * n + np.arange(n)
        S = blocco_cov(Cv, idx, idx, device, su_cpu=True).numpy()
        media_var = np.trace(S) / n
        vg[c] = S.sum() / n ** 2                         # varianza della media sulle celle
        vl[c] = media_var - vg[c]                        # media sulle celle della varianza dello scarto
        vp[c] = mu[idx].var()
        sd = np.sqrt(np.diag(S))
        if (sd > EPS).all():
            R = S / sd[:, None] / sd[None]
            corr[c] = [R[dist == d].mean() for d in distanze]
    return {"var_globale": vg, "var_locale": vl, "var_pattern": vp, "corr_dist": corr}, distanze


def decomponi(S):
    """autovalori e autovettori di una matrice simmetrica, autovalori >= 0"""
    lam, V = torch.linalg.eigh(S)
    return lam.clamp_min(0), V


def radice_inv(dec, alpha):
    """((1 - alpha) S + alpha * media(autovalori) I)^(-1/2) dalla decomposizione di S"""
    lam, V = dec
    lam_s = (1 - alpha) * lam + alpha * lam.mean()
    return (V / lam_s.sqrt()) @ V.T


def cca_pesi(dec_o, dec_s, Sos, alpha, n):
    """direzioni canoniche (OPT a, SAR b) con shrinkage alpha e correlazioni nel campione su cui sono stimate"""
    Wo, Ws = radice_inv(dec_o, alpha), radice_inv(dec_s, alpha)
    U, s, Vh = torch.linalg.svd(Wo @ Sos @ Ws)
    a, b = Wo @ U[:, :n], Ws @ Vh[:n].T
    del Wo, Ws, U, Vh
    return a, b, s[:n]


def cca_valuta(a, b, Soo, Sss, Sos):
    """correlazione delle proiezioni a, b nell'insieme che ha covarianze Soo, Sss, Sos"""
    num = (a * (Sos @ b)).sum(0)
    den = torch.sqrt((a * (Soo @ a)).sum(0) * (b * (Sss @ b)).sum(0))
    return num / den


@handler()
def geometria_normali(
    job_name: str = "test",
    versione: str = "",                                                     # job di estrai_vettori
    configurazioni: str = "encoder_fine:16,8,4;pre_proj_fine:8;pre_proj:4;pre_proj_ms:4",
    blocchi: str = "OPT,SAR,OPT+SAR",
    spazi: str = "grezzo,std,std_canale",
    max_dim: int = 16384,                                                   # blocchi più grandi saltati
    do_spaziale: bool = True,                                               # struttura spaziale per canale
    do_cca: bool = True,                                                    # correlazioni canoniche OPT<->SAR
    cca_shrink: str = "0.01,0.1,0.3,0.6",                                       # livelli di shrinkage provati
    n_cca: int = 100,                                                       # coppie canoniche salvate
    seed: int = 0,
    blocco: int = 2048,                                                     # righe per passata su GPU
):
    CONF = leggi_configurazioni(configurazioni)
    BLOCCHI, SPAZI = lista(blocchi), lista(spazi)
    max_dim, seed, blocco, n_cca = int(max_dim), int(seed), int(blocco), int(n_cca)
    ALPHA = [float(x) for x in lista(cca_shrink)]
    do_spaziale, do_cca = str(do_spaziale).lower() == "true", str(do_cca).lower() == "true"
    if do_cca and not ALPHA:
        raise Exception("do_cca richiede almeno un valore in cca_shrink")
    if any(not 0 < a < 1 for a in ALPHA):
        raise Exception(f"cca_shrink deve stare in (0, 1): {ALPHA}")
    if set(BLOCCHI) - set(BLOCCHI_VALIDI):
        raise Exception(f"blocchi non validi: {set(BLOCCHI) - set(BLOCCHI_VALIDI)}")
    if set(SPAZI) - set(SPAZI_VALIDI):
        raise Exception(f"spazi non validi: {set(SPAZI) - set(SPAZI_VALIDI)}")
    for pt in CONF:
        if pt not in CANALI:
            raise Exception(f"{pt}: numero di canali non presente in CANALI")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device} | versione {versione} | configurazioni {CONF} | blocchi {BLOCCHI} | spazi {SPAZI}", flush=True)

    project = dh.get_project("floods")
    zp = project.get_artifact(f"anomaly_results_vec_emb_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)

    risultati, righe = {}, []
    IDS = None
    with zipfile.ZipFile(zp) as z:
        for pt, griglie in CONF.items():
            X, ids = leggi_fit(z, pt)
            if IDS is None:
                IDS = ids
                N = len(IDS)
                meta = (np.random.default_rng(seed).permutation(N) % 2).astype(np.int64)   # due metà disgiunte
            elif not np.array_equal(ids, IDS):
                raise Exception(f"{pt}: serie di fit diverse dagli altri punti")

            C = CANALI[pt]
            g = int(round(np.sqrt(X["OPT"].shape[1] / C)))
            if not C * g * g == X["OPT"].shape[1]:
                raise Exception(f"{pt}: {X['OPT'].shape[1]} dimensioni non sono {C} canali x griglia quadrata")

            for G in griglie:
                if G > g:
                    raise Exception(f"{pt}: griglia {G} più fine di quella estratta ({g})")
                t0 = time.time()
                D = C * G * G
                Xc = np.concatenate([riduci_griglia(X["OPT"], C, g, G), riduci_griglia(X["SAR"], C, g, G)], axis=1)
                canale = np.r_[np.repeat(np.arange(C), G * G), C + np.repeat(np.arange(C), G * G)]   # SAR: C..2C-1
                colonne_blocco = {"OPT": np.arange(D), "SAR": np.arange(D, 2 * D), "OPT+SAR": np.arange(2 * D)}
                da_fare = [b for b in BLOCCHI if len(colonne_blocco[b]) <= max_dim]
                saltati = [b for b in BLOCCHI if b not in da_fare]
                if saltati:
                    print(f"{pt} {G}x{G}: blocchi saltati (oltre {max_dim} dimensioni): {saltati}", flush=True)
                if not da_fare:
                    continue

                mom = momenti(Xc, meta, device, blocco)
                del Xc

                # ---------- statistiche per dimensione (su tutte le fit) ----------
                cov_tutte = covarianza(mom, "tutte")
                var = torch.diagonal(cov_tutte).cpu().numpy()
                mu = mom["mu"].cpu().numpy()
                m3, m4 = mom["m3"].cpu().numpy(), mom["m4"].cpu().numpy()
                vive = var > EPS ** 2
                var_b = np.where(vive, var * (N - 1) / N, 1)      # momenti centrali tutti divisi per N
                skew = np.where(vive, m3 / var_b ** 1.5, np.nan)
                kurt = np.where(vive, m4 / var_b ** 2 - 3, np.nan)
                zeri = mom["zeri"].cpu().numpy()
                for mod, sl in (("OPT", slice(0, D)), ("SAR", slice(D, 2 * D))):
                    for nome, v in (("media", mu), ("var", var), ("zeri", zeri), ("skew", skew), ("kurt", kurt)):
                        risultati[f"{pt}__g{G}__{mod}__{nome}"] = v[sl].astype(np.float64)

                # ---------- trasformazioni: stimate una volta su tutte le fit ----------
                trasf = {(b, sp): trasformazione_spettro(var[colonne_blocco[b]], mu[colonne_blocco[b]],
                                                 canale[colonne_blocco[b]], sp)
                         for b in da_fare for sp in SPAZI}

                # colonne vive e scala (stimate su tutte le fit) per la CCA: OPT 0..D-1, SAR D..2D-1
                sd_tutte = np.sqrt(var)
                col_o = np.arange(D)[sd_tutte[:D] > EPS]
                col_s = D + np.arange(D)[sd_tutte[D:] > EPS]
                n_c = min(n_cca, len(col_o), len(col_s))
                sc_o = torch.as_tensor(sd_tutte[col_o], device=device, dtype=torch.float64)
                sc_s = torch.as_tensor(sd_tutte[col_s], device=device, dtype=torch.float64)
                cca_A = {}

                # ---------- spettri: tutte le fit, poi le due metà ----------
                for quali in ("tutte", "A", "B"):
                    Cv = cov_tutte if quali == "tutte" else covarianza(mom, quali)

                    # ---------- struttura spaziale (tutte le fit) ----------
                    if quali == "tutte" and do_spaziale and G > 1:
                        for mod, offset in (("OPT", 0), ("SAR", D)):
                            sp_out, distanze = spaziale(Cv, mu, C, G, offset, device)
                            for nome, v in sp_out.items():
                                risultati[f"{pt}__g{G}__{mod}__{nome}"] = v
                        risultati[f"{pt}__g{G}__distanze"] = distanze

                    # ---------- CCA: stima su una metà, verifica sull'altra ----------
                    if quali in ("A", "B") and do_cca:
                        Soo = blocco_cov(Cv, col_o, col_o, device) / sc_o[:, None] / sc_o[None]
                        Sss = blocco_cov(Cv, col_s, col_s, device) / sc_s[:, None] / sc_s[None]
                        Sos = blocco_cov(Cv, col_o, col_s, device) / sc_o[:, None] / sc_s[None]
                        dec_o, dec_s = decomponi(Soo), decomponi(Sss)
                        for alpha in ALPHA:
                            a, b_, s_in = cca_pesi(dec_o, dec_s, Sos, alpha, n_c)
                            chiave = f"{pt}__g{G}__cca__a{alpha:g}"
                            # correlazione vera nella stessa metà (s_in sono i valori singolari con shrinkage, non correlazioni)
                            risultati[f"{chiave}__nel_campione_{quali}"] = cca_valuta(a, b_, Soo, Sss, Sos).cpu().numpy()
                            if quali == "A":
                                cca_A[alpha] = (a.cpu(), b_.cpu())
                            else:
                                aA, bA = cca_A[alpha]
                                risultati[f"{chiave}__fuori_AB"] = cca_valuta(          # stimate su A, misurate su B
                                    aA.to(device), bA.to(device), Soo, Sss, Sos).cpu().numpy()
                                risultati[f"{chiave}__fuori_BA"] = cca_valuta(          # stimate su B, misurate su A
                                    a.cpu(), b_.cpu(), *cca_A["blocchi"]).numpy()
                            del a, b_, s_in
                        if quali == "A":
                            cca_A["blocchi"] = (Soo.cpu(), Sss.cpu(), Sos.cpu())
                        del Soo, Sss, Sos, dec_o, dec_s
                        if device == "cuda":
                            torch.cuda.empty_cache()

                    for b in da_fare:
                        for sp in SPAZI:
                            tenute, scala = trasf[(b, sp)]
                            lam = autovalori(Cv, colonne_blocco[b], tenute, scala, device)
                            risultati[f"{pt}__g{G}__{b}__{sp}__{quali}"] = lam
                            if quali == "tutte":
                                righe.append({"punto": pt, "griglia": G, "blocco": b, "spazio": sp,
                                              "D": int(len(colonne_blocco[b])), "D tenute": int(tenute.sum()),
                                              "N": N})
                    del Cv
                    if device == "cuda":
                        torch.cuda.empty_cache()
                del cov_tutte, mom, cca_A, sc_o, sc_s
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(f"{pt} {G}x{G}: fatto in {time.time() - t0:.0f} s | blocchi {da_fare}", flush=True)
            del X
    os.remove(zp)

    # ---------- salvataggio ----------
    out_root = f"/data/geometria_normali_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/geometria.npz", fit_ids=IDS, meta=meta, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(righe, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "configurazioni": CONF, "blocchi": BLOCCHI, "spazi": SPAZI,
                   "max_dim": max_dim, "seed": seed, "n_fit": int(N), "canali": CANALI, "eps": EPS,
                   "do_spaziale": do_spaziale, "do_cca": do_cca, "cca_shrink": ALPHA, "n_cca": n_cca,
                   "device": device}, f, indent=2)
    shutil.make_archive(out_root, "zip", out_root)
    project.log_artifact(name=f"geometria_normali_{job_name}", source=f"{out_root}.zip", kind="artifact")
    shutil.rmtree(out_root, ignore_errors=True)
    os.remove(f"{out_root}.zip")
    return f"TERMINATO -> geometria_normali_{job_name} ({len(righe)} componenti)"


# =====================================================================================
# handler 4: vicini delle normali nella banca fit (struttura locale)
# =====================================================================================

GEOMETRIE_VALIDE = ("euc", "std", "cos", "cos_centrato")


def leggi_gruppi(z, punto, gruppi):
    """{gruppo: {"OPT": (N, D), "SAR": (N, D)}} e {gruppo: ID}"""
    nome = f"{punto}/embeddings.npz"
    if nome not in z.namelist():
        raise Exception(f"{nome} non presente nello zip")
    with np.load(io.BytesIO(z.read(nome))) as npz:
        X = {gr: {mod: npz[f"{gr}_{s}"].astype(np.float32) for mod, s in MODALITA.items()} for gr in gruppi}
        ids = {gr: npz[f"{gr}_ids"].astype(str) for gr in gruppi}
    for gr in gruppi:
        for mod in MODALITA:
            if not len(X[gr][mod]) == len(ids[gr]):
                raise Exception(f"{punto} {gr} {mod}: {len(X[gr][mod])} righe, {len(ids[gr])} ID")
            if not np.isfinite(X[gr][mod]).all():
                raise Exception(f"{punto} {gr} {mod}: NaN o inf")
    return X, ids


def trasformazione_vicini(F, geometria):
    """trasformazione stimata sulla banca F (numpy) dopo la quale si usa la distanza euclidea"""
    mu = F.mean(0, dtype=np.float64)
    sd = F.std(0, dtype=np.float64)
    sd = np.where(sd > EPS, sd, 1.0)
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    if geometria == "euc":
        return lambda X: X.astype(np.float64)
    if geometria == "std":
        return lambda X: (X - mu) / sd
    if geometria == "cos":
        return lambda X: nrm(X.astype(np.float64))
    if geometria == "cos_centrato":
        return lambda X: nrm(X - mu)
    raise Exception(f"geometria non valida: {geometria}")


def knn_ordinati(Q, B, k, device, dtype, escludi_se=False, blocco=1024):
    """k vicini di ogni riga di Q in B (distanza euclidea), ordinati: (indici (N, k) int32, distanze (N, k))
    escludi_se=True quando Q e B sono lo stesso insieme: la riga i non può essere vicina di sé stessa"""
    Bg = torch.as_tensor(B, device=device, dtype=dtype)
    nB = (Bg ** 2).sum(1)
    I, Dd = [], []
    for i in range(0, len(Q), blocco):
        q = torch.as_tensor(Q[i:i + blocco], device=device, dtype=dtype)
        d = ((q ** 2).sum(1, keepdim=True) + nB[None] - 2 * q @ Bg.T).clamp_min(0)
        if escludi_se:
            r = torch.arange(len(q), device=device)
            d[r, i + r] = float("inf")
        v, idx = torch.topk(d, k, dim=1, largest=False)            # già ordinati dal più vicino
        I.append(idx.int().cpu().numpy())
        Dd.append(v.sqrt().float().cpu().numpy())
        del q, d, v, idx
    del Bg, nB
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(I), np.concatenate(Dd)


@handler()
def vicini_normali(
    job_name: str = "test",
    versione: str = "",                                                     # job di estrai_vettori
    configurazioni: str = "encoder_fine:16,4;pre_proj_fine:8;pre_proj:4;pre_proj_ms:4",
    blocchi: str = "OPT,SAR,OPT+SAR",
    geometrie: str = "euc,std,cos_centrato",
    k: int = 20,
    query: str = "thr,normal",                                              # gruppi interrogati contro la banca fit
    precisione: str = "float64",                                            # float64 su V100; float32 altrove
    blocco: int = 1024,
):
    CONF = leggi_configurazioni(configurazioni)
    BLOCCHI, GEOM, QUERY = lista(blocchi), lista(geometrie), lista(query)
    k, blocco = int(k), int(blocco)
    if set(BLOCCHI) - set(BLOCCHI_VALIDI):
        raise Exception(f"blocchi non validi: {set(BLOCCHI) - set(BLOCCHI_VALIDI)}")
    if set(GEOM) - set(GEOMETRIE_VALIDE):
        raise Exception(f"geometrie non valide: {set(GEOM) - set(GEOMETRIE_VALIDE)}")
    if "fit" in QUERY:
        raise Exception("fit è la banca: i suoi vicini sono calcolati sempre, escludendo la serie stessa")
    if precisione not in ("float64", "float32"):
        raise Exception(f"precisione non valida: {precisione}")
    dtype = torch.float64 if precisione == "float64" else torch.float32
    gruppi = ["fit"] + QUERY
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {device} | versione {versione} | configurazioni {CONF} | blocchi {BLOCCHI} | geometrie {GEOM} "
          f"| k {k} | query {QUERY} | {precisione}", flush=True)

    project = dh.get_project("floods")
    zp = project.get_artifact(f"anomaly_results_vec_emb_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)

    risultati, righe, IDS = {}, [], None
    with zipfile.ZipFile(zp) as z:
        for pt, griglie in CONF.items():
            if pt not in CANALI:
                raise Exception(f"{pt}: numero di canali non presente in CANALI")
            X, ids = leggi_gruppi(z, pt, gruppi)
            if IDS is None:
                IDS = ids
            elif any(not np.array_equal(ids[gr], IDS[gr]) for gr in gruppi):
                raise Exception(f"{pt}: serie diverse dagli altri punti")
            C = CANALI[pt]
            g = int(round(np.sqrt(X["fit"]["OPT"].shape[1] / C)))
            if not C * g * g == X["fit"]["OPT"].shape[1]:
                raise Exception(f"{pt}: dimensioni non sono {C} canali x griglia quadrata")

            for G in griglie:
                if G > g:
                    raise Exception(f"{pt}: griglia {G} più fine di quella estratta ({g})")
                Xg = {gr: {mod: riduci_griglia(X[gr][mod], C, g, G) for mod in MODALITA} for gr in gruppi}
                for b in BLOCCHI:
                    F = unisci(Xg, "fit", b)
                    for gm in GEOM:
                        t0 = time.time()
                        tr = trasformazione_vicini(F, gm)
                        Ft = tr(F)
                        chiave = f"{pt}__g{G}__{b}__{gm}"
                        idx, dist = knn_ordinati(Ft, Ft, k, device, dtype, escludi_se=True, blocco=blocco)
                        risultati[f"{chiave}__fit__idx"], risultati[f"{chiave}__fit__d"] = idx, dist
                        for gr in QUERY:
                            idx, dist = knn_ordinati(tr(unisci(Xg, gr, b)), Ft, k, device, dtype, blocco=blocco)
                            risultati[f"{chiave}__{gr}__idx"], risultati[f"{chiave}__{gr}__d"] = idx, dist
                        righe.append({"punto": pt, "griglia": G, "blocco": b, "geometria": gm, "D": int(F.shape[1])})
                        print(f"{chiave}: D {F.shape[1]} | {time.time() - t0:.0f} s", flush=True)
                        del Ft
                    del F
                del Xg
            del X
    os.remove(zp)

    out_root = f"/data/vicini_normali_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/vicini.npz", **{f"{gr}_ids": IDS[gr] for gr in gruppi}, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(righe, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "configurazioni": CONF, "blocchi": BLOCCHI, "geometrie": GEOM, "k": k,
                   "query": QUERY, "precisione": precisione, "n_fit": int(len(IDS["fit"])), "device": device}, f, indent=2)
    shutil.make_archive(out_root, "zip", out_root)
    project.log_artifact(name=f"vicini_normali_{job_name}", source=f"{out_root}.zip", kind="artifact")
    shutil.rmtree(out_root, ignore_errors=True)
    os.remove(f"{out_root}.zip")
    return f"TERMINATO -> vicini_normali_{job_name} ({len(righe)} componenti)"


# =====================================================================================
# handler 5: descrittori e immagini delle normali
# =====================================================================================

BANDE_OPT = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
BANDE_SAR = ["vv", "vh"]
IDX_VISIBILE = [0, 1, 2]                            # B2, B3, B4


def indice_parti(root, modalita):
    """{ID: percorso della parte zip che lo contiene} per una cartella (SAR, OPT, OPT_RGB)"""
    cartella = os.path.join(root, modalita)
    if not os.path.isdir(cartella):
        return {}
    out = {}
    for nome_parte in sorted(os.listdir(cartella)):
        if not (nome_parte.startswith("part") and nome_parte.endswith(".zip")):
            continue
        percorso = os.path.join(cartella, nome_parte)
        with zipfile.ZipFile(percorso) as z:
            for n in z.namelist():
                if n.endswith(".npy"):
                    out[n[:-4]] = percorso
    return out


def leggi_npy(indice, ids):
    """{ID: array} letti dalle parti zip, aprendo ogni parte una volta sola"""
    per_parte = {}
    for ID in ids:
        if ID not in indice:
            raise Exception(f"{ID} non presente")
        per_parte.setdefault(indice[ID], []).append(ID)
    out = {}
    for percorso, lista_ids in per_parte.items():
        with zipfile.ZipFile(percorso) as z:
            for ID in lista_ids:
                out[ID] = np.load(io.BytesIO(z.read(f"{ID}.npy")))
    return out


def descrittori(opt, sar):
    """per istante (4): pixel con tutte le bande a 0 (nodata/padding), valori visibili saturi a 1 (nuvole/neve),
    quota d'acqua, media per banda; opt (10, T, H, W), sar (2, T, H, W) in [0, 1].
    Acqua: la normalizzazione per serie è la stessa trasformazione lineare (scala > 0) su tutte le bande, quindi
    conserva il segno delle differenze: B3 > B8 equivale a NDWI > 0, B3 > B11 a MNDWI > 0 (pixel validi)"""
    valido = ~(opt == 0).all(axis=0)                                                # (T, H, W)
    n_validi = np.maximum(valido.sum(axis=(1, 2)), 1)
    b3, b8, b11 = opt[BANDE_OPT.index("B3")], opt[BANDE_OPT.index("B8")], opt[BANDE_OPT.index("B11")]
    return {
        "opt_acqua_ndwi": ((b3 > b8) & valido).sum(axis=(1, 2)) / n_validi,          # (T,)
        "opt_acqua_mndwi": ((b3 > b11) & valido).sum(axis=(1, 2)) / n_validi,        # (T,)
        "opt_tutto_zero": (opt == 0).all(axis=0).mean(axis=(1, 2)),                 # (T,)
        "opt_visibile_saturo": (opt[IDX_VISIBILE] >= 1).mean(axis=(0, 2, 3)),       # (T,)
        "opt_media_banda": opt.mean(axis=(2, 3)).T,                                 # (T, 10)
        "sar_tutto_zero": (sar == 0).all(axis=0).mean(axis=(1, 2)),
        "sar_media_banda": sar.mean(axis=(2, 3)).T,                                 # (T, 2)
    }


def riduci_immagine(x, f):
    """media su blocchi f x f sugli ultimi due assi"""
    if f == 1:
        return x
    H, W = x.shape[-2:]
    if H % f or W % f:
        raise Exception(f"immagine {H}x{W} non divisibile per {f}")
    return x.reshape(*x.shape[:-2], H // f, f, W // f, f).mean(axis=(-3, -1))


@handler()
def immagini_normali(
    job_name: str = "test",
    versione: str = "",                                     # job di estrai_vettori: da qui gli ID del gruppo
    gruppo: str = "thr",                                    # descrittori calcolati per tutte le serie del gruppo
    dataset_standard: str = "Floods_Standard_crop_norm",
    ids_strane: str = "",                                   # ID separati da virgola: immagini salvate
    ids_tipiche: str = "",                                  # ID di confronto: immagini salvate
    fattore: int = 2,                                       # riduzione delle immagini salvate (256 -> 128)
    blocco_log: int = 500,
):
    fattore = int(fattore)
    strane, tipiche = lista(ids_strane), lista(ids_tipiche)
    if set(strane) & set(tipiche):
        raise Exception("ID presenti sia tra le strane sia tra le tipiche")
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")

    # ---------- ID del gruppo dal job di estrazione ----------
    zp = project_work.get_artifact(f"anomaly_results_vec_emb_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)
    with zipfile.ZipFile(zp) as z:
        nome = next((n for n in z.namelist() if n.endswith("embeddings.npz")), None)
        if nome is None:
            raise Exception("nessun embeddings.npz nello zip")
        with np.load(io.BytesIO(z.read(nome))) as npz:
            ids_gruppo = npz[f"{gruppo}_ids"].astype(str)
    os.remove(zp)
    mancanti = set(strane + tipiche) - set(ids_gruppo)
    if mancanti:
        raise Exception(f"{len(mancanti)} ID da mostrare non sono nel gruppo {gruppo}, es. {sorted(mancanti)[:3]}")
    print(f"{gruppo}: {len(ids_gruppo)} serie | da mostrare: {len(strane)} strane, {len(tipiche)} tipiche", flush=True)

    # ---------- dataset ----------
    root = project_data.get_artifact(dataset_standard).download(f"/data/{dataset_standard}")
    idx_opt, idx_sar, idx_rgb = (indice_parti(root, m) for m in ("OPT", "SAR", "OPT_RGB"))
    print(f"indicizzate: OPT {len(idx_opt)} | SAR {len(idx_sar)} | OPT_RGB {len(idx_rgb)}", flush=True)
    for nome_m, indice in (("OPT", idx_opt), ("SAR", idx_sar)):
        assenti = [ID for ID in ids_gruppo if ID not in indice]
        if assenti:
            raise Exception(f"{len(assenti)} serie di {gruppo} senza {nome_m}, es. {assenti[:3]}")

    # ---------- descrittori di tutte le serie del gruppo ----------
    D = {k: [] for k in ("opt_acqua_ndwi", "opt_acqua_mndwi", "opt_tutto_zero", "opt_visibile_saturo",
                         "opt_media_banda", "sar_tutto_zero", "sar_media_banda")}
    for i in range(0, len(ids_gruppo), blocco_log):
        parte = list(ids_gruppo[i:i + blocco_log])
        opt, sar = leggi_npy(idx_opt, parte), leggi_npy(idx_sar, parte)
        for ID in parte:
            o, s = opt[ID], sar[ID]
            if not (o.ndim == 4 and o.shape[0] == len(BANDE_OPT)):
                raise Exception(f"{ID}: OPT di forma {o.shape}, attesa (10, T, H, W)")
            if not (s.ndim == 4 and s.shape[0] == len(BANDE_SAR)):
                raise Exception(f"{ID}: SAR di forma {s.shape}, attesa (2, T, H, W)")
            for k, v in descrittori(o, s).items():
                D[k].append(v)
        print(f"descrittori: {min(i + blocco_log, len(ids_gruppo))}/{len(ids_gruppo)}", flush=True)
    D = {k: np.stack(v).astype(np.float32) for k, v in D.items()}

    # ---------- immagini delle serie da mostrare ----------
    da_mostrare = strane + tipiche
    imm = {}
    if da_mostrare:
        opt, sar = leggi_npy(idx_opt, da_mostrare), leggi_npy(idx_sar, da_mostrare)
        rgb = leggi_npy(idx_rgb, da_mostrare) if all(ID in idx_rgb for ID in da_mostrare) else {}
        imm["opt"] = np.stack([riduci_immagine(opt[ID], fattore) for ID in da_mostrare]).astype(np.float16)
        imm["sar"] = np.stack([riduci_immagine(sar[ID], fattore) for ID in da_mostrare]).astype(np.float16)
        if rgb:
            imm["rgb"] = np.stack([riduci_immagine(rgb[ID], fattore) for ID in da_mostrare]).astype(np.float16)
        print(f"immagini: {len(da_mostrare)} serie | OPT_RGB {'presente' if rgb else 'assente (RGB dalle bande OPT)'}",
              flush=True)
    shutil.rmtree(root, ignore_errors=True)

    # ---------- salvataggio ----------
    out_root = f"/data/immagini_normali_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/descrittori.npz", ids=ids_gruppo, **D)
    np.savez_compressed(f"{out_root}/immagini.npz", ids=np.array(da_mostrare),
                        tipo=np.array(["strana"] * len(strane) + ["tipica"] * len(tipiche)), **imm)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "gruppo": gruppo, "dataset_standard": dataset_standard,
                   "n_strane": len(strane), "n_tipiche": len(tipiche), "fattore": fattore,
                   "bande_opt": BANDE_OPT, "bande_sar": BANDE_SAR, "rgb_da_cartella": "rgb" in imm}, f, indent=2)
    shutil.make_archive(out_root, "zip", out_root)
    project_work.log_artifact(name=f"immagini_normali_{job_name}", source=f"{out_root}.zip", kind="artifact")
    shutil.rmtree(out_root, ignore_errors=True)
    os.remove(f"{out_root}.zip")
    return f"TERMINATO -> immagini_normali_{job_name} ({len(ids_gruppo)} descrittori, {len(da_mostrare)} immagini)"


# =====================================================================================
# handler 6: score di anomaly detection (tutti i candidati, banca = tutte le fit)
# =====================================================================================

SCORE_VALIDI = ("knn_std", "knn_rel", "dist_media", "t2_spe", "knn_lw", "knn_pca", "angolo")


def leggi_unita(s):
    """'encoder_fine:4;pre_proj:4,8' -> [("encoder_fine", 4), ("pre_proj", 4), ("pre_proj", 8)]"""
    return [(pt, G) for pt, gg in leggi_configurazioni(s).items() for G in gg]


def media_sd_64(F):
    """media e deviazione standard per colonna in float64; colonne morte con sd = 1"""
    mu = F.mean(0, dtype=np.float64)
    sd = F.std(0, dtype=np.float64)
    return mu, np.where(sd > EPS, sd, 1.0)


def knn_gpu(Q, Bg, nB, kmax, device, dtype, ev_q=None, ev_b=None, escludi_se=False, blocco=1024):
    """k vicini ordinati di ogni riga di Q nella banca Bg (tensore sul device, nB = norme al quadrato):
    distanze (N, kmax) float64 e indici (N, kmax) int64. ev_q / ev_b (interi): escludo dalla banca lo stesso evento.
    escludi_se: Q è la banca stessa, la riga i non può essere vicina di sé stessa"""
    D_out, I_out = [], []
    ev_bg = torch.as_tensor(ev_b, device=device) if ev_q is not None else None
    for i in range(0, len(Q), blocco):
        q = torch.as_tensor(Q[i:i + blocco], device=device, dtype=dtype)
        d = ((q ** 2).sum(1, keepdim=True) + nB[None] - 2 * q @ Bg.T).clamp_min(0)
        if escludi_se:
            r = torch.arange(len(q), device=device)
            d[r, i + r] = float("inf")
        if ev_q is not None:
            eq = torch.as_tensor(ev_q[i:i + blocco], device=device)
            d[eq[:, None] == ev_bg[None]] = float("inf")
        v, idx = torch.topk(d, kmax, dim=1, largest=False)
        D_out.append(v.sqrt().double().cpu().numpy())
        I_out.append(idx.cpu().numpy())
        del q, d, v, idx
    return np.concatenate(D_out), np.concatenate(I_out)


def score_knn(d, idx, ks, dk_fit, nome="knn_std", nome_rel="knn_rel"):
    """per ogni k: media delle distanze dai k vicini, e versione relativa alla densità
    (divisa per la stessa misura media dei suoi vicini, calcolata nella banca)"""
    out = {}
    for k in ks:
        dq = d[:, :k].mean(1)
        out[(nome, k)] = dq
        out[(nome_rel, k)] = dq / dk_fit[k][idx[:, :k]].mean(1)
    return out


def z_robusto_log(v_fit, v):
    """|z| robusto di log(v) rispetto alle fit (mediana, MAD); zeri se v è costante"""
    lf, lv = np.log(np.maximum(v_fit, 1e-30)), np.log(np.maximum(v, 1e-30))
    med = np.median(lf)
    mad = np.median(np.abs(lf - med)) * 1.4826
    return np.zeros_like(lv) if not mad > 1e-9 else np.abs(lv - med) / mad


def knn_tutti(Zf, Zth, Zte, ks, device, dtype, ev, ev_test, nome, nome_rel, blocco):
    """kNN (e relativo alla densità) di thr e test nella banca Zf, standard e senza evento:
    {(protocollo, nome, k): (score thr, score test)}"""
    kmax = max(ks)
    Bg = torch.as_tensor(Zf, device=device, dtype=dtype)
    nB = (Bg ** 2).sum(1)
    d_fit, _ = knn_gpu(Zf, Bg, nB, kmax, device, dtype, escludi_se=True, blocco=blocco)
    dk_fit = {k: d_fit[:, :k].mean(1) for k in ks}
    out = {}
    for prot, (evth, evte) in (("standard", (None, None)), ("senza_evento", (ev["thr"], ev_test))):
        ev_b = ev["fit"] if prot == "senza_evento" else None
        s_th = score_knn(*knn_gpu(Zth, Bg, nB, kmax, device, dtype, evth, ev_b, blocco=blocco), ks, dk_fit, nome, nome_rel)
        s_te = score_knn(*knn_gpu(Zte, Bg, nB, kmax, device, dtype, evte, ev_b, blocco=blocco), ks, dk_fit, nome, nome_rel)
        for chiave, v in s_th.items():
            out[(prot,) + chiave] = (v, s_te[chiave])
    del Bg, nB
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


@handler()
def punteggi_ad(
    job_name: str = "test",
    versione: str = "",                                     # vettori della testa (anomaly_results_vec_emb_<versione>)
    versione_encoder: str = "",                             # "" = stessa versione; altrimenti l'encoder viene da qui
    punti_encoder: str = "encoder,encoder_fine",            # punti letti da versione_encoder
    unita: str = "encoder_fine:4;pre_proj:4;pre_proj_fine:8",
    blocchi: str = "OPT,SAR,OPT+SAR",
    score: str = "knn_std,knn_rel,dist_media,t2_spe,knn_lw,knn_pca,angolo",
    ks: str = "1,5,10",
    fattori_m: str = "2,3",                                 # m = fattore x PR (spettro std delle fit) per T2 / SPE
    max_dim_pca: int = 8192,                                # oltre: T2 / SPE saltati
    coerenza: str = "pre_proj:4;pre_proj_fine:8",           # unità su cui calcolare la coerenza OPT<->SAR ("" = nessuna)
    cca_shrink: str = "0.3,0.6",                            # shrinkage della CCA, uno per unità di coerenza (o uno per tutte)
    n_coppie: str = "10,30,50",                             # coppie canoniche usate nello score di coerenza
    precisione: str = "float64",
    blocco: int = 1024,
):
    UNITA, BLOCCHI_SC, SCORE = leggi_unita(unita), lista(blocchi), lista(score)
    KS, FATTORI = sorted(int(x) for x in lista(ks)), [float(x) for x in lista(fattori_m)]
    COER, N_COPPIE = (leggi_unita(coerenza) if str(coerenza).strip() else []), sorted(int(x) for x in lista(n_coppie))
    PT_ENC = set(lista(punti_encoder))
    max_dim_pca, blocco = int(max_dim_pca), int(blocco)
    ALPHA = [float(x) for x in lista(cca_shrink)]
    if COER and len(ALPHA) == 1:
        ALPHA = ALPHA * len(COER)
    if COER and not len(ALPHA) == len(COER):
        raise Exception(f"cca_shrink: {len(ALPHA)} valori per {len(COER)} unità di coerenza")
    if set(BLOCCHI_SC) - set(BLOCCHI_VALIDI):
        raise Exception(f"blocchi non validi: {set(BLOCCHI_SC) - set(BLOCCHI_VALIDI)}")
    if set(SCORE) - set(SCORE_VALIDI):
        raise Exception(f"score non validi: {set(SCORE) - set(SCORE_VALIDI)}")
    if precisione not in ("float64", "float32"):
        raise Exception(f"precisione non valida: {precisione}")
    if any(not 0 < a < 1 for a in ALPHA):
        raise Exception("cca_shrink deve stare in (0, 1)")
    dtype = torch.float64 if precisione == "float64" else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kmax = max(KS)
    print(f"device {device} | versione {versione} (encoder: {versione_encoder or versione}) | unità {UNITA} | "
          f"blocchi {BLOCCHI_SC} | score {SCORE} | k {KS} | m = {FATTORI} x PR | coerenza {COER} | {precisione}", flush=True)

    project = dh.get_project("floods")
    zip_path = {}
    for v in {versione, versione_encoder or versione}:
        zip_path[v] = project.get_artifact(f"anomaly_results_vec_emb_{v}").download(f"/data/vec_{v}.zip", overwrite=True)

    cache, IDS = {}, None
    def vettori_punto(pt):
        """{gruppo: {mod: (N, D) float32}} di un punto, letti una volta sola"""
        nonlocal IDS
        if pt not in cache:
            v = (versione_encoder or versione) if pt in PT_ENC else versione
            with zipfile.ZipFile(zip_path[v]) as z:
                X, ids = leggi_gruppi(z, pt, GRUPPI)
            if IDS is None:
                IDS = ids
            elif any(not np.array_equal(ids[gr], IDS[gr]) for gr in GRUPPI):
                raise Exception(f"{pt} (da {v}): serie diverse dagli altri punti")
            cache[pt] = X
        return cache[pt]

    def ridotti(pt, G):
        X = vettori_punto(pt)
        C = CANALI[pt]
        g = int(round(np.sqrt(X["fit"]["OPT"].shape[1] / C)))
        if not C * g * g == X["fit"]["OPT"].shape[1]:
            raise Exception(f"{pt}: dimensioni non sono {C} canali x griglia quadrata")
        if G > g:
            raise Exception(f"{pt}: griglia {G} più fine di quella estratta ({g})")
        return {gr: {mod: riduci_griglia(X[gr][mod], C, g, G) for mod in MODALITA} for gr in GRUPPI}

    risultati, componenti = {}, []

    def salva(chiave, s_thr, s_test, info):
        if not (np.isfinite(s_thr).all() and np.isfinite(s_test).all()):
            raise Exception(f"{chiave}: score non finiti")
        risultati[f"{chiave}__thr"] = s_thr.astype(np.float32)
        risultati[f"{chiave}__test"] = s_test.astype(np.float32)
        componenti.append({"chiave": chiave, **info})

    # ---------- eventi come interi (per escluderli dalla banca sulla GPU) ----------
    vettori_punto(UNITA[0][0])
    tutti_eventi = sorted({i.split("_")[0] for gr in GRUPPI for i in IDS[gr]})
    codice = {e: j for j, e in enumerate(tutti_eventi)}
    EV = {gr: np.array([codice[i.split("_")[0]] for i in IDS[gr]], np.int64) for gr in GRUPPI}
    EV_TEST = np.r_[EV["normal"], EV["anom"]]
    print(f"fit {len(IDS['fit'])} | thr {len(IDS['thr'])} | test {len(EV_TEST)} | eventi {len(tutti_eventi)}", flush=True)

    # =================================== score per unità e blocco ===================================
    for pt, G in UNITA:
        Xg = ridotti(pt, G)
        for b in BLOCCHI_SC:
            t0 = time.time()
            F = unisci(Xg, "fit", b)
            Th = unisci(Xg, "thr", b)
            Te = np.concatenate([unisci(Xg, "normal", b), unisci(Xg, "anom", b)])
            D = F.shape[1]
            base = f"{pt}__g{G}__{b}"
            mu, sd = media_sd_64(F)
            z = lambda X: (X - mu) / sd
            Zf, Zth, Zte = z(F), z(Th), z(Te)                                  # float64

            # ---------- kNN std e relativo alla densità, standard e senza evento ----------
            if "knn_std" in SCORE or "knn_rel" in SCORE:
                Bg = torch.as_tensor(Zf, device=device, dtype=dtype)
                nB = (Bg ** 2).sum(1)
                d_fit, _ = knn_gpu(Zf, Bg, nB, kmax, device, dtype, escludi_se=True, blocco=blocco)
                dk_fit = {k: d_fit[:, :k].mean(1) for k in KS}                 # densità della banca (fit fuori da sé)
                for prot, (evth, evte) in (("standard", (None, None)), ("senza_evento", (EV["thr"], EV_TEST))):
                    ev_b = EV["fit"] if prot == "senza_evento" else None
                    s_th = score_knn(*knn_gpu(Zth, Bg, nB, kmax, device, dtype, evth, ev_b, blocco=blocco), KS, dk_fit)
                    s_te = score_knn(*knn_gpu(Zte, Bg, nB, kmax, device, dtype, evte, ev_b, blocco=blocco), KS, dk_fit)
                    for (nome, k), v_th in s_th.items():
                        if nome in SCORE:
                            salva(f"{base}__{nome}__k{k}__{prot}", v_th, s_te[(nome, k)],
                                  {"unita": f"{pt}:{G}", "blocco": b, "score": nome, "parametro": f"k{k}",
                                   "protocollo": prot, "D": D})
                del Bg, nB
                if device == "cuda":
                    torch.cuda.empty_cache()

            # ---------- distanza dalla media (std): una e due code ----------
            if "dist_media" in SCORE:
                n_f, n_th, n_te = (np.linalg.norm(Zx, axis=1) for Zx in (Zf, Zth, Zte))
                for nome, f in (("dist_media", lambda v: v), ("dist_media_2lati", lambda v: z_robusto_log(n_f, v))):
                    salva(f"{base}__{nome}__-__globale", f(n_th), f(n_te),
                          {"unita": f"{pt}:{G}", "blocco": b, "score": nome, "parametro": "-", "protocollo": "globale", "D": D})

            # ---------- PCA delle fit standardizzate: T2, SPE, kNN sbiancato (tutte le componenti / prime m) ----------
            if {"t2_spe", "knn_lw", "knn_pca"} & set(SCORE):
                if D > max_dim_pca:
                    print(f"{base}: PCA saltata ({D} > {max_dim_pca} dimensioni): niente T2, SPE, knn_lw, knn_pca", flush=True)
                else:
                    Zg = torch.as_tensor(Zf, device=device, dtype=torch.float64)
                    Cv = Zg.T @ Zg / (len(Zf) - 1)
                    lam, V = torch.linalg.eigh(Cv)
                    lam, V = lam.flip(0).clamp_min(0), V.flip(1)
                    del Zg, Cv
                    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
                    ms_ = sorted({int(min(max(1, round(f * pr)), D - 1)) for f in FATTORI})
                    info_pca = {"unita": f"{pt}:{G}", "blocco": b, "D": D, "PR": pr}

                    if "t2_spe" in SCORE:
                        lam_c = lam.clamp_min(lam[0] * 1e-12)
                        def t2_spe(Zx):
                            out = {}
                            Zq = torch.as_tensor(Zx, device=device, dtype=torch.float64)
                            P = Zq @ V[:, :max(ms_)]
                            tot = (Zq ** 2).sum(1)
                            for m in ms_:
                                out[("t2", m)] = ((P[:, :m] ** 2) / lam_c[:m]).sum(1).cpu().numpy()
                                out[("spe", m)] = (tot - (P[:, :m] ** 2).sum(1)).clamp_min(0).cpu().numpy()
                            return out
                        s_th, s_te = t2_spe(Zth), t2_spe(Zte)
                        for (nome, m), v_th in s_th.items():
                            salva(f"{base}__{nome}__m{m}__globale", v_th, s_te[(nome, m)],
                                  {**info_pca, "score": nome, "parametro": f"m{m}", "protocollo": "globale"})

                    if {"knn_lw", "knn_pca"} & set(SCORE):
                        # shrinkage di Ledoit-Wolf stimato su un campione delle fit standardizzate (come lw di knn_punteggi)
                        sub = Zf[np.random.default_rng(0).choice(len(Zf), min(len(Zf), 5000), replace=False)]
                        alpha = float(ledoit_wolf_shrinkage(sub))
                        lam_s = (1 - alpha) * lam + alpha * lam.mean()
                        def sbianca(Zx, m):
                            Zq = torch.as_tensor(Zx, device=device, dtype=torch.float64)
                            return ((Zq @ V[:, :m]) / lam_s[:m].sqrt()).cpu().numpy()
                        spazi = ([("knn_lw", D, "-")] if "knn_lw" in SCORE else []) + \
                                ([("knn_pca", m, f"m{m}") for m in ms_] if "knn_pca" in SCORE else [])
                        for nome, m, par_m in spazi:
                            W = [sbianca(Zx, m) for Zx in (Zf, Zth, Zte)]
                            for (prot, n, k), (v_th, v_te) in knn_tutti(*W, KS, device, dtype, EV, EV_TEST,
                                                                         nome, f"{nome}_rel", blocco).items():
                                par = f"k{k}" if par_m == "-" else f"{par_m}_k{k}"
                                salva(f"{base}__{n}__{par}__{prot}", v_th, v_te,
                                      {**info_pca, "score": n, "parametro": par, "protocollo": prot, "shrinkage_lw": alpha})
                            del W
                    del lam, V
                    if device == "cuda":
                        torch.cuda.empty_cache()

            # ---------- angolo dal centro: vettori grezzi e standardizzati ----------
            if "angolo" in SCORE:
                for nome, (A_f, A_th, A_te) in (("angolo", (F, Th, Te)), ("angolo_std", (Zf, Zth, Zte))):
                    A_f = A_f.astype(np.float64)
                    c = (A_f / np.linalg.norm(A_f, axis=1, keepdims=True)).mean(0)
                    c /= np.linalg.norm(c)
                    ang = lambda X: 1 - (X.astype(np.float64) @ c) / np.linalg.norm(X, axis=1)
                    salva(f"{base}__{nome}__-__globale", ang(A_th), ang(A_te),
                          {"unita": f"{pt}:{G}", "blocco": b, "score": nome, "parametro": "-", "protocollo": "globale", "D": D})

            del F, Th, Te, Zf, Zth, Zte
            print(f"{base}: D {D} | {time.time() - t0:.0f} s", flush=True)
        del Xg

    # =================================== coerenza OPT <-> SAR ===================================
    # direzioni canoniche stimate su una metà delle fit, scala degli scarti sull'altra metà: con poche serie per
    # dimensione la CCA si adatta alla metà su cui è stimata, e la scala stimata lì sottovaluterebbe gli scarti
    meta_fit = np.random.default_rng(0).permutation(len(IDS["fit"])) % 2 == 0
    for (pt, G), alpha in zip(COER, ALPHA):
        t0 = time.time()
        Xg = ridotti(pt, G)
        mu_o, sd_o = media_sd_64(Xg["fit"]["OPT"])
        mu_s, sd_s = media_sd_64(Xg["fit"]["SAR"])
        Zo = {gr: (Xg[gr]["OPT"] - mu_o) / sd_o for gr in GRUPPI}
        Zs = {gr: (Xg[gr]["SAR"] - mu_s) / sd_s for gr in GRUPPI}
        Do = Zo["fit"].shape[1]
        Zf = torch.as_tensor(np.concatenate([Zo["fit"][meta_fit], Zs["fit"][meta_fit]], 1), device=device, dtype=torch.float64)
        Zf = Zf - Zf.mean(0)
        Cv = Zf.T @ Zf / (len(Zf) - 1)
        del Zf
        Soo, Sss, Sos = Cv[:Do, :Do], Cv[Do:, Do:], Cv[:Do, Do:]
        n_max = min(max(N_COPPIE), Do)
        a, bb, _ = cca_pesi(decomponi(Soo), decomponi(Sss), Sos, alpha, n_max)
        del Cv, Soo, Sss, Sos
        a, bb = a.cpu().numpy(), bb.cpu().numpy()
        res = {gr: Zo[gr] @ a - Zs[gr] @ bb for gr in GRUPPI}                  # scarto tra le variabili canoniche
        # correlazione canonica fuori campione e scala degli scarti: dall'altra metà delle fit
        u_o, u_s = Zo["fit"][~meta_fit] @ a, Zs["fit"][~meta_fit] @ bb
        rho_fuori = np.array([np.corrcoef(u_o[:, j], u_s[:, j])[0, 1] for j in range(n_max)])
        m_r, s_r = res["fit"][~meta_fit].mean(0), res["fit"][~meta_fit].std(0)
        r2 = {gr: ((res[gr] - m_r) / s_r) ** 2 for gr in GRUPPI}
        for n in N_COPPIE:
            n = min(n, n_max)
            s_th = r2["thr"][:, :n].mean(1)
            s_te = np.r_[r2["normal"][:, :n].mean(1), r2["anom"][:, :n].mean(1)]
            salva(f"{pt}__g{G}__OPT+SAR__coerenza__n{n}__globale", s_th, s_te,
                  {"unita": f"{pt}:{G}", "blocco": "OPT+SAR", "score": "coerenza", "parametro": f"n{n}",
                   "protocollo": "globale", "D": int(2 * Do), "shrinkage": alpha,
                   "rho_fuori_min": float(rho_fuori[:n].min()), "rho_fuori_mediana": float(np.median(rho_fuori[:n]))})
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"coerenza {pt} {G}x{G}: {n_max} coppie, shrinkage {alpha} | ρ fuori campione {rho_fuori[0]:.3f} ... "
              f"{rho_fuori[n_max - 1]:.3f} | {time.time() - t0:.0f} s", flush=True)
        del Xg, Zo, Zs, res, r2
    for p in zip_path.values():
        os.remove(p)

    # ---------- salvataggio ----------
    out_root = f"/data/punteggi_ad_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/scores.npz", **{f"{gr}_ids": IDS[gr] for gr in GRUPPI}, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(componenti, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "versione_encoder": versione_encoder or versione, "punti_encoder": sorted(PT_ENC),
                   "unita": [f"{p}:{g}" for p, g in UNITA], "blocchi": BLOCCHI_SC, "score": SCORE, "ks": KS,
                   "fattori_m": FATTORI, "max_dim_pca": max_dim_pca, "coerenza": [f"{p}:{g}" for p, g in COER],
                   "cca_shrink": ALPHA, "n_coppie": N_COPPIE, "precisione": precisione,
                   "n_fit": int(len(IDS["fit"])), "device": device}, f, indent=2)
    pubblica(project, f"punteggi_ad_{job_name}", out_root)
    return f"TERMINATO -> punteggi_ad_{job_name} ({len(componenti)} componenti)"





SPAZI_VALIDI_KNN = ("euc", "std", "lw", "lw_blocchi")
SPAZI_SBIANCATI = ("lw", "lw_blocchi")                  # spazi in cui si calcola anche Mahalanobis
 
 
def griglia_lw(C, g, n_mod, N, max_dim_lw, rapporto_min_lw):
    """griglia più fine (divisore di g) a cui la lw ha abbastanza serie di fit per dimensione"""
    for G in sorted((G for G in range(1, g + 1) if g % G == 0), reverse=True):
        if dim_lw_ok(n_mod * C * G * G, N, max_dim_lw, rapporto_min_lw):
            return G
    raise Exception(f"nessuna griglia permette la lw con {N} serie di fit")
 
 
def sbiancamento(Z, device):
    """Z (N, D) già standardizzato sulle fit: (W, shrinkage). Z @ W ha covarianza circa identità, con la
    covarianza stimata alla Ledoit-Wolf (autovalori avvicinati alla loro media)"""
    sub = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 5000), replace=False)]
    alpha = float(ledoit_wolf_shrinkage(sub))
    Zg = torch.as_tensor(Z, device=device, dtype=torch.float64)
    lam, V = torch.linalg.eigh(Zg.T @ Zg / (len(Z) - 1))
    lam = lam.clamp_min(0)
    lam_s = (1 - alpha) * lam + alpha * lam.mean()
    W = (V / lam_s.sqrt()).cpu().numpy()
    del Zg, lam, V, lam_s
    if device == "cuda":
        torch.cuda.empty_cache()
    return W, alpha
 
 
def trasformazione_knn(F, spazio, Dm, device):
    """trasformazione stimata sulle fit F, dopo la quale si usa la distanza euclidea: (funzione, info).
    Dm = dimensioni di una modalità (serve a lw_blocchi, che sbianca OPT e SAR separatamente)"""
    if spazio == "euc":
        return (lambda X: X.astype(np.float64)), {}
    mu, sd = media_sd_64(F)
    std = lambda X: (X - mu) / sd
    if spazio == "std":
        return std, {}
    if spazio == "lw":
        W, alpha = sbiancamento(std(F), device)
        return (lambda X: std(X) @ W), {"shrinkage": alpha}
    if spazio == "lw_blocchi":
        t_o, i_o = trasformazione_knn(F[:, :Dm], "lw", Dm, device)
        t_s, i_s = trasformazione_knn(F[:, Dm:], "lw", Dm, device)
        return ((lambda X: np.concatenate([t_o(X[:, :Dm]), t_s(X[:, Dm:])], axis=1)),
                {"shrinkage_OPT": i_o["shrinkage"], "shrinkage_SAR": i_s["shrinkage"]})
    raise Exception(f"spazio non valido: {spazio}")
 
 





# =====================================================================================
# handler 7: score kNN e distanza dal centro di un punto, in più spazi
# da incollare in fondo a knn.py al posto della versione precedente: usa CANALI, GRUPPI, MODALITA,
# BLOCCHI_VALIDI, EPS, lista, dim_lw_ok, riduci_griglia, unisci, leggi_gruppi, media_sd_64, knn_gpu,
# pubblica già definiti sopra
# =====================================================================================

# spazi: trasformazione stimata sulle fit, poi distanza euclidea
#   euc          vettori grezzi
#   std          ogni dimensione: (x - media) / std
#   std_canale   ogni dimensione centrata, divisa per la std del suo canale (celle e serie insieme)
#   lw           std + sbiancamento con covarianza Ledoit-Wolf
#   cos          vettore normalizzato (distanza euclidea tra versori = coseno)
#   cos_centrato vettore meno la media delle fit, poi normalizzato
#   pca          std, poi proiezione sulle prime m componenti principali delle fit, sbiancate (una per ogni m)
# solo OPT+SAR: la stessa trasformazione fatta su OPT e SAR separatamente, poi affiancati
#   lw_blocchi, cos_mod, cos_centrato_mod
SPAZI_MONO = ("euc", "std", "std_canale", "lw", "cos", "cos_centrato", "cos_std", "cos_lw", "pca")
SPAZI_CONCAT = {"lw_blocchi": "lw", "cos_mod": "cos", "cos_centrato_mod": "cos_centrato"}
SPAZI_SBIANCATI = ("lw", "lw_blocchi")          # qui la distanza dal centro si chiama mahalanobis
# score per ogni spazio: knn (k vicini), knn_rel (knn diviso per la stessa misura dei suoi vicini tra le fit:
# corregge le zone dove le normali sono rade), centro / mahalanobis (distanza dalla media delle fit trasformate;
# nello spazio pca è T2) e, solo per pca, spe (scarto fuori dalle prime m componenti)


def griglia_lw(C, g, n_mod, N, max_dim_lw, rapporto_min_lw):
    """griglia più fine (divisore di g) a cui la lw ha abbastanza serie di fit per dimensione"""
    for G in sorted((G for G in range(1, g + 1) if g % G == 0), reverse=True):
        if dim_lw_ok(n_mod * C * G * G, N, max_dim_lw, rapporto_min_lw):
            return G
    raise Exception(f"nessuna griglia permette la lw con {N} serie di fit")


def sbiancamento(Z, device):
    """Z (N, D) già standardizzato sulle fit: (W, shrinkage). Z @ W ha covarianza circa identità, con la
    covarianza stimata alla Ledoit-Wolf (autovalori avvicinati alla loro media)"""
    sub = Z[np.random.default_rng(0).choice(len(Z), min(len(Z), 5000), replace=False)]
    alpha = float(ledoit_wolf_shrinkage(sub))
    Zg = torch.as_tensor(Z, device=device, dtype=torch.float64)
    lam, V = torch.linalg.eigh(Zg.T @ Zg / (len(Z) - 1))
    lam = lam.clamp_min(0)
    lam_s = (1 - alpha) * lam + alpha * lam.mean()
    W = (V / lam_s.sqrt()).cpu().numpy()
    del Zg, lam, V, lam_s
    if device == "cuda":
        torch.cuda.empty_cache()
    return W, alpha


def normalizza_righe(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def trasformazione_knn(F, spazio, C, G, device):
    """trasformazione stimata sulle fit F (una modalità, o OPT+SAR affiancate), dopo la quale si usa la
    distanza euclidea: (funzione, info). C, G = canali e griglia di una modalità (colonne canale -> riga -> colonna)"""
    Dm = C * G * G
    if spazio in SPAZI_CONCAT:                                   # OPT e SAR trasformati separatamente
        if not F.shape[1] == 2 * Dm:
            raise Exception(f"{spazio}: serve OPT+SAR")
        t_o, i_o = trasformazione_knn(F[:, :Dm], SPAZI_CONCAT[spazio], C, G, device)
        t_s, i_s = trasformazione_knn(F[:, Dm:], SPAZI_CONCAT[spazio], C, G, device)
        info = {f"{k}_{m}": v for m, i in (("OPT", i_o), ("SAR", i_s)) for k, v in i.items()}
        return (lambda X: np.concatenate([t_o(X[:, :Dm]), t_s(X[:, Dm:])], axis=1)), info
    if spazio == "euc":
        return (lambda X: X.astype(np.float64)), {}
    if spazio == "cos":
        return (lambda X: normalizza_righe(X.astype(np.float64))), {}
    mu, sd = media_sd_64(F)
    if spazio == "cos_centrato":
        return (lambda X: normalizza_righe(X - mu)), {}
    if spazio == "cos_std":
        return (lambda X: normalizza_righe((X - mu) / sd)), {}
    if spazio == "cos_lw":
        W, alpha = sbiancamento((F - mu) / sd, device)
        return (lambda X: normalizza_righe(((X - mu) / sd) @ W)), {"shrinkage": alpha}
    if spazio == "std":
        return (lambda X: (X - mu) / sd), {}    
    if spazio == "std_canale":
        # varianza di tutti i valori del canale = media delle varianze delle celle + varianza delle medie
        n_mod = F.shape[1] // Dm
        var = F.var(0, dtype=np.float64).reshape(n_mod, C, G * G)
        mc = mu.reshape(n_mod, C, G * G)
        sd_c = np.sqrt(var.mean(2) + mc.var(2))                              # (n_mod, C)
        sd_c = np.where(sd_c > EPS, sd_c, 1.0)
        scala = np.repeat(sd_c, G * G, axis=1).reshape(-1)                   # stessa scala per le celle del canale
        return (lambda X: (X - mu) / scala), {"canali_spenti": int((sd_c <= EPS).sum())}
    if spazio == "lw":
        W, alpha = sbiancamento((F - mu) / sd, device)
        return (lambda X: ((X - mu) / sd) @ W), {"shrinkage": alpha}
    raise Exception(f"spazio non valido: {spazio}")


def trasformazioni_pca(F, fattori, max_dim, device):
    """spazi pca stimati sulle fit F: [(nome, funzione, info, spe)] uno per ogni m = fattore x PR.
    PR = dimensione effettiva dello spettro delle fit standardizzate (quante direzioni contano davvero).
    funzione(X) = coordinate sulle prime m componenti divise per la loro std; spe(X) = |z|² meno la parte
    spiegata dalle prime m componenti (z = X standardizzato)"""
    if F.shape[1] > max_dim:
        return []
    mu, sd = media_sd_64(F)
    Zg = torch.as_tensor((F - mu) / sd, device=device, dtype=torch.float64)
    lam, V = torch.linalg.eigh(Zg.T @ Zg / (len(F) - 1))
    lam, V = lam.flip(0).clamp_min(0).cpu().numpy(), V.flip(1).cpu().numpy()
    del Zg
    if device == "cuda":
        torch.cuda.empty_cache()
    pr = float(lam.sum() ** 2 / (lam ** 2).sum())
    out = []
    cumul = np.cumsum(lam) / lam.sum()                                   
    for m in sorted({int(min(np.searchsorted(cumul, v) + 1, F.shape[1] - 1)) for v in fattori}):
        Vm, sm = V[:, :m], np.sqrt(np.maximum(lam[:m], lam[0] * 1e-12))
        coord = lambda X, Vm=Vm, sm=sm: (((X - mu) / sd) @ Vm) / sm
        spe = lambda X, Vm=Vm: ((((X - mu) / sd) ** 2).sum(1) - ((((X - mu) / sd) @ Vm) ** 2).sum(1)).clip(min=0)
        out.append((f"pca{m}", coord, {"m": m, "PR": pr, "varianza_spiegata": float(lam[:m].sum() / lam.sum())}, spe))
    return out


@handler()
def punteggi_knn(
    job_name: str = "test",
    versione: str = "",                                     # job di estrai_vettori: anomaly_results_vec_emb_<versione>
    punto: str = "encoder",                                 # cartella nello zip
    blocchi: str = "OPT,SAR,OPT+SAR",
    spazi: str = "euc,std,lw",                              # su ogni blocco
    spazi_concat: str = "lw_blocchi",                       # solo su OPT+SAR
    ks: str = "1,5,10",
    max_dim_lw: int = 4096,                                 # oltre: la lw usa una griglia più grossolana
    rapporto_min_lw: float = 5.0,                           # almeno tante serie di fit per dimensione
    precisione: str = "float64",                            # float32 per i punti con molte dimensioni
    blocco: int = 1024,                                     # righe per passata su GPU
    griglia: int = 0,                                       # 0 = quella estratta; altrimenti la riduce (deve dividerla)
    relativo: bool = True,                                  # anche knn_rel (costa un kNN delle fit tra loro)
    fattori_m: str = "0.8,0.95",                           # spazio pca: m = componenti che spiegano questa quota di varianza    
    max_dim_pca: int = 8192,                                # oltre: spazio pca saltato
    canali: int = 0, 
):
    BLOCCHI_K, SPAZI_K, SPAZI_C = lista(blocchi), lista(spazi), lista(spazi_concat)
    KS = sorted(int(x) for x in lista(ks))
    max_dim_lw, rapporto_min_lw, blocco = int(max_dim_lw), float(rapporto_min_lw), int(blocco)
    griglia, max_dim_pca = int(griglia), int(max_dim_pca)
    relativo = str(relativo).lower() == "true"
    FATTORI = [float(x) for x in lista(fattori_m)]
    if "pca" in SPAZI_K and not FATTORI:
        raise Exception("lo spazio pca richiede almeno un valore in fattori_m")
    if set(BLOCCHI_K) - set(BLOCCHI_VALIDI):
        raise Exception(f"blocchi non validi: {set(BLOCCHI_K) - set(BLOCCHI_VALIDI)}")
    if set(SPAZI_K) - set(SPAZI_MONO):
        raise Exception(f"spazi non validi: {set(SPAZI_K) - set(SPAZI_MONO)} (validi {SPAZI_MONO})")
    if set(SPAZI_C) - set(SPAZI_CONCAT):
        raise Exception(f"spazi_concat non validi: {set(SPAZI_C) - set(SPAZI_CONCAT)} (validi {list(SPAZI_CONCAT)})")
    canali = int(canali)
    if not (canali > 0 or punto in CANALI):
        raise Exception(f"{punto}: numero di canali non presente in CANALI: passalo con il parametro canali")
    if precisione not in ("float64", "float32"):
        raise Exception(f"precisione non valida: {precisione}")
    dtype = torch.float64 if precisione == "float64" else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kmax = max(KS)
    print(f"device {device} | versione {versione} | punto {punto} | blocchi {BLOCCHI_K} | spazi {SPAZI_K} "
          f"+ {SPAZI_C} (solo OPT+SAR) | k {KS} | {precisione} | griglia {griglia or 'estratta'} | "
          f"knn_rel {relativo} | pca m = {FATTORI} x PR", flush=True)

    project = dh.get_project("floods")
    zp = project.get_artifact(f"anomaly_results_vec_emb_{versione}").download(f"/data/vec_{versione}.zip", overwrite=True)
    with zipfile.ZipFile(zp) as z:
        X, IDS = leggi_gruppi(z, punto, GRUPPI)
    os.remove(zp)

    C = canali or CANALI[punto]
    g = int(round(np.sqrt(X["fit"]["OPT"].shape[1] / C)))
    if not C * g * g == X["fit"]["OPT"].shape[1]:
        raise Exception(f"{punto}: {X['fit']['OPT'].shape[1]} dimensioni non sono {C} canali x griglia quadrata")
    G_score = griglia or g
    if not g % G_score == 0:
        raise Exception(f"griglia {G_score} non divide quella estratta ({g})")
    N = len(IDS["fit"])
    y = np.r_[np.zeros(len(IDS["normal"])), np.ones(len(IDS["anom"]))]
    print(f"{punto}: {C} canali, griglia {g}x{g} | fit {N} | thr {len(IDS['thr'])} | test {len(y)}", flush=True)

    ridotti = {}                                            # griglia -> vettori ridotti, calcolati una volta
    def a_griglia(G):
        if G not in ridotti:
            ridotti[G] = {gr: {mod: riduci_griglia(X[gr][mod], C, g, G) for mod in MODALITA} for gr in GRUPPI}
        return ridotti[G]

    risultati, componenti = {}, []
    def salva(chiave, s_thr, s_test, info):
        if not (np.isfinite(s_thr).all() and np.isfinite(s_test).all()):
            raise Exception(f"{chiave}: score non finiti")
        risultati[f"{chiave}__thr"] = s_thr.astype(np.float32)
        risultati[f"{chiave}__test"] = s_test.astype(np.float32)
        componenti.append({"chiave": chiave, **info})

    def calcola(base, info, Ft, Tht, Tet, nome_centro, spe=None):
        """tutti gli score di uno spazio già trasformato"""
        t0 = time.time()
        Bg = torch.as_tensor(Ft, device=device, dtype=dtype)
        nB = (Bg ** 2).sum(1)
        d_th, i_th = knn_gpu(Tht, Bg, nB, kmax, device, dtype, blocco=blocco)
        d_te, i_te = knn_gpu(Tet, Bg, nB, kmax, device, dtype, blocco=blocco)
        if relativo:                                       # densità della banca: kNN delle fit tra loro, senza sé stesse
            d_fit, _ = knn_gpu(Ft, Bg, nB, kmax, device, dtype, escludi_se=True, blocco=blocco)
        del Bg, nB
        if device == "cuda":
            torch.cuda.empty_cache()
        for k in KS:
            q_th, q_te = d_th[:, :k].mean(1), d_te[:, :k].mean(1)
            salva(f"{base}__knn__k{k}", q_th, q_te, {**info, "score": "knn", "parametro": f"k{k}"})
            if relativo:
                dk = d_fit[:, :k].mean(1)                   # per ogni fit: la sua distanza media dai suoi k vicini
                salva(f"{base}__knn_rel__k{k}", q_th / dk[i_th[:, :k]].mean(1), q_te / dk[i_te[:, :k]].mean(1),
                      {**info, "score": "knn_rel", "parametro": f"k{k}"})
        # distanza dalla media delle fit trasformate: Mahalanobis in lw, norma standardizzata in std, angolo dalla
        # direzione media in cos, T2 in pca
        c = Ft.mean(0)
        salva(f"{base}__{nome_centro}__-", np.linalg.norm(Tht - c, axis=1), np.linalg.norm(Tet - c, axis=1),
              {**info, "score": nome_centro, "parametro": "-"})
        if spe is not None:
            salva(f"{base}__spe__-", spe[0], spe[1], {**info, "score": "spe", "parametro": "-"})
        auc = {f"{r['score']} {r['parametro']}": float(roc_auc_score(y, risultati[f"{r['chiave']}__test"]))
               for r in componenti if r["chiave"].startswith(base + "__")}
        print(f"{base}: D {info['D']} | " + " | ".join(f"{p} {a:.3f}" for p, a in auc.items())
              + (f" | shrinkage {info['shrinkage']:.3f}" if "shrinkage" in info else "")
              + (f" | m {info['m']} ({info['varianza_spiegata']:.0%} varianza, PR {info['PR']:.0f})" if "m" in info else "")
              + f" | {time.time() - t0:.0f} s", flush=True)

    for b in BLOCCHI_K:
        n_mod = 2 if b == "OPT+SAR" else 1
        for sp in SPAZI_K + (SPAZI_C if b == "OPT+SAR" else []):
            # tutti gli spazi alla griglia scelta; lw a quella più fine che la stima regge (mai più fine della scelta)
            n_sb = 1 if sp == "lw_blocchi" else n_mod
            G = min(griglia_lw(C, g, n_sb, N, max_dim_lw, rapporto_min_lw), G_score) if sp in SPAZI_SBIANCATI else G_score
            Xg = a_griglia(G)
            F = unisci(Xg, "fit", b)
            Th = unisci(Xg, "thr", b)
            Te = np.concatenate([unisci(Xg, "normal", b), unisci(Xg, "anom", b)])     # normali, poi anomale
            info_b = {"punto": punto, "griglia": G, "blocco": b, "D": int(F.shape[1]), "N/D": N / F.shape[1]}

            if sp == "pca":
                spazi_pca = trasformazioni_pca(F, FATTORI, max_dim_pca, device)
                if not spazi_pca:
                    print(f"{punto} {b} pca: saltato ({F.shape[1]} > {max_dim_pca} dimensioni)", flush=True)
                for nome, tr, inf, spe in spazi_pca:
                    calcola(f"{punto}__g{G}__{b}__{nome}", {**info_b, "spazio": nome, **inf},
                            tr(F), tr(Th), tr(Te), "centro", spe=(spe(Th), spe(Te)))
            else:
                tr, inf = trasformazione_knn(F, sp, C, G, device)
                calcola(f"{punto}__g{G}__{b}__{sp}", {**info_b, "spazio": sp, **inf}, tr(F), tr(Th), tr(Te),
                        "mahalanobis" if sp in SPAZI_SBIANCATI else "centro")
            del F, Th, Te

    # ---------- salvataggio: stesso formato di punteggi_ad ----------
    out_root = f"/data/punteggi_knn_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    np.savez_compressed(f"{out_root}/scores.npz", **{f"{gr}_ids": IDS[gr] for gr in GRUPPI}, **risultati)
    with open(f"{out_root}/componenti.json", "w") as f:
        json.dump(componenti, f, indent=2)
    with open(f"{out_root}/parametri.json", "w") as f:
        json.dump({"versione": versione, "punto": punto, "griglia_estratta": g, "blocchi": BLOCCHI_K,
                   "spazi": SPAZI_K, "spazi_concat": SPAZI_C, "ks": KS, "max_dim_lw": max_dim_lw,
                   "rapporto_min_lw": rapporto_min_lw, "precisione": precisione, "n_fit": N,
                   "griglia": G_score, "relativo": relativo, "fattori_m": FATTORI, "max_dim_pca": max_dim_pca,
                   "device": device}, f, indent=2)
    pubblica(project, f"punteggi_knn_{job_name}", out_root)
    return f"TERMINATO -> punteggi_knn_{job_name} ({len(componenti)} componenti)"