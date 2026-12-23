import os
import zipfile
import shutil
import torch
import numpy as np
import rasterio
import digitalhub as dh
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import random
import time
import zipfile
import re
import xarray as xr
import zarr
import traceback
import tarfile
import io
import csv
from glob import glob
from digitalhub_runtime_python import handler
from scipy.stats import spearmanr
import pandas as pd

from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE
from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE_2d
from floodlib.multimodal_3Dconv_attention import Singlemodal_CAE_attn


matplotlib.use("Agg")  



@handler()
def visualize_series(
    patch_size: int = 256,
    n_images1: int = 4,
    n_channels1: int = 2,
    n_images2: int = 4,
    n_channels2: int = 10,
    output_dim: int = 10,
    mamba: bool = False,
    dataset: str = "Test",
    test_sar: bool = True,
    test_opt: bool = True,
    weights_sar: str = "weights_s1",
    weights_opt: str = "weights_s2",
    n_samples: int = 10,
    job_name: str = "nome",
    ltae: bool = False,
    spac_net: bool = False,
    monodimensional: bool = False,
    sar_channel: int = 0,                 
    recon_channels: list | None = None,   
    save_dir: str = "/data/visual_series",
):
 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, "\n", flush=True)
 
    torch.backends.cudnn.benchmark = True
 
    if recon_channels is None:
        recon_channels = [2, 1, 0]
 
    # progetti digital hub
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")
 
    random_sar_ids = []
    random_opt_ids = []
    cache_sar_dir = "/data/cache_SAR"
    cache_opt_dir = "/data/cache_OPT"
 
    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(f"{dataset}").download("/data/dataset_floods")
    print("OK -> Download terminato", flush=True)
 
    save_dir = save_dir + "_" + job_name
    os.makedirs(save_dir, exist_ok=True)

 
    def _visualizza_input_ricostruzione(input_arr, recon_arr, nome_serie, nome_output, is_sar):
        """
        input_arr, recon_arr: array (n_channels, 4, H, W), gia' in [0,1] (cache crop_norm)
        is_sar=True -> un solo canale in grigio (sar_channel)
        is_sar=False -> RGB con i tre canali di recon_channels (indici su n_channels2)
        """
        try:
            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            fig.suptitle(f"Serie: {nome_serie}", fontsize=16)
 
            for step in range(4):
                if is_sar:
                    img_in = input_arr[sar_channel, step]
                    img_rec = recon_arr[sar_channel, step]
                    kwargs = {"cmap": "gray", "vmin": 0, "vmax": 1}
                else:
                    r, g, b = recon_channels
                    img_in = np.dstack([input_arr[r, step], input_arr[g, step], input_arr[b, step]])
                    img_rec = np.dstack([recon_arr[r, step], recon_arr[g, step], recon_arr[b, step]])
                    img_rec = np.clip(img_rec, 0.0, 1.0)
                    kwargs = {}
 
                axes[0, step].imshow(img_in, **kwargs)
                axes[0, step].set_title(f"Input t{step+1}")
                axes[0, step].axis('off')
 
                axes[1, step].imshow(img_rec, **kwargs)
                axes[1, step].set_title(f"Ricostruito t{step+1}")
                axes[1, step].axis('off')
 
            plt.tight_layout()
            plt.savefig(nome_output, bbox_inches='tight', dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"EXC -> PNG {nome_serie}: {e}", flush=True)
 
    # indicizzo gli ID gia' pronti nella cache (senza estrarre), poi campiono e estraggo
    try:
        sar_available, opt_available = set(), set()
 
        if test_sar:
            for part_path in sorted(glob(os.path.join(dataset_path, "SAR", "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    sar_available.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
            print(f"{len(sar_available)} serie SAR trovate", flush=True)
 
        if test_opt:
            for part_path in sorted(glob(os.path.join(dataset_path, "OPT", "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    opt_available.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
            print(f"{len(opt_available)} serie OPT trovate", flush=True)
 

        if test_sar and test_opt:
            common_available = sar_available & opt_available
            sampled = random.sample(sorted(common_available), min(n_samples, len(common_available))) if common_available else []
            print(f"{len(common_available)} serie presenti in entrambe SAR e OPT, campionate {len(sampled)}", flush=True)
            random_sar_ids = sampled
            random_opt_ids = sampled
        elif test_sar:
            random_sar_ids = random.sample(sorted(sar_available), min(n_samples, len(sar_available))) if sar_available else []
        elif test_opt:
            random_opt_ids = random.sample(sorted(opt_available), min(n_samples, len(opt_available))) if opt_available else []
 
        if test_sar:
            os.makedirs(cache_sar_dir, exist_ok=True)
            wanted_sar = {f"{ID}.npy" for ID in random_sar_ids}
            for part_path in sorted(glob(os.path.join(dataset_path, "SAR", "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    for name in z.namelist():
                        if name in wanted_sar:
                            z.extract(name, cache_sar_dir)
 
        if test_opt:
            os.makedirs(cache_opt_dir, exist_ok=True)
            wanted_opt = {f"{ID}.npy" for ID in random_opt_ids}
            for part_path in sorted(glob(os.path.join(dataset_path, "OPT", "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    for name in z.namelist():
                        if name in wanted_opt:
                            z.extract(name, cache_opt_dir)
 
    except Exception as e:
        print(f"EXC -> recupero liste: {e}", flush=True)
 
    if test_sar:
        try:
            sar_path = project_work.get_artifact(weights_sar).download("/data/weights_sar.pth")
        except Exception as e:
            print(f"EXC -> {weights_sar} non trovato: {e}", flush=True)
            sar_path = None
 
        if sar_path:
            if monodimensional:
                modelSAR = Singlemodal_CAE(input_dim=n_channels1, output_dim=output_dim, n_images=n_images1, mamba=mamba).to(device)
 
            elif ltae:
                modelSAR = Singlemodal_CAE_attn(input_dim=n_channels1, output_dim=16, n_images=n_images1, n_head=8, d_k=8, ltae=ltae, spac_net=spac_net).to(device)

            else:
                modelSAR = Singlemodal_CAE_2d(input_dim=n_channels1, output_dim=output_dim, n_images=n_images1, n_head=8, d_k=8, ltae=ltae).to(device)

 
            state_dict = torch.load(sar_path, map_location=device)
            if all(k.startswith('module.') for k in state_dict.keys()):
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            modelSAR.load_state_dict(state_dict)
            modelSAR.eval()
 
            print("SERIE SAR:", flush=True)
            with torch.no_grad():
                for i, ID in enumerate(random_sar_ids):
                    im = np.load(os.path.join(cache_sar_dir, f"{ID}.npy"))
                    im = torch.from_numpy(im).unsqueeze(0).to(device)   # aggiunge la dimensione batch (gia' croppato/normalizzato)
 
                    if monodimensional:
                        try:
                            latent_vector = modelSAR.encoder(im)
                        except AttributeError as e:
                            print(f"EXC -> nome encoder sar: {e}", flush=True)
                            break
 
                        vector = latent_vector.cpu().numpy().flatten()
                        print(f"ID {i}: {ID} | shape: {list(latent_vector.shape)}", flush=True)
                        print(f"VEC: {np.round(vector, 4)}\n", flush=True)
 
                    # NUOVO: ricostruzione intera (encoder+decoder) e confronto input/output su PNG
                    recon = modelSAR(im)
                    _visualizza_input_ricostruzione(
                        input_arr=im.squeeze(0).cpu().numpy(),
                        recon_arr=recon.squeeze(0).detach().cpu().numpy(),
                        nome_serie=ID,
                        nome_output=os.path.join(save_dir, f"SAR_{ID}_recon.png"),
                        is_sar=True,
                    )

                    print("shape sar input:", im.shape)
                    print("shape sar ricostruzione:", recon.shape)
 
            del modelSAR
            torch.cuda.empty_cache()
 
    if test_opt:
        try:
            opt_path = project_work.get_artifact(weights_opt).download("/data/weights_opt.pth")
        except Exception as e:
            print(f"EXC -> {weights_opt} non trovato: {e}", flush=True)
            opt_path = None
 
        if opt_path:
 
            if monodimensional:
                modelOPT = Singlemodal_CAE(input_dim=n_channels2, output_dim=output_dim, n_images=n_images2, mamba=mamba).to(device)

            elif ltae:
                modelOPT = Singlemodal_CAE_attn(input_dim=n_channels2, output_dim=16, n_images=n_images2, n_head=8, d_k=8, ltae=ltae, spac_net=spac_net).to(device)

            else:
                modelOPT = Singlemodal_CAE_2d(input_dim=n_channels2, output_dim=output_dim, n_images=n_images2, n_head=8, d_k=8, ltae=ltae).to(device)
 
            state_dict = torch.load(opt_path, map_location=device)
            if all(k.startswith('module.') for k in state_dict.keys()):
                state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            modelOPT.load_state_dict(state_dict)
            modelOPT.eval()
 
            print("SERIE OPT:", flush=True)
            with torch.no_grad():
                for i, ID in enumerate(random_opt_ids):
                    im = np.load(os.path.join(cache_opt_dir, f"{ID}.npy"))
                    im = torch.from_numpy(im).unsqueeze(0).to(device)
 
                    if monodimensional:
                        try:
                            latent_vector = modelOPT.encoder(im)
                        except AttributeError as e:
                            print(f"EXC -> nome encoder opt: {e}", flush=True)
                            break
 
                        vector = latent_vector.cpu().numpy().flatten()
                        print(f"ID {i}: {ID} | shape: {list(latent_vector.shape)}", flush=True)
                        print(f"VEC: {np.round(vector, 4)}\n", flush=True)
 
                    # NUOVO: ricostruzione intera e confronto input/output su PNG
                    recon = modelOPT(im)
                    _visualizza_input_ricostruzione(
                        input_arr=im.squeeze(0).cpu().numpy(),
                        recon_arr=recon.squeeze(0).detach().cpu().numpy(),
                        nome_serie=ID,
                        nome_output=os.path.join(save_dir, f"OPT_{ID}_recon.png"),
                        is_sar=False,
                    )

                    print("shape opt input:", im.shape)
                    print("shape opt ricostruzione:", recon.shape)
 
            del modelOPT
            torch.cuda.empty_cache()
 
    # zip png, upload artifact
    zip_base = save_dir.rstrip("/")
    zip_path = f"{zip_base}.zip"
    try:
        shutil.make_archive(zip_base, 'zip', save_dir)
        project_work.log_artifact(
            name=f"PNG_{job_name}_{dataset}",
            kind="artifact",
            source=zip_path
        )
        print(f"OK -> {zip_path} caricato come artifact", flush=True)
    except Exception as e:
        print(f"EXC -> upload zip ricostruzioni: {e}", flush=True)
 
    return "TERMINATO"


@handler()
def visualize_mask(
    dataset: str = "Floods_Anomalies_v2_crop_norm_full",   # artifact con SAR/, OPT/, OPT_RGB/, MASK/ (partNN.zip di .npy)
    n_samples: int = 10,
    min_flood_pixels: int = 1000,    # considera solo serie con almeno questi pixel classe flood (0 = nessun filtro)
    flood_class: int = 2,            # valore della classe flood nella maschera
    flood_instant: int = 3,          # istante (1-4) mostrato con la maschera nella terza riga
    print_mask: bool = True,         # True: terza riga con la maschera sull'ottico di flood_instant; False: solo 2 righe
    sar_channel: int = 0,            # canale SAR in scala di grigi (0 = VV, 1 = VH)
    stored_gamma: float = 2.2,       # rgb_gamma con cui e' stato costruito OPT_RGB: serve per tornare ai valori lineari
    display_gamma: float = 2.0,      # gamma in visualizzazione (>1 schiarisce i mezzi toni, 1.0 = lineare)
    display_stretch: bool = True,    # stira il contrasto (percentili 1-99) sui 4 istanti insieme
    display_saturation: float = 1.4, # 1.0 = colori come salvati, >1 piu' vivaci
    dpi: int = 150,                  # risoluzione dei PNG: 150 ~2 MB e ~1 s ciascuno, 100 ~1 MB e ~0.6 s (utile con molte serie)
    job_name: str = "flood_overlay",
    save_dir: str = "/data/flood_overlay",
):
    """
    Per ogni serie campionata salva un PNG con una colonna per istante:
      riga 0 = serie SAR, canale `sar_channel` in scala di grigi (come visual_series)
      riga 1 = serie ottica true color (da OPT_RGB)
      riga 2 = solo con print_mask=True: l'istante `flood_instant` ottico con i pixel flood
               (MASK) in magenta; gli altri riquadri restano bianchi.
    Con print_mask=False il PNG ha solo le prime due righe.
    La maschera e' una sola per serie (annotazione dell'evento).

    I colori dell'ottico sono regolati solo in visualizzazione, senza ricostruire l'artifact: si torna ai
    valori lineari (stored_gamma), si stira il contrasto sui 4 istanti insieme, si applica
    display_gamma e si aumenta la saturazione. Stessa trasformazione per i tre canali e per
    tutti gli istanti, quindi i colori restano coerenti tra un istante e l'altro.

    SAR, OPT_RGB e MASK vengono letti direttamente dagli zip, una serie alla volta, senza estrarli su
    disco: l'uso di disco extra e' solo quello dei PNG (piu' lo zip finale), anche con migliaia di serie.
    """
    import traceback
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")

    print(f"Download: {dataset}", flush=True)
    dataset_path = project_data.get_artifact(dataset).download("/data/dataset_floods_overlay")
    print(f"OK -> {dataset_path}", flush=True)

    save_dir = save_dir + "_" + job_name
    shutil.rmtree(save_dir, ignore_errors=True)
    os.makedirs(save_dir, exist_ok=True)

    # elenco dei partNN.zip di una modalita', senza glob (nome condiviso tra file in src)
    def _list_parts(modality):
        mod_dir = os.path.join(dataset_path, modality)
        if not os.path.isdir(mod_dir):
            print(f"EXC -> cartella '{modality}' non trovata in {dataset_path}, "
                  f"contenuto: {os.listdir(dataset_path)}", flush=True)
            return []
        parts = sorted(
            os.path.join(mod_dir, n) for n in os.listdir(mod_dir)
            if n.startswith("part") and n.endswith(".zip")
        )
        print(f"OK -> {modality}: {len(parts)} part*.zip trovati", flush=True)
        return parts

    def _enhance(rgb_arr):
        """(3, T, H, W) in [0,1] come salvato in OPT_RGB -> stessa forma, solo per la visualizzazione."""
        x = np.clip(rgb_arr, 0.0, 1.0).astype(np.float32)
        valid = x.sum(axis=0) > 0                       # esclude i pixel nulli (dati mancanti, a 0 in tutti i canali)
        x = x ** stored_gamma                           # torno ai valori lineari
        if display_stretch and valid.any():
            lo, hi = np.percentile(x[:, valid], [1, 99])
            if hi - lo > 1e-6:
                x = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
        x = x ** (1.0 / display_gamma)
        if display_saturation != 1.0:
            lum = (0.2126 * x[0] + 0.7152 * x[1] + 0.0722 * x[2])[None]
            x = np.clip(lum + display_saturation * (x - lum), 0.0, 1.0)
        return x

    def _plot(sar_arr, rgb_arr, flood_mask, ID, n_flood, out_path):
        """
        sar_arr: (T, H, W) in [0,1], gia' ridotto al canale sar_channel
        rgb_arr: (3, T, H, W) in [0,1] gia' regolato per la visualizzazione
        flood_mask: (H, W) bool
        """
        try:
            T = rgb_arr.shape[1]
            t_flood = flood_instant - 1
            if print_mask and not 0 <= t_flood < T:
                raise ValueError(f"flood_instant={flood_instant} fuori da 1..{T}")

            n_rows = 3 if print_mask else 2
            fig, axes = plt.subplots(n_rows, T, figsize=(4 * T, 4 * n_rows), squeeze=False)
            pct = 100.0 * n_flood / flood_mask.size
            title = f"Serie: {ID} | flood: {n_flood} px ({pct:.1f}%)"
            if print_mask:
                title += f", magenta = classe {flood_class}"
            fig.suptitle(title, fontsize=14)

            for t in range(T):
                # riga 0: SAR in scala di grigi
                axes[0, t].imshow(sar_arr[t], cmap="gray", vmin=0, vmax=1)
                axes[0, t].set_title(f"SAR t{t + 1}")
                axes[0, t].axis('off')

                # riga 1: ottico true color
                rgb = np.clip(np.transpose(rgb_arr[:, t], (1, 2, 0)), 0.0, 1.0)     # (H, W, 3)
                axes[1, t].imshow(rgb)
                axes[1, t].set_title(f"OPT t{t + 1}")
                axes[1, t].axis('off')

                # riga 2 (opzionale): maschera sull'ottico di flood_instant, il resto bianco
                if print_mask:
                    if t == t_flood:
                        over = rgb.copy()
                        over[flood_mask] = [1.0, 0.0, 1.0]
                        axes[2, t].imshow(over)
                        axes[2, t].set_title(f"OPT t{t + 1} + flood")
                    axes[2, t].axis('off')

            plt.tight_layout()
            plt.savefig(out_path, bbox_inches='tight', dpi=dpi, facecolor="white")
            plt.close(fig)
            return True
        except Exception as e:
            print(f"EXC -> PNG {ID}: {e}", flush=True)
            print(traceback.format_exc(), flush=True)
            plt.close('all')
            return False

    # ------------------------------------------------------------------
    # 1) ID presenti in SAR, OPT_RGB e MASK, e pixel flood di ogni maschera
    # ------------------------------------------------------------------
    rgb_ids = set()
    for part_path in _list_parts("OPT_RGB"):
        with zipfile.ZipFile(part_path, 'r') as z:
            rgb_ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
    print(f"{len(rgb_ids)} serie OPT_RGB trovate", flush=True)

    # SAR: indice {ID: (zip aperto, nome)} per leggere una serie alla volta piu' avanti
    sar_handles, sar_index = [], {}
    for part_path in _list_parts("SAR"):
        z = zipfile.ZipFile(part_path, 'r')
        sar_handles.append(z)
        for n in z.namelist():
            if n.endswith('.npy'):
                sar_index[n[:-4]] = (z, n)
    print(f"{len(sar_index)} serie SAR trovate", flush=True)

    flood_counts = {}
    for part_path in _list_parts("MASK"):
        with zipfile.ZipFile(part_path, 'r') as z:
            for n in z.namelist():
                if n.endswith('.npy'):
                    m = np.load(io.BytesIO(z.read(n)))
                    flood_counts[n[:-4]] = int((m == flood_class).sum())
    print(f"{len(flood_counts)} maschere trovate", flush=True)

    common = rgb_ids & set(sar_index) & set(flood_counts)
    candidates = sorted(ID for ID in common if flood_counts[ID] >= max(min_flood_pixels, 0))
    print(f"{len(common)} serie con SAR, OPT_RGB e maschera, {len(candidates)} con >= {min_flood_pixels} px flood", flush=True)

    if not candidates:
        for z in sar_handles:
            z.close()
        raise RuntimeError("Nessuna serie candidata: abbassa min_flood_pixels o controlla che l'artifact "
                           "contenga SAR/, OPT_RGB/ e MASK/")

    sampled = random.sample(candidates, min(n_samples, len(candidates)))
    print(f"ID campionati: {sampled}", flush=True)

    # ------------------------------------------------------------------
    # 2) maschere dei campionati in memoria; OPT_RGB e SAR letti direttamente
    #    dagli zip, una serie alla volta (niente estrazione su disco)
    # ------------------------------------------------------------------
    wanted = {f"{ID}.npy" for ID in sampled}

    masks = {}
    for part_path in _list_parts("MASK"):
        with zipfile.ZipFile(part_path, 'r') as z:
            for n in z.namelist():
                if n in wanted:
                    masks[n[:-4]] = np.load(io.BytesIO(z.read(n)))

    verbose = len(sampled) <= 50          # con molte serie: un log ogni 100
    done, n_fail = set(), 0
    t_start = time.time()

    try:
        for part_path in _list_parts("OPT_RGB"):
            with zipfile.ZipFile(part_path, 'r') as z:
                for n in z.namelist():
                    if n not in wanted:
                        continue
                    ID = n[:-4]
                    if ID not in masks:
                        n_fail += 1
                        print(f"EXC -> {ID}: maschera non trovata, salto", flush=True)
                        continue

                    rgb_arr = _enhance(np.load(io.BytesIO(z.read(n))))     # (3, T, H, W)
                    mask = masks[ID]                                       # (H, W)
                    H, W = rgb_arr.shape[2], rgb_arr.shape[3]

                    # SAR della stessa serie, solo il canale richiesto
                    sar_full = np.load(io.BytesIO(sar_index[ID][0].read(sar_index[ID][1])))   # (C, T, H, W)
                    if not 0 <= sar_channel < sar_full.shape[0]:
                        n_fail += 1
                        print(f"EXC -> {ID}: sar_channel={sar_channel} fuori da 0..{sar_full.shape[0] - 1}", flush=True)
                        continue
                    sar_arr = np.clip(sar_full[sar_channel], 0.0, 1.0)            # (T, H, W)
                    if sar_arr.shape != (rgb_arr.shape[1], H, W):
                        print(f"ATTENZIONE -> {ID}: SAR {sar_arr.shape} diverso da OPT_RGB "
                              f"{(rgb_arr.shape[1], H, W)}", flush=True)

                    if mask.shape != (H, W):
                        print(f"ATTENZIONE -> {ID}: maschera {mask.shape} diversa dall'immagine {(H, W)}, "
                              f"ridimensiono (nearest): controlla che siano davvero allineate", flush=True)
                        rows = (np.arange(H) * mask.shape[0]) // H
                        cols = (np.arange(W) * mask.shape[1]) // W
                        mask = mask[rows][:, cols]

                    flood_mask = (mask == flood_class)
                    n_flood = int(flood_mask.sum())
                    ok = _plot(sar_arr, rgb_arr, flood_mask, ID, n_flood,
                               os.path.join(save_dir, f"SAR_OPT_{ID}_flood.png"))
                    done.add(ID)
                    if not ok:
                        n_fail += 1

                    if verbose:
                        print(f"{'OK' if ok else 'EXC'} -> {ID} | sar {sar_arr.shape} | rgb {rgb_arr.shape} | "
                              f"flood px: {n_flood}", flush=True)
                    elif len(done) % 100 == 0 or len(done) == len(sampled):
                        el = time.time() - t_start
                        print(f"{len(done)}/{len(sampled)} serie | {el / 60:.1f} min trascorsi | "
                              f"~{el / len(done) * (len(sampled) - len(done)) / 60:.1f} min rimanenti | "
                              f"{n_fail} errori", flush=True)
    finally:
        for z in sar_handles:
            z.close()

    missing = [ID for ID in sampled if ID not in done]
    if missing:
        print(f"EXC -> {len(missing)} serie campionate non trovate in OPT_RGB, esempio: {missing[:5]}", flush=True)

    n_png = len([f for f in os.listdir(save_dir) if f.endswith(".png")])
    print(f"PNG prodotti: {n_png}", flush=True)
    if n_png == 0:
        raise RuntimeError("Nessun PNG generato: cerca nel log le righe 'EXC ->' qui sopra.")

    zip_base = save_dir.rstrip("/")
    zip_path = f"{zip_base}.zip"
    shutil.make_archive(zip_base, 'zip', save_dir)
    project_work.log_artifact(
        name=f"PNG_{job_name}_{dataset}",
        kind="artifact",
        source=zip_path,
    )
    print(f"OK -> {zip_path} caricato come artifact ({n_png} PNG)", flush=True)

    return "TERMINATO"



def _write_cache_parts(cache_dir, local_root, modality_label, max_part_bytes):
    """
    IDENTICA a quella di crop_norm_artifact, riusata senza modifiche.
 
    Scrive il contenuto di cache_dir in piu' zip da al massimo max_part_bytes
    (calcolato sulla dimensione grezza dei .npy sorgente, quindi la dimensione
    reale di ogni zip compresso sara' sempre <= a questo budget), salvati sotto
    local_root/{modality_label}/partNN.zip.
 
    I .npy sorgente vengono cancellati via via (streaming) per non raddoppiare
    lo spazio mentre si costruisce lo zip corrente. Le PARTI risultanti pero'
    restano sul disco fino alla fine: servono tutte insieme per il singolo
    upload finale dell'intera cartella come un solo artifact.
    """
    modality_dir = os.path.join(local_root, modality_label)
    os.makedirs(modality_dir, exist_ok=True)
 
    part_num = 1
    current_zip = None
    current_path = None
    current_size = 0
 
    def _open_new_part():
        nonlocal current_zip, current_path, current_size
        current_path = os.path.join(modality_dir, f"part{part_num:02d}.zip")
        current_zip = zipfile.ZipFile(current_path, 'w', zipfile.ZIP_DEFLATED)
        current_size = 0
 
    def _close_part():
        nonlocal current_zip, part_num
        current_zip.close()
        size_gb = os.path.getsize(current_path) / 1e9
        print(f"OK -> {modality_label} parte {part_num} pronta ({size_gb:.2f} GB)", flush=True)
        part_num += 1
 
    _open_new_part()
    for fname in os.listdir(cache_dir):
        full_path = os.path.join(cache_dir, fname)
        fsize = os.path.getsize(full_path)
 
        # se aggiungere questo file sfora il budget, chiudo la parte corrente e ne apro una nuova
        if current_size > 0 and current_size + fsize > max_part_bytes:
            _close_part()
            _open_new_part()
 
        current_zip.write(full_path, arcname=fname)
        current_size += fsize
        os.remove(full_path)  # libera spazio .npy subito, file per file
 
    _close_part()
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"OK -> {modality_label} completato, {part_num - 1} parti scritte localmente", flush=True)
 
 
def _list_zarr_groups(split_dir, modality_label):
    """
    Indicizza gli ID di serie disponibili per una modalita' in uno split,
    senza estrarre nulla. Cerca sia il caso 'un solo tar' (es. S1RTC.tar,
    o S2L2A.tar negli split piccoli come test/val) sia il caso 'diviso in
    piu' parti' (es. S2L2A_1.tar, S2L2A_2.tar, S2L2A_3.tar nello split
    train, troppo grande per un unico file) - stessa struttura interna in
    entrambi i casi: "{MODALITA'}/{ID}_{MODALITA'}.zarr.zip" (un solo file
    per serie, uno ZipStore Zarr, non una cartella con tanti membri).
 
    Niente glob: il nome 'glob' e' condiviso tra i file in src e puo'
    diventare il modulo o la funzione a seconda di quale file e' caricato.
 
    Ritorna (lista di tar handle aperti, {ID: (tar_handle_giusto, [nome
    membro nel suo gruppo zarr])}). Tutti gli handle vanno chiusi dal
    chiamante quando non servono piu'.
    """
    tar_paths = sorted(
        os.path.join(split_dir, n) for n in os.listdir(split_dir)
        if n == f"{modality_label}.tar"
        or (n.startswith(f"{modality_label}_") and n.endswith(".tar"))
    )
 
    pattern = re.compile(r"^[^/]+/(.*?)_" + re.escape(modality_label) + r"\.zarr\.zip$")
    handles = []
    groups = {}
    for tar_path in tar_paths:
        tf = tarfile.open(tar_path, 'r:')
        handles.append(tf)
        for member in tf.getmembers():
            m = pattern.match(member.name)
            if m:
                ID = m.group(1)
                if ID not in groups:
                    groups[ID] = (tf, [])
                groups[ID][1].append(member.name)
 
    return handles, groups
 
 
def _list_mask_members(split_dir):
    """
    Indicizza le maschere di uno split: un .tif per serie, "{ID}_annotation_flood.tif"
    dentro MASK.tar (o MASK_*.tar se fosse diviso in parti).
    Ritorna (handle aperti, {ID: (tar_handle, nome membro)}).
    """
    tar_paths = sorted(
        os.path.join(split_dir, n) for n in os.listdir(split_dir)
        if n == "MASK.tar" or (n.startswith("MASK_") and n.endswith(".tar"))
    )
    handles = []
    members = {}
    suffix = "_annotation_flood.tif"
    for tar_path in tar_paths:
        tf = tarfile.open(tar_path, 'r:')
        handles.append(tf)
        for name in tf.getnames():
            base = os.path.basename(name)
            if base.endswith(suffix):
                members[base[:-len(suffix)]] = (tf, name)
    return handles, members
 
 
def _read_zarr_bands(zip_path, band_names_wanted, band_name_map=None):
    """
    Prima meta' di _load_and_process_zarr (stessa aritmetica, nessuna modifica):
    apre un file .zarr.zip (ZipStore Zarr) con variabile 'bands' (time,band,y,x)
    e coordinata 'band' con i nomi veri delle bande, seleziona i canali richiesti
    PER NOME (non per posizione), mette NaN dove nan_mask segnala pixel non validi
    e dove il valore e' un fill-value tipo -9999.
    Ritorna l'array GREZZO (n_channels, n_images, H, W) float32, con NaN.
    """
    store = zarr.storage.ZipStore(zip_path, mode='r')
    ds = xr.open_zarr(store, consolidated=True)
 
    available = [str(b) for b in ds['band'].values]
    wanted = [band_name_map.get(b, b) for b in band_names_wanted] if band_name_map else list(band_names_wanted)
    missing = [b for b in wanted if b not in available]
    if missing:
        store.close()
        raise ValueError(f"bande mancanti {missing}, disponibili nel file: {available}")
 
    data = ds['bands'].sel(band=wanted).values.astype(np.float32)   # (time, channel, H, W)
    data = np.transpose(data, (1, 0, 2, 3))                          # -> (channel, time, H, W)
 
    if 'nan_mask' in ds:
        invalid = np.asarray(ds['nan_mask'].values)                  # (time, H, W), True = non valido
        invalid = np.broadcast_to(invalid[None, :, :, :], data.shape)
        data = np.where(invalid, np.nan, data)
 
    ds.close()
    store.close()
 
    data = np.where(data < -1000, np.nan, data)   # fill-value tipo -9999 (ottico) trattato come mancante
    return data
 
 
def _center_crop(arr, patch_size):
    """
    Ritaglio centrato sugli ultimi due assi (H, W), identico a Singlemodal_Loader._load_and_process:
    start = max(0, (dim - patch_size) // 2). Se l'immagine e' piu' piccola di patch_size non taglia nulla.
    """
    h, w = arr.shape[-2:]
    start_y = max(0, (h - patch_size) // 2)
    start_x = max(0, (w - patch_size) // 2)
    return arr[..., start_y:start_y + patch_size, start_x:start_x + patch_size]
 
 
def _pad_to(arr, patch_size):
    """Padding a zero in basso e a destra fino a patch_size, come nel loader delle serie normali."""
    h, w = arr.shape[-2:]
    pad_y, pad_x = max(0, patch_size - h), max(0, patch_size - w)
    if pad_y == 0 and pad_x == 0:
        return arr
    widths = [(0, 0)] * (arr.ndim - 2) + [(0, pad_y), (0, pad_x)]
    return np.pad(arr, widths, mode='constant', constant_values=0)
 
 
def _percentile_normalize(data, invalid_as_zero=False):
    """
    Normalizzazione come Singlemodal_Loader._load_and_process delle serie normali:
    percentile 2 e 98 calcolati UNA volta su tutta la serie (canali+istanti insieme),
    (x - p_low) / (p_high - p_low), clip in [0,1]. Ritorna (n_channels, n_images, H, W)
    float32. Non modifica l'array in ingresso.
 
    Unica differenza: i pixel non validi (nan_mask / fill-value) sono NaN, quindi i percentili
    sono nanpercentile (identici a np.percentile quando non ci sono NaN) e alla fine i NaN
    diventano 0. Per i pixel non validi il risultato e' lo stesso delle serie normali, dove un
    pixel a 0 o a un fill-value negativo finisce a 0 dopo il clip.
    invalid_as_zero=True conta i pixel non validi come zeri anche nel calcolo dei percentili
    (utile se nelle serie normali i pixel senza dato valgono 0 e partecipano ai percentili).
    """
    if invalid_as_zero:
        stats_data = np.nan_to_num(data, nan=0.0)
        p_low = np.percentile(stats_data, 2)
        p_high = np.percentile(stats_data, 98)
    else:
        p_low = np.nanpercentile(data, 2)
        p_high = np.nanpercentile(data, 98)
    scale = p_high - p_low if (p_high - p_low) > 1e-6 else 1.0
    data = (data - p_low) / scale
    data = np.nan_to_num(data, nan=0.0)
    data = np.clip(data, 0.0, 1.0).astype(np.float32)
    return data
 
 
def _true_color_rgb(raw_opt, rgb_idx, gain=2.5, gamma=2.2):
    """
    Normalizzazione SOLO per la visualizzazione (cartella OPT_RGB): colori naturali
    come nelle immagini Sentinel-2 true color, invece dei percentili calcolati su
    tutte le 10 bande. Il motivo per cui l'OPT normale e' scuro: p98 su tutti i canali
    e' dominato da NIR/SWIR (B8, B8A, B11, B12), molto piu' luminosi del visibile, e
    il rosso/verde/blu finiscono nella parte bassa della scala.
 
    Qui si usano solo le tre bande visibili, con la stessa trasformazione per tutti
    e tre i canali e per tutti gli istanti (bilanciamento colore e confronto tra
    istanti conservati):
      1) unita': se i valori sono DN (p99 > 20) si divide per 10000 -> riflettanza
      2) punto nero: si toglie il 1 percentile (velo atmosferico / offset)
      3) guadagno fisso `gain` (2.5 e' il valore comune per il true color S2) e clip a 1;
         nuvole e neve saturano a bianco, l'acqua resta scura
      4) gamma (~2.2): la riflettanza e' lineare, mentre uno schermo si aspetta valori
         codificati con gamma; senza questo passo i mezzi toni (vegetazione, suolo)
         restano scuri anche con il guadagno
    raw_opt: (n_channels, T, H, W) grezzo con NaN, come da _read_zarr_bands.
    Ritorna ((3, T, H, W) float32 in [0,1] in ordine R,G,B, dict di statistiche per il log).
    """
    rgb = raw_opt[rgb_idx]                         # (3, T, H, W), copia
    if not np.isfinite(rgb).any():
        return np.zeros(rgb.shape, np.float32), {}
 
    raw_p1, raw_p50, raw_p99 = (float(v) for v in np.nanpercentile(rgb, [1, 50, 99]))
    scale = 10000.0 if raw_p99 > 20 else 1.0
    rgb = rgb / scale
 
    black = float(np.nanpercentile(rgb, 1))
    rgb = np.clip(rgb - black, 0.0, None)
    rgb = np.clip(rgb * gain, 0.0, 1.0)
    if gamma != 1.0:
        rgb = rgb ** (1.0 / gamma)
    rgb = np.nan_to_num(rgb, nan=0.0).astype(np.float32)
 
    stats = {
        "raw_p1": round(raw_p1, 4), "raw_p50": round(raw_p50, 4), "raw_p99": round(raw_p99, 4),
        "unita'": "DN/10000" if scale != 1.0 else "riflettanza",
        "punto_nero": round(black, 4),
        "media_out": round(float(rgb.mean()), 3),
        "saturi_%": round(100.0 * float((rgb >= 0.999).mean()), 2),
    }
    return rgb, stats


def _ndwi(raw_opt, idx_green, idx_nir):

    green = raw_opt[idx_green]                         # (T, H, W)
    nir = raw_opt[idx_nir]
    den = green + nir
    with np.errstate(divide='ignore', invalid='ignore'):
        ndwi = (green - nir) / den
    ndwi = np.where(np.abs(den) > 1e-6, ndwi, np.nan)
    ndwi = np.clip(ndwi, -1.0, 1.0)
    ndwi = (ndwi + 1.0) / 2.0
    ndwi = np.nan_to_num(ndwi, nan=0.0).astype(np.float32)
    return ndwi[None]

def _list_zip_members(data_root, folder, pattern):
    """
    Indicizza gli zip di una cartella (es. OPT/OPT_1.zip ... OPT_6.zip) senza estrarre nulla.
    Riconosce i file dal NOME (basename), qualunque sia la cartella interna allo zip.
    pattern: regex con un gruppo che cattura l'ID, es. r"^(.*)_S2L2A\.zarr\.zip$".
    Ritorna (lista di zip handle aperti, {ID: (zip_handle, nome membro)}).
    Gli handle vanno chiusi dal chiamante.
    """
    folder_dir = os.path.join(data_root, folder)
    if not os.path.isdir(folder_dir):
        raise Exception(f"cartella {folder_dir} non trovata, contenuto di {data_root}: {sorted(os.listdir(data_root))}")
    zip_paths = sorted(os.path.join(folder_dir, n) for n in os.listdir(folder_dir) if n.endswith(".zip"))
    if not zip_paths:
        raise Exception(f"nessuno zip in {folder_dir}")

    handles, members = [], {}
    for zip_path in zip_paths:
        zf = zipfile.ZipFile(zip_path, 'r')
        handles.append(zf)
        for name in zf.namelist():
            m = pattern.match(os.path.basename(name))
            if m:
                members[m.group(1)] = (zf, name)

    if not members:
        esempio = handles[0].namelist()[:5]
        for zf in handles:
            zf.close()
        raise Exception(f"nessun file riconosciuto in {folder_dir} con {pattern.pattern}, esempio di membri: {esempio}")
    print(f"OK -> {folder}: {len(zip_paths)} zip, {len(members)} serie", flush=True)
    return handles, members

def _list_tif_members(data_root, folder, sensor, n_images):
    """
    Indicizza gli zip di una cartella (es. SAR/SAR_1.zip ... SAR_6.zip) senza estrarre nulla.
    Un tif per istante: "{ID}_{sensor}_t{t}.tif" (gli istanti di una serie possono stare in zip diversi).
    Ritorna (zip handle aperti, {ID: {t: (zip_handle, nome membro)}}), solo serie con tutti gli istanti 1..n_images.
    """
    folder_dir = os.path.join(data_root, folder)
    if not os.path.isdir(folder_dir):
        raise Exception(f"cartella {folder_dir} non trovata, contenuto di {data_root}: {sorted(os.listdir(data_root))}")
    zip_paths = sorted(os.path.join(folder_dir, n) for n in os.listdir(folder_dir) if n.endswith(".zip"))
    if not zip_paths:
        raise Exception(f"nessuno zip in {folder_dir}")

    pattern = re.compile(r"^(.*)_" + re.escape(sensor) + r"_t(\d+)\.tif$")
    handles, trovati = [], {}
    for zip_path in zip_paths:
        zf = zipfile.ZipFile(zip_path, 'r')
        handles.append(zf)
        for name in zf.namelist():
            m = pattern.match(os.path.basename(name))
            if m:
                trovati.setdefault(m.group(1), {})[int(m.group(2))] = (zf, name)

    if not trovati:
        esempio = handles[0].namelist()[:5]
        for zf in handles:
            zf.close()
        raise Exception(f"nessun tif riconosciuto in {folder_dir} con {pattern.pattern}, esempio: {esempio}")

    attesi = set(range(1, n_images + 1))
    complete = {ID: ist for ID, ist in trovati.items() if attesi <= set(ist)}
    print(f"OK -> {folder}: {len(zip_paths)} zip, {len(complete)} serie complete, "
          f"{len(trovati) - len(complete)} con istanti mancanti", flush=True)
    return handles, complete

def _read_tif_series(istanti, n_images):
    """
    Legge i tif di una serie direttamente dallo zip (senza estrarre) e li impila.
    istanti: {t: (zip_handle, nome)}. Ritorna (array (C, T, H, W) float32 con NaN, descrizioni delle bande).
    """
    serie, descr = [], None
    for t in range(1, n_images + 1):
        zf, name = istanti[t]
        with rasterio.MemoryFile(zf.read(name)) as mem, mem.open() as src:
            img = src.read().astype(np.float32)                 # (C, H, W)
            if src.nodata is not None:
                img[img == src.nodata] = np.nan
            if descr is None:
                descr = list(src.descriptions)
        serie.append(img)
    forme = {s.shape for s in serie}
    if not len(forme) == 1:
        raise Exception(f"istanti con forme diverse: {forme}")
    data = np.stack(serie, axis=1)                              # (C, T, H, W)
    return np.where(data < -1000, np.nan, data), descr


def _norm_banda(nome):
    """'B02' -> 'B2', 'vv' -> 'VV': per confrontare i nomi delle bande senza badare a maiuscole e zeri."""
    return re.sub(r"^B0(\d)$", r"B\1", str(nome).strip().upper())


def _select_bands(raw, descr, wanted, sensore, avvisi):
    """
    Seleziona le bande `wanted` PER NOME se il tif ha le descrizioni delle bande, altrimenti
    assume che il tif contenga esattamente `wanted` in quell'ordine (come faceva il loader, img[:n_channels]).
    avvisi: set condiviso, per stampare l'avviso sull'ordine una volta sola per sensore.
    """
    if descr and all(descr):
        nomi = [_norm_banda(d) for d in descr]
        mancanti = [b for b in wanted if _norm_banda(b) not in nomi]
        if mancanti:
            raise Exception(f"{sensore}: bande mancanti {mancanti}, disponibili nel tif: {descr}")
        return raw[[nomi.index(_norm_banda(b)) for b in wanted]]
    if not raw.shape[0] == len(wanted):
        raise Exception(f"{sensore}: tif senza nomi delle bande e con {raw.shape[0]} bande, attese {len(wanted)}: "
                        f"impossibile sapere quali sono")
    if sensore not in avvisi:
        print(f"ATTENZIONE -> {sensore}: tif senza nomi delle bande, assumo l'ordine {wanted}", flush=True)
        avvisi.add(sensore)
    return raw


@handler()
def crop_norm_artifact(
    series_list_artifact: str = "tutte",                  # "tutte" = tutte le serie trovate; altrimenti artifact .txt con un ID per riga
    anomalies_artifact: str = "Floods_Standard",          # sorgente: SAR/SAR_N.zip e OPT/OPT_N.zip, un tif per istante
    output_name: str = "Floods_Standard_crop_norm_5b_ndwi",
    max_part_gb: float = 15.0,
    max_series: int = 0,            # 0 = nessun limite; N > 0 = solo le prime N (ordine alfabetico) per una prova veloce
    rgb_gain: float = 2.5,          # guadagno fisso della normalizzazione OPT_RGB
    rgb_gamma: float = 2.2,         # gamma della normalizzazione OPT_RGB (1.0 = lineare, piu' scuro)
    patch_size: int = 256,          # ritaglio centrato + padding a zero
    invalid_as_zero: bool = False,  # True: i pixel non validi contano come zeri nei percentili (vedi _percentile_normalize)
    n_images: int = 4,              # istanti per serie (t1 ... t4)
):
    """
    Artifact unico con 3 cartelle, stesse serie in ognuna (un {ID}.npy per serie, in partNN.zip):
      SAR/      (2, T, 256, 256)  float32 [0,1]: VV, VH, percentili 2-98 sulla serie
      OPT/      (6, T, 256, 256)  float32 [0,1]: B2, B3, B8, B11, B12 (percentili 2-98 sulle 5 bande) + NDWI
                                  (calcolato sui grezzi, (NDWI + 1) / 2)
      OPT_RGB/  (3, T, 256, 256)  float32 [0,1]: B4, B3, B2 true color, solo per la visualizzazione
    Sorgente: tif "{ID}_SAR_t{t}.tif" e "{ID}_OPT_t{t}.tif" dentro gli zip delle cartelle SAR/ e OPT/.
    Pipeline: ritaglio centrato -> percentili sul ritaglio -> normalizzazione e clip [0,1] -> padding a zero.
    """
    max_series = int(max_series)
    n_images = int(n_images)
    patch_size = int(patch_size)
    invalid_as_zero = str(invalid_as_zero).lower() == "true"

    project_data = dh.get_project("datasets")
    max_part_bytes = int(max_part_gb * 1024 ** 3)

    sar_bands = ["vv", "vh"]
    opt_bands_project = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]   # bande lette, in quest'ordine
    rgb_idx = [opt_bands_project.index(b) for b in ("B4", "B3", "B2")]                     # R, G, B -> [2, 1, 0]

    # OPT/: 5 bande + NDWI
    opt_bands_sel = ["B2", "B3", "B8", "B11", "B12"]
    opt_sel_idx = [opt_bands_project.index(b) for b in opt_bands_sel]                      # -> [0, 1, 6, 8, 9]
    idx_green, idx_nir = opt_bands_project.index("B3"), opt_bands_project.index("B8")

    local_root = "/data/floods_cache_upload"
    shutil.rmtree(local_root, ignore_errors=True)
    os.makedirs(local_root, exist_ok=True)

    cache_dirs = {
        "SAR": "/data/cache_new_SAR",
        "OPT": "/data/cache_new_OPT",
        "OPT_RGB": "/data/cache_new_OPT_RGB",
    }
    for d in cache_dirs.values():
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    # lista delle serie
    print(f"series_list_artifact ricevuto: {series_list_artifact!r}", flush=True)
    all_series = (series_list_artifact is None
                  or series_list_artifact.strip().lower() in ("", "tutte", "all", "none"))
    if all_series:
        wanted_ids = set()
        print("Nessuna lista: elaboro TUTTE le serie trovate"
              + (f" (al massimo {max_series})" if max_series > 0 else ""), flush=True)
    else:
        print(f"Lista serie richieste: {series_list_artifact}", flush=True)
        ids_path = project_data.get_artifact(series_list_artifact).download("/data/wanted_ids.txt", overwrite=True)
        with open(ids_path, 'r') as f:
            wanted_ids = {line.strip() for line in f if line.strip()}
        if max_series > 0:
            wanted_ids = set(sorted(wanted_ids)[:max_series])
        print(f"OK -> {len(wanted_ids)} serie richieste", flush=True)

    print(f"Download: {anomalies_artifact}", flush=True)
    anom_path = project_data.get_artifact(anomalies_artifact).download("/data/dati_grezzi")
    print("OK -> Download terminato", flush=True)

    n_ok, n_failed = 0, 0
    all_handles = []

    try:
        # indicizzazione: {ID: {t: (zip_handle, nome tif)}}, solo serie con tutti gli istanti
        print("Indicizzazione cartelle SAR e OPT...", flush=True)
        handles_s1, members_s1 = _list_tif_members(anom_path, "SAR", "SAR", n_images)
        all_handles += handles_s1
        handles_s2, members_s2 = _list_tif_members(anom_path, "OPT", "OPT", n_images)
        all_handles += handles_s2
        avvisi = set()

        available = set(members_s1) & set(members_s2)
        print(f"OK -> {len(available)} serie complete sia SAR sia OPT", flush=True)

        if all_series:
            ids = sorted(available)
            if max_series > 0:
                ids = ids[:max_series]
        else:
            ids = sorted(available & wanted_ids)
            mancanti = wanted_ids - available
            if mancanti:
                print(f"EXC -> {len(mancanti)} ID richiesti non trovati, esempio: {sorted(mancanti)[:10]}", flush=True)
        print(f"OK -> {len(ids)} serie da elaborare", flush=True)

        for ID in ids:
            try:
                # lettura grezza (C, T, H, W) con NaN, bande selezionate per nome (o per ordine, vedi _select_bands)
                raw_sar, descr_sar = _read_tif_series(members_s1[ID], n_images)
                raw_opt, descr_opt = _read_tif_series(members_s2[ID], n_images)
                raw_sar = _select_bands(raw_sar, descr_sar, sar_bands, "SAR", avvisi)
                raw_opt = _select_bands(raw_opt, descr_opt, opt_bands_project, "OPT", avvisi)
                raw_hw = raw_opt.shape[2:]                                              # dimensioni prima del ritaglio

                # ritaglio -> percentili sul ritaglio -> normalizzo -> padding
                raw_sar = _center_crop(raw_sar, patch_size)
                raw_opt = _center_crop(raw_opt, patch_size)
                invalid_sar = 100.0 * float(np.isnan(raw_sar).mean())
                invalid_opt = 100.0 * float(np.isnan(raw_opt).mean())

                im_sar = _pad_to(_percentile_normalize(raw_sar, invalid_as_zero), patch_size)   # (2, T, H, W)

                im_opt = _percentile_normalize(raw_opt[opt_sel_idx], invalid_as_zero)          # (5, T, H, W)
                im_ndwi = _ndwi(raw_opt, idx_green, idx_nir)                                   # (1, T, H, W)
                im_opt = _pad_to(np.concatenate([im_opt, im_ndwi], axis=0), patch_size)        # (6, T, H, W)
                if not im_opt.shape[0] == len(opt_bands_sel) + 1:
                    raise Exception(f"OPT con {im_opt.shape[0]} canali, attesi {len(opt_bands_sel) + 1}")

                im_rgb, rgb_stats = _true_color_rgb(raw_opt, rgb_idx, gain=rgb_gain, gamma=rgb_gamma)
                im_rgb = _pad_to(im_rgb, patch_size)                                           # (3, T, H, W)

                # scrivo le cartelle solo a serie completata, cosi' gli ID sono gli stessi ovunque
                np.save(os.path.join(cache_dirs["SAR"], f"{ID}.npy"), im_sar)
                np.save(os.path.join(cache_dirs["OPT"], f"{ID}.npy"), im_opt)
                np.save(os.path.join(cache_dirs["OPT_RGB"], f"{ID}.npy"), im_rgb)

                n_ok += 1
                if n_ok <= 3 or n_ok % 500 == 0:
                    print(f"  [{n_ok}] {ID} | immagine {tuple(raw_hw)} -> SAR {im_sar.shape}, OPT {im_opt.shape} | "
                          f"pixel non validi: SAR {invalid_sar:.2f}%, OPT {invalid_opt:.2f}% | OPT_RGB {rgb_stats}",
                          flush=True)
            except Exception as e:
                n_failed += 1
                print(f"EXC -> serie {ID}: {e}", flush=True)

        print(f"OK -> {n_ok} serie processate, {n_failed} fallite", flush=True)
        if n_ok == 0:
            return "TERMINATO -> nessuna serie processata, controlla i log EXC sopra"

        for label in cache_dirs:
            _write_cache_parts(cache_dirs[label], local_root, label, max_part_bytes)

        print("Upload dell'intera cartella come artifact unico...", flush=True)
        project_data.log_artifact(name=output_name, kind='artifact', source=local_root)
        print(f"OK -> artifact unico caricato ({output_name})", flush=True)

        shutil.rmtree(local_root, ignore_errors=True)
        print("OK -> pulizia locale completata", flush=True)

    except Exception as e:
        print(f"EXC -> costruzione cache fallita: {e}", flush=True)
        print(traceback.format_exc(), flush=True)
    finally:
        for h in all_handles:
            h.close()

    folders = ", ".join(f"{k}/" for k in cache_dirs)
    return f"TERMINATO -> {n_ok} serie in '{output_name}' ({folders}), {n_failed} fallite"


def save_reconstruction_pngs(model, x, save_dir="reconstruction_img", prefix="series", channels=None, device=None):

    os.makedirs(save_dir, exist_ok=True)
 
    if device is None:
        device = next(model.parameters()).device
 
    x = torch.as_tensor(x).float()
    if x.dim() == 4:                # (C, T, H, W)
        x = x.unsqueeze(0)
    x = x.to(device)
 
    model.train()
    with torch.no_grad():
        out = model(x)
 
    x_np = x[0].cpu().numpy()       # (C, T, H, W)
    out_np = out[0].cpu().numpy()   # (C, T, H, W)
    C, T, H, W = x_np.shape
 
    print(f"INPUT  ({prefix}) - min: {x_np.min():.4f}, max: {x_np.max():.4f}, "
          f"mean: {x_np.mean():.4f}, std: {x_np.std():.4f}", flush=True)
    print(f"OUTPUT ({prefix}) - min: {out_np.min():.4f}, max: {out_np.max():.4f}, "
          f"mean: {out_np.mean():.4f}, std: {out_np.std():.4f}", flush=True)
 
    if channels is None:
        channels = list(range(min(3, C)))
    rgb_mode = len(channels) == 3
 
    for t in range(T):
        in_frame = np.clip(x_np[:, t, :, :][channels], 0.0, 1.0)
        out_frame = np.clip(out_np[:, t, :, :][channels], 0.0, 1.0)
        out_path = os.path.join(save_dir, f"{prefix}_t{t + 1}.png")
 
        if rgb_mode:
            in_img = np.transpose(in_frame, (1, 2, 0))
            out_img = np.transpose(out_frame, (1, 2, 0))
 
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(in_img)
            axes[0].set_title(f"Input t{t + 1}")
            axes[1].imshow(out_img)
            axes[1].set_title(f"Output t{t + 1}")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(f"{prefix} - istante {t + 1}/{T} (canali {channels})")
 
        else:
            n_ch = len(channels)
            fig, axes = plt.subplots(2, n_ch, figsize=(3 * n_ch, 6), squeeze=False)
            for i, ch in enumerate(channels):
                axes[0][i].imshow(in_frame[i], cmap="gray", vmin=0, vmax=1)
                axes[0][i].set_title(f"Input ch{ch}")
                axes[0][i].axis("off")
                axes[1][i].imshow(out_frame[i], cmap="gray", vmin=0, vmax=1)
                axes[1][i].set_title(f"Output ch{ch}")
                axes[1][i].axis("off")
            fig.suptitle(f"{prefix} - istante {t + 1}/{T}")
 
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
 
    print(f"OK -> {T} PNG salvati in {save_dir}/ (prefisso '{prefix}')", flush=True)




@handler()
def debug_ocsvm(
    job_name: str = "nome_job",
    dataset_standard: str = "Standard",
    dataset_anomalies: str = "test",
    moco_version: str = "check_v1",
    simple_proj: bool = False,
    attn: bool = False,
    hidden_channels_dim: int = 64,
    pool_grid: int = 1,
    moco_dim: int = 128,
    moco_k: int = 4096,
    moco_m: float = 0.999,
    moco_t: float = 0.07,
    patch_size: int = 256,
    n_images1: int = 4, n_channels1: int = 2,       # sar
    n_images2: int = 4, n_channels2: int = 10,      # ottico
    ocsvm_nu: float = 0.05,                         
    ocsvm_gamma: str = "scale",                     # non usato in debug_ocsvm (resta per compatibilità con la chiamata)
    gamma_mults: str = "1,0.1,0.01,0.001",          # moltiplicatori di gamma="scale", separati da virgola
    standardize: bool = True,                       
    batch_size: int = 32,
    workers: int = 0,
    min_flood_area: float = 10.0,     
    old_vectors: str = ""                                 
):
 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device, "\n", flush=True)
  
    project_work = dh.get_project("floods")
    project_data = dh.get_project("datasets")
 
    # lettura ids serie anomale
    print(f"Lettura serie anomale: {dataset_anomalies}", flush=True)
    anom_path = project_data.get_artifact(f"{dataset_anomalies}").download(f"/data/{dataset_anomalies}")
    ids_per_sensor_anom = {}
 
    for sensor in ("SAR", "OPT"):
        ids = set()
        for part_path in sorted(glob(os.path.join(anom_path, sensor, "part*.zip"))):
            with zipfile.ZipFile(part_path, 'r') as z:
                ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
        ids_per_sensor_anom[sensor] = ids
 
    anom_ids = ids_per_sensor_anom["SAR"] & ids_per_sensor_anom["OPT"]
    num_fit_series = len(anom_ids)
    n_anom_tot = len(anom_ids)
 
    # filtro superficie alluvione
    if min_flood_area > 0:
        try:
            mask_parts = sorted(glob(os.path.join(anom_path, "MASK", "part*.zip")))
 
            flood_area = {}
            for part_path in mask_parts:
                with zipfile.ZipFile(part_path, 'r') as z:
                    for name in z.namelist():
                        if name.endswith('.npy') and name[:-4] in anom_ids:
                            mask = np.load(io.BytesIO(z.read(name)))
                            flood_area[name[:-4]] = 100.0 * float((mask == 2).sum()) / mask.size
 
            anom_ids = {ID for ID in anom_ids if flood_area.get(ID, 0.0) >= min_flood_area}
            print(f"OK -> flood >= {min_flood_area:g}%: {len(anom_ids)} serie su {n_anom_tot}", flush=True)
 
        except Exception as e:
            print(f"EXC -> flood: {e}", flush=True)
 
    anom_ids = sorted(anom_ids)
    print(f"OK -> {len(anom_ids)} serie anomale", "\n", flush=True)
 
 
    # lettura serie normali
    print(f"Lettura serie normali: Floods_{dataset_standard}_crop_norm", flush=True)
    normal_path = project_data.get_artifact(f"Floods_{dataset_standard}_crop_norm").download(f"/data/Floods_{dataset_standard}_crop_norm")
 
    # import ids lits from moco training
    p = project_work.get_artifact(f"moco_2D_testIdsList_{moco_version}").download("/data/det_test_ids.json", overwrite=True)
    with open(p, 'r') as f:
        test_ids = json.load(f)
    print(f"OK -> liste normali caricate: {len(test_ids)} test", flush=True)
    num_fit_series = len(test_ids) - num_fit_series
 
    random.seed(0)
    shuffled_test_ids = random.sample(test_ids, len(test_ids)) 
 
    ids_per_sensor_normal = {}
 
    for sensor in ("SAR", "OPT"):
        ids = set()
        for part_path in sorted(glob(os.path.join(normal_path, sensor, "part*.zip"))):
            with zipfile.ZipFile(part_path, 'r') as z:
                ids.update(n[:-4] for n in z.namelist() if n.endswith('.npy'))
        ids_per_sensor_normal[sensor] = ids
 
    normal_ids = ids_per_sensor_normal["SAR"] & ids_per_sensor_normal["OPT"]
 
    shuffled_test_ids = [ID for ID in shuffled_test_ids if ID in normal_ids]
    normal_fit_ids = shuffled_test_ids[:num_fit_series]                                             # fit -> iperpiano
    normal_test_ids = shuffled_test_ids[num_fit_series:(num_fit_series+len(anom_ids))]              # anomaly detection 
 
 
    print(f"OK -> {len(test_ids)} serie normali tot, {len(normal_fit_ids)} serie fit, {len(normal_test_ids)} serie test normali")
 
    if old_vectors:
        print(f"Upload embedding: anomaly_results_ocsvm_{old_vectors}", flush=True)
        p = project_work.get_artifact(f"anomaly_results_ocsvm_{old_vectors}").download("/data/old_vectors.zip", overwrite=True)
        with zipfile.ZipFile(p) as z:
            z.extract("embeddings.npz", "/data/old_vectors")
            old_results = json.loads(z.read("anomaly_results.json"))
 
        for key, value in (("moco_version", moco_version), ("dataset_anomalies", dataset_anomalies)):
            if old_results.get(key) != value:
                raise ValueError(f"old_vectors={old_vectors} ha {key}={old_results.get(key)}, questo job ha {value}")
 
        old = np.load("/data/old_vectors/embeddings.npz")
        lookup = {}
        for g in ("fit", "normal", "anom"):
            for i, ID in enumerate(old[f"{g}_ids"]):
                lookup[str(ID)] = (old[f"{g}_q"][i], old[f"{g}_k"][i])
 
        def take(ids, nome):
            missing = [ID for ID in ids if ID not in lookup]
            if missing:
                raise ValueError(f"{len(missing)} serie {nome} non presenti in {old_vectors} (es. {missing[:3]})")
            return np.stack([lookup[ID][0] for ID in ids]), np.stack([lookup[ID][1] for ID in ids])
 
        q_fit, k_fit = take(normal_fit_ids, "fit")
        q_normal, k_normal = take(normal_test_ids, "normali test")
        q_anom, k_anom = take(anom_ids, "anomale")
        print(f"OK -> embedding caricatu: {len(q_fit)} fit, {len(q_normal)} normali, {len(q_anom)} anomale", "\n", flush=True)
 
    else:
 
        print("calcolo vettori MoCo", flush = True)
 
        # estrazione serie normal_ids, fit_ids + test_ad_ids
        sar_dir = "/data/cache_SAR"
        opt_dir = "/data/cache_OPT"
 
        os.makedirs(sar_dir, exist_ok=True)
        os.makedirs(opt_dir, exist_ok=True)
        wanted_normal_series = {f"{ID}.npy" for ID in set(normal_fit_ids) | set(normal_test_ids)}
        for modality, cache_dir in [("SAR", sar_dir), ("OPT", opt_dir)]:
            for part_path in sorted(glob(os.path.join(normal_path, modality, "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    for name in z.namelist():
                        if name in wanted_normal_series:
                            z.extract(name, cache_dir)
 
        # caricamento pesi moco
        try:
            encoderSAR = Singlemodal_CAE_2d(input_dim=n_channels1, output_dim=16, n_images=n_images1, n_head=8, d_k=8, ltae=False).to(device)
            encoderOPT = Singlemodal_CAE_2d(input_dim=n_channels2, output_dim=16, n_images=n_images2, n_head=8, d_k=8, ltae=False).to(device)
 
            model = MoCo2encoders_2d(
                base_encoder_q=encoderOPT.encoder,
                base_encoder_k=encoderSAR.encoder,
                dim=moco_dim, K=moco_k, m=moco_m, T=moco_t,
                symmetric=False, device=device,
                hidden_channels_dim=hidden_channels_dim,
                simple_proj=simple_proj,
                pool_grid=pool_grid,
                attn=attn
            ).to(device)
 
            w_path = project_work.get_artifact(f"moco_2D_weights_{moco_version}").download("/data/moco_weights.pth", overwrite=True)
            checkpoint = torch.load(w_path, map_location=device)
            state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
            model.load_state_dict(state_dict)
            model.eval()
            print("OK -> modello MoCo caricato",  "\n", flush=True)
 
        except Exception as e:
            print(f"EXC -> caricamento modello MoCo: {e}", flush=True)
 
        # embedding moco: pesi congelati
        # 2 matrici: rows = serie, cols = dim
        def embed(ids):
            dataset = MoCo2encodersLoader(
                    listIDs=ids, sar_map={}, opt_map={}, transform=None,
                    patch_size=patch_size,
                    n_images1=n_images1, n_channels1=n_channels1,
                    n_images2=n_images2, n_channels2=n_channels2,
                )
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
 
            out_q, out_k = [], []
            with torch.no_grad(), torch.cuda.amp.autocast():
                for im_q, im_k in tqdm(loader, mininterval=30.0):   # im_q = OPT, im_k = SAR
                    im_q = im_q.to(device)
                    im_k = im_k.to(device)
                    _, q, k = model.contrastive_loss(im_q, im_k)
                    out_q.append(q.float().flatten(1).cpu())
                    out_k.append(k.float().flatten(1).cpu())
            return torch.cat(out_q).numpy(), torch.cat(out_k).numpy()
 
        # embedding serie di fit 
        print("Embedding MoCo: serie di fit ocsvm", flush=True)
        q_fit, k_fit = embed(normal_fit_ids)
        print(f"OK -> normali fit: {len(q_fit)} serie, q {q_fit.shape[1]} + k {k_fit.shape[1]} = {q_fit.shape[1] + k_fit.shape[1]} dim", "\n", flush=True)
 
        # embedding serie normali
        print("Embedding MoCo: serie normali", flush=True)
        q_normal, k_normal = embed(normal_test_ids)
        print(f"OK -> normali test: {len(q_normal)} serie, q {q_normal.shape[1]} + k {k_normal.shape[1]} = {q_normal.shape[1] + k_normal.shape[1]} dim", "\n", flush=True)
 
        # pulizia cartelle
        for d in ("/data/cache_SAR", "/data/cache_OPT"):
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d, exist_ok=True)
 
        # estrazione serie anomale
        os.makedirs(sar_dir, exist_ok=True)
        os.makedirs(opt_dir, exist_ok=True)
        wanted_anom_series = {f"{ID}.npy" for ID in anom_ids}
        for modality, cache_dir in [("SAR", sar_dir), ("OPT", opt_dir)]:
            for part_path in sorted(glob(os.path.join(anom_path, modality, "part*.zip"))):
                with zipfile.ZipFile(part_path, 'r') as z:
                    for name in z.namelist():
                        if name in wanted_anom_series:
                            z.extract(name, cache_dir)
 
        # embedding serie anomale
        print("Embedding MoCo: serie anomale", flush=True)
        q_anom, k_anom = embed(anom_ids)
        print(f"OK -> anomale: {len(q_anom)} serie, q {q_anom.shape[1]} + k {k_anom.shape[1]} = {q_anom.shape[1] + k_anom.shape[1]} dim", "\n", flush=True)
 
    # concatenazione
    w_fit = np.concatenate([q_fit, k_fit], axis=1).astype(np.float64)
    w_normal = np.concatenate([q_normal, k_normal], axis=1).astype(np.float64)
    w_anom = np.concatenate([q_anom, k_anom],axis=1).astype(np.float64)
 
    if standardize:
        scaler = StandardScaler().fit(w_fit)
        w_fit, w_normal, w_anom = scaler.transform(w_fit), scaler.transform(w_normal), scaler.transform(w_anom)

    pw = PCA(whiten=True).fit(w_fit)
    z_fit    = pw.transform(w_fit)
    z_normal = pw.transform(w_normal)
    z_anom   = pw.transform(w_anom)    
 
    mults = [float(m) for m in gamma_mults.split(",")]
    gamma_scale = 1 / (z_fit.shape[1] * z_fit.var())                   # quello che sklearn calcola con gamma="scale"
    print(f"nu={ocsvm_nu}, gamma scale={gamma_scale:.6f}, moltiplicatori={mults}, standardize={standardize}", flush=True)

    # riferimento: Mahalanobis (distanza al quadrato dal centro nello spazio con whitening)
    y = np.r_[np.zeros(len(z_normal)), np.ones(len(z_anom))]
    d2 = (np.r_[z_normal, z_anom] ** 2).sum(axis=1)
    print(f"MD (riferimento): auroc {roc_auc_score(y, d2):.4f}", flush=True)

    # per ogni gamma: auroc, correlazione con la distanza dal centro, frazione fuori dal confine (score < 0)
    for mult in mults:
        ocsvm = OneClassSVM(kernel="rbf", nu=ocsvm_nu, gamma=gamma_scale * mult).fit(z_fit)

        # punteggi: decision_function > 0 dentro il confine , < 0 fuori
        score_fit = ocsvm.decision_function(z_fit).astype(np.float64)
        score_normal = ocsvm.decision_function(z_normal).astype(np.float64)
        score_anom = ocsvm.decision_function(z_anom).astype(np.float64)

        auroc = roc_auc_score(y, -np.r_[score_normal, score_anom])
        corr = np.corrcoef(np.r_[score_normal, score_anom], -d2)[0, 1]
        print(f"gamma = scale x {mult:<7g} | auroc {auroc:.4f} | corr con distanza dal centro {corr:+.2f} | "
              f"fuori dal confine (score < 0): fit {(score_fit < 0).mean():.3f}, normali {(score_normal < 0).mean():.3f}, anomale {(score_anom < 0).mean():.3f}", flush=True)

    return "TERMINATO -> debug ocsvm"    




def _index_parts(root, modality):
    """
    Trova la cartella {modality}/ dentro l'artifact scaricato e indicizza tutte le
    partNN.zip: {ID: (zipfile aperto, nome membro)}. Gli handle vanno chiusi dal chiamante.
    """
    mod_dir = None
    for dirpath, _, _ in os.walk(root):
        if os.path.basename(dirpath) == modality:      # confronto esatto: "OPT" != "OPT_RGB"
            mod_dir = dirpath
            break
    if mod_dir is None:
        raise FileNotFoundError(f"cartella {modality}/ non trovata in {root}")

    handles, index = [], {}
    for n in sorted(os.listdir(mod_dir)):
        if n.endswith(".zip"):
            zf = zipfile.ZipFile(os.path.join(mod_dir, n), 'r')
            handles.append(zf)
            for name in zf.namelist():
                if name.endswith(".npy"):
                    index[os.path.basename(name)[:-4]] = (zf, name)
    return handles, index


def _load_npy(zf, name):
    """Legge un .npy da dentro uno zip direttamente in memoria, senza estrarlo su disco."""
    return np.load(io.BytesIO(zf.read(name)))


def _split_in_4(arr, tile=128):
    """
    (..., 2*tile, 2*tile) -> [k0 alto-sx, k1 alto-dx, k2 basso-sx, k3 basso-dx],
    ognuno (..., tile, tile). Taglia solo gli ultimi due assi: canali e istanti restano intatti.
    """
    h, w = arr.shape[-2:]
    if (h, w) != (2 * tile, 2 * tile):
        raise ValueError(f"forma spaziale {(h, w)}, attesa {(2 * tile, 2 * tile)}")
    return [arr[..., y:y + tile, x:x + tile] for y in (0, tile) for x in (0, tile)]


@handler()
def split_tiles_artifact(
    input_artifact: str = "Floods_Anomalies_v2_crop_norm_full",
    stats_name: str = "Floods_Anomalies_v2_tiles128_stats",   # artifact con il CSV di tutti i tasselli
    output_name: str = "Floods_Anomalies_v2_tiles128",        # artifact con i tasselli selezionati
    tile: int = 128,
    max_part_gb: float = 15.0,
    max_series: int = 0,          # 0 = tutte; N > 0 = solo le prime N serie originali per una prova
    min_flood_pct: float = 5.0,   # tiene i tasselli con flood_pct >= questo valore
    max_per_event: int = 0,       # tetto di tasselli per evento (codice EMSR); 0 = nessun tetto
    seed: int = 0,                # seme del campionamento per evento: stessa selezione a ogni run
):
    """
    Divide ogni serie in 4 nuove serie tile x tile ({ID}_k0..k3), ognuna con tutti gli istanti
    originali, e salva solo quelle selezionate:
      - flood_pct (classe 2 della maschera) >= min_flood_pct
      - al massimo max_per_event per evento, campionate a caso con `seed` (0 = nessun tetto)
    Output (stessa organizzazione dell'artifact di partenza, un {ID}_k{k}.npy per serie in partNN.zip):
      SAR/ (2, 4, tile, tile), OPT/ (10, 4, tile, tile), OPT_RGB/ (3, 4, tile, tile), MASK/ (tile, tile)
    In piu' carica stats_name: CSV con le statistiche di TUTTI i tasselli e la colonna `selected`.
    """
    project_data = dh.get_project("datasets")
    max_part_bytes = int(max_part_gb * 1024 ** 3)
    modalities = ["SAR", "OPT", "OPT_RGB", "MASK"]

    local_root = "/data/tiles_upload"
    shutil.rmtree(local_root, ignore_errors=True)
    os.makedirs(local_root, exist_ok=True)
    cache_dirs = {m: f"/data/cache_tiles_{m}" for m in modalities}
    for d in cache_dirs.values():
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    print(f"Download: {input_artifact}", flush=True)
    in_path = project_data.get_artifact(input_artifact).download("/data/tiles_input", overwrite=True)
    print("OK -> Download terminato", flush=True)

    handles, indexes = [], {}
    rows, selected = [], []
    n_ok, n_failed, n_saved, n_save_failed = 0, 0, 0, 0
    try:
        for m in modalities:
            h, idx = _index_parts(in_path, m)
            handles += h
            indexes[m] = idx

        # --- serie originali ---
        all_ids = set().union(*(set(indexes[m]) for m in modalities))
        print(f"SERIE ORIGINALI -> {len(all_ids)} ID distinti in totale", flush=True)
        for m in modalities:
            print(f"  {m}: {len(indexes[m])} serie", flush=True)

        # --- serie presenti in tutte le cartelle ---
        ids = sorted(set.intersection(*(set(indexes[m]) for m in modalities)))
        print(f"SERIE IN TUTTE LE CARTELLE -> {len(ids)}", flush=True)
        escluse = sorted(all_ids - set(ids))
        if escluse:
            print(f"  {len(escluse)} escluse perche' mancanti in almeno una cartella, esempio: {escluse[:10]}", flush=True)
        if max_series > 0:
            ids = ids[:max_series]
            print(f"  limitate a {len(ids)} per la prova (max_series={max_series})", flush=True)

        # ------------------------------------------------------------------
        # PASSO 1: statistiche di tutti i tasselli (legge solo la maschera)
        # ------------------------------------------------------------------
        for ID in ids:
            try:
                for k, mk in enumerate(_split_in_4(_load_npy(*indexes["MASK"][ID]), tile)):
                    rows.append({
                        "tile_id": f"{ID}_k{k}", "ID": ID, "evento": ID.split("_")[0], "k": k,
                        "flood_pct": round(100.0 * float((mk == 2).mean()), 3),
                        "water_pct": round(100.0 * float((mk == 1).mean()), 3),
                        "selected": False,
                    })
                n_ok += 1
            except Exception as e:
                n_failed += 1
                print(f"EXC -> maschera {ID}: {e}", flush=True)
        print(f"TASSELLI TOTALI -> {len(rows)} da {n_ok} serie ({n_failed} fallite)", flush=True)

        # ------------------------------------------------------------------
        # PASSO 2: selezione (soglia flood + tetto per evento)
        # ------------------------------------------------------------------
        by_event = {}
        for r in rows:
            if r["flood_pct"] >= min_flood_pct:
                by_event.setdefault(r["evento"], []).append(r)
        n_candidates = sum(len(g) for g in by_event.values())

        rng = random.Random(seed)
        n_cut = 0
        for ev in sorted(by_event):                                  # ordine fisso -> campionamento ripetibile
            group = sorted(by_event[ev], key=lambda r: r["tile_id"])
            if max_per_event > 0 and len(group) > max_per_event:
                group = rng.sample(group, max_per_event)
                n_cut += 1
            selected += group
        for r in selected:
            r["selected"] = True

        counts = {}
        for r in selected:
            counts[r["evento"]] = counts.get(r["evento"], 0) + 1
        tetto = max_per_event if max_per_event > 0 else "nessuno"
        print(f"CANDIDATI (flood_pct >= {min_flood_pct}) -> {n_candidates} tasselli, {len(by_event)} eventi", flush=True)
        print(f"SELEZIONATI (tetto {tetto}, {n_cut} eventi tagliati) -> {len(selected)} tasselli, "
              f"{len(counts)} eventi", flush=True)
        if counts:
            top = sorted(counts.items(), key=lambda x: -x[1])
            print(f"  evento piu' grande: {top[0][0]} = {top[0][1]} ({100 * top[0][1] / len(selected):.1f}%), "
                  f"primi 10: {100 * sum(n for _, n in top[:10]) / len(selected):.1f}%", flush=True)

        # ------------------------------------------------------------------
        # PASSO 3: salvataggio dei tasselli selezionati, tutte le modalita'
        # ------------------------------------------------------------------
        sel_by_id = {}
        for r in selected:
            sel_by_id.setdefault(r["ID"], []).append(r["k"])

        for i, ID in enumerate(sorted(sel_by_id), 1):
            try:
                # carico e divido tutto prima di scrivere: se una modalita' fallisce non resta nulla a meta'
                tiles = {m: _split_in_4(_load_npy(*indexes[m][ID]), tile) for m in modalities}
                for k in sorted(sel_by_id[ID]):
                    for m in modalities:
                        np.save(os.path.join(cache_dirs[m], f"{ID}_k{k}.npy"), tiles[m][k])
                    n_saved += 1
                if i <= 3 or i % 500 == 0:
                    print(f"  [{i}/{len(sel_by_id)}] {ID} | k salvati {sorted(sel_by_id[ID])} | "
                          f"forma OPT {tiles['OPT'][0].shape}", flush=True)
            except Exception as e:
                n_save_failed += len(sel_by_id[ID])
                print(f"EXC -> salvataggio {ID}: {e}", flush=True)
    finally:
        for zf in handles:
            zf.close()

    # l'input non serve piu': libero disco prima di creare i nuovi zip
    shutil.rmtree("/data/tiles_input", ignore_errors=True)
    print(f"SERIE FINALI -> {n_saved} tasselli salvati ({n_save_failed} falliti)", flush=True)

    if not rows:
        return "TERMINATO -> nessuna serie divisa: controlla i log EXC sopra"

    # --- CSV con le statistiche di tutti i tasselli + colonna selected ---
    csv_path = "/data/tiles_stats.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    project_data.log_artifact(name=stats_name, kind='artifact', source=csv_path)
    print(f"OK -> CSV caricato come artifact '{stats_name}' ({len(rows)} righe)", flush=True)
    os.remove(csv_path)

    if n_saved == 0:
        return f"TERMINATO -> nessun tassello selezionato/salvato, artifact '{output_name}' non creato"

    # --- artifact con i tasselli selezionati, stessa struttura dell'originale ---
    for label in cache_dirs:
        _write_cache_parts(cache_dirs[label], local_root, label, max_part_bytes)

    print("Upload dell'intera cartella come artifact unico...", flush=True)
    project_data.log_artifact(name=output_name, kind='artifact', source=local_root)
    print(f"OK -> artifact unico caricato ({output_name})", flush=True)
    shutil.rmtree(local_root, ignore_errors=True)

    return (f"TERMINATO -> {n_saved} tasselli salvati in '{output_name}' "
            f"(flood >= {min_flood_pct}%, tetto {tetto}), {len(counts)} eventi, CSV in '{stats_name}'")



@handler()
def FloodsImage(
    version: str = "v1",
):
    print(f"versione: {version}")
    print("passaporto")

    return("TERMINATO")



@handler()
def salva_flood_area(dataset_anomalies: str = "Floods_Anomalies_v2_crop_norm_full"):
    project_data = dh.get_project("datasets")
    project_work = dh.get_project("floods")

    print(f"Download: {dataset_anomalies}", flush=True)
    path = project_data.get_artifact(dataset_anomalies).download(f"/data/{dataset_anomalies}", overwrite=True)
    mask_dir = os.path.join(path, "MASK")
    if not os.path.isdir(mask_dir):
        raise ValueError(f"cartella MASK non trovata in {dataset_anomalies}: il dataset è stato creato con include_mask=False?")

    righe = []
    for part in sorted(n for n in os.listdir(mask_dir) if n.startswith("part") and n.endswith(".zip")):
        with zipfile.ZipFile(os.path.join(mask_dir, part)) as z:
            for name in z.namelist():
                if name.endswith(".npy"):
                    m = np.load(io.BytesIO(z.read(name)))
                    righe.append({"ID": name[:-4],
                                  "flood_area": 100.0 * float((m == 2).mean()),      # % di pixel alluvionati
                                  "water_area": 100.0 * float((m == 1).mean())})     # % di acqua permanente
        print(f"OK -> {part}: {len(righe)} serie finora", flush=True)

    df = pd.DataFrame(righe)
    df.to_csv("/data/flood_area.csv", index=False)
    print(df.describe().round(2).to_string(), flush=True)
    #print(f"pre_proj vs acqua permanente: {spearmanr(anom.p_pre, anom.water_area).correlation:+.3f}")
    project_work.log_artifact(name=f"flood_area_{dataset_anomalies}", source="/data/flood_area.csv", kind="artifact")
    return f"TERMINATO -> {len(df)} serie"


@handler()
def flood_pct_csv(
    anomalies_artifact: str = "Floods_Anomalies_v2_crop_norm_full",   # lo stesso artifact usato per estrarre gli embedding
    output_name: str = "flood_pct_Floods_Anomalies_v2",
    griglia: int = 4,               # percentuale anche per cella di una griglia griglia x griglia (0 = no)
):
    """
    Legge MASK/partNN.zip dell'artifact crop_norm ({ID}.npy, (H, W) uint8: 0 = niente, 1 = acqua permanente,
    2 = flood) e scrive un CSV con una riga per serie:
      ID, flood_pct, acqua_pct, [flood_cRC per ogni cella della griglia]
    Le percentuali sono sul ritaglio 256x256 (stesso ritaglio delle immagini da cui vengono gli embedding).
    """
    import io
    griglia = int(griglia)
    project_data = dh.get_project("datasets")
    project_work = dh.get_project("floods")

    print(f"Download: {anomalies_artifact}", flush=True)
    root = project_data.get_artifact(anomalies_artifact).download("/data/anom_crop_norm", overwrite=True)
    print("OK -> Download terminato", flush=True)

    # la cartella MASK puo' essere a profondita' diverse a seconda di come e' stato scaricato l'artifact
    mask_dirs = [os.path.join(r, d) for r, ds, _ in os.walk(root) for d in ds if d == "MASK"]
    if not mask_dirs:
        raise ValueError(f"nessuna cartella MASK in {root}: l'artifact e' stato creato con include_mask=True?")
    mask_dir = mask_dirs[0]
    parti = sorted(os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith(".zip"))
    print(f"OK -> {len(parti)} parti in {mask_dir}", flush=True)

    righe = []
    for parte in parti:
        with zipfile.ZipFile(parte) as z:
            for nome in z.namelist():
                if not nome.endswith(".npy"):
                    continue
                ID = os.path.basename(nome)[:-4]
                mask = np.load(io.BytesIO(z.read(nome)))
                riga = {"ID": ID,
                        "flood_pct": 100.0 * float((mask == 2).mean()),
                        "acqua_pct": 100.0 * float((mask == 1).mean())}
                if griglia > 0:                                   # stessa suddivisione dell'adaptive pooling (H divisibile)
                    H, W = mask.shape
                    for r in range(griglia):
                        for c in range(griglia):
                            blocco = mask[r * H // griglia:(r + 1) * H // griglia, c * W // griglia:(c + 1) * W // griglia]
                            riga[f"flood_c{r}{c}"] = 100.0 * float((blocco == 2).mean())
                righe.append(riga)
        print(f"OK -> {os.path.basename(parte)}: {len(righe)} serie finora", flush=True)

    shutil.rmtree(root, ignore_errors=True)                       # libera subito il disco (SAR/OPT non servono)

    df = pd.DataFrame(righe).sort_values("ID")
    out = f"/data/{output_name}.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    print(f"OK -> {len(df)} serie | flood_pct: mediana {df.flood_pct.median():.2f}%, "
          f"> 0: {(df.flood_pct > 0).mean():.0%} delle serie", flush=True)
    project_work.log_artifact(name=output_name, source=out, kind="artifact")
    return f"TERMINATO -> {output_name} ({len(df)} serie)"




@handler()
def confronto_sorgenti(
    job_name: str = "confronto_sorgenti",
    dataset_standard: str = "Standard",
    dataset_anomalies: str = "test",
    n_series: int = 400,
    istanti: str = "0,1",                                   # istanti prima dell'alluvione (alluvione = 2)
    n_images: int = 4,
    nomi_sar: str = "VV,VH",                                # ordine dei canali SAR nella cache
    nomi_opt: str = "B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12",     # ordine dei canali OPT nella cache: VERIFICALO
    emsr_dal_2022: int = 560,                               # primo numero EMSR considerato 2022+ (approssimato)
    soglia_piatta: float = 1e-4,                            # std sotto cui un istante è "piatto" (immagine nera/vuota)
    seed: int = 0,
):
    ist = [int(s) for s in istanti.split(",")]
    MOD = {"SAR": nomi_sar.split(","), "OPT": nomi_opt.split(",")}
    if not all(0 <= t < n_images for t in ist):
        raise Exception(f"istanti {ist} fuori da 0..{n_images - 1}")
    for mod, nomi in MOD.items():
        if not len(nomi) != n_images:
            raise Exception(f"{mod}: {len(nomi)} canali come n_images, assi non riconoscibili dalla forma")

    project_data = dh.get_project("datasets")
    project_work = dh.get_project("floods")

    # ---------- download (come negli altri job) ----------
    print(f"Download normali: {dataset_standard}", flush=True)
    normal_path = project_data.get_artifact(f"{dataset_standard}").download(
        f"/data/{dataset_standard}")
    print(f"Download anomale: {dataset_anomalies}", flush=True)
    anom_path = project_data.get_artifact(dataset_anomalies).download(f"/data/{dataset_anomalies}")

    def indice(radice, mod):
        idx = {}
        for part_path in sorted(glob(os.path.join(radice, mod, "part*.zip"))):
            with zipfile.ZipFile(part_path, "r") as z:
                for n in z.namelist():
                    if n.endswith(".npy"):
                        idx[n[:-4]] = part_path
        if not idx:
            raise Exception(f"nessun .npy {mod} trovato in {radice}")
        return idx

    IDX = {mod: (indice(normal_path, mod), indice(anom_path, mod)) for mod in MOD}
    comuni = sorted(set.intersection(*(set(iN) & set(iA) for iN, iA in IDX.values())))
    print(f"OK -> ID in comune (entrambe le modalità, entrambi i dataset): {len(comuni)}", flush=True)
    if not comuni:
        raise Exception("nessun ID in comune tra normali e anomale: controlla il formato degli ID")
    random.seed(seed)
    campione = random.sample(comuni, min(n_series, len(comuni)))
    print(f"OK -> {len(campione)} serie campionate", "\n", flush=True)

    def leggi(part_path, ID, n_ch):
        with zipfile.ZipFile(part_path, "r") as z:
            arr = np.load(io.BytesIO(z.read(f"{ID}.npy"))).astype(np.float32)
        if not arr.ndim == 4:
            raise Exception(f"{ID}: attesi 4 assi, forma {arr.shape}")
        a_t = [i for i, s in enumerate(arr.shape) if s == n_images]
        a_c = [i for i, s in enumerate(arr.shape) if s == n_ch]
        if not (len(a_t) == 1 and len(a_c) == 1):
            raise Exception(f"{ID}: impossibile riconoscere tempo/canali dalla forma {arr.shape}")
        spaziali = [i for i in range(4) if i not in (a_t[0], a_c[0])]
        return np.transpose(arr, (a_t[0], a_c[0], *spaziali))       # (tempo, canali, H, W)

    def num_emsr(ID):
        try:
            return int(ID.split("_")[0].replace("EMSR", ""))
        except ValueError:
            return -1

    # ---------- statistiche per serie, modalità, istante, canale ----------
    righe, piatte, forme = [], [], set()
    for k, ID in enumerate(campione):
        for mod, nomi in MOD.items():
            iN, iA = IDX[mod]
            xN, xA = leggi(iN[ID], ID, len(nomi)), leggi(iA[ID], ID, len(nomi))
            forme.add((mod, xN.shape, xA.shape))
            for t in range(n_images):                                 # immagini piatte: tutti gli istanti
                for ds, x in (("N", xN), ("A", xA)):
                    piatte.append({"ID": ID, "mod": mod, "dataset": ds, "istante": t,
                                   "piatta": bool(np.nanstd(x[t], axis=(1, 2)).max() < soglia_piatta)})
            for t in ist:
                for c, nome in enumerate(nomi):
                    vN = xN[t, c][np.isfinite(xN[t, c])]
                    vA = xA[t, c][np.isfinite(xA[t, c])]
                    if not (vN.size and vA.size):
                        continue
                    pN, pA = np.percentile(vN, [10, 50, 90]), np.percentile(vA, [10, 50, 90])
                    righe.append({
                        "ID": ID, "evento": ID.split("_")[0], "periodo": "2022+" if num_emsr(ID) >= emsr_dal_2022 else "pre-2022",
                        "mod": mod, "istante": t, "canale": nome,
                        "mediana_N": pN[1], "mediana_A": pA[1],
                        "contrasto_N": pN[2] - pN[0], "contrasto_A": pA[2] - pA[0],
                        "std_N": vN.std(), "std_A": vA.std(),
                    })
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(campione)} serie lette", flush=True)
    print(f"forme (modalità, normali, anomale): {forme}", "\n", flush=True)

    df = pd.DataFrame(righe)
    df["diff_mediana"] = df["mediana_A"] - df["mediana_N"]
    df["diff_contrasto"] = df["contrasto_A"] - df["contrasto_N"]
    df["rapporto_std"] = df["std_A"] / df["std_N"].where(df["std_N"] > 0)

    def riassumi(g, chiavi):
        out = []
        for misura, rif in (("diff_mediana", "mediana_N"), ("diff_contrasto", "contrasto_N")):
            v = g[misura].to_numpy()
            if len(v) < 2:
                continue
            se = v.std(ddof=1) / np.sqrt(len(v))
            out.append({**chiavi, "misura": misura, "n": len(v), "media": float(v.mean()),
                        "ic95_basso": float(v.mean() - 1.96 * se), "ic95_alto": float(v.mean() + 1.96 * se),
                        "% positivi": float(100 * (v > 0).mean()),
                        "d": float(v.mean() / g[rif].std(ddof=1))})
        r = g["rapporto_std"].dropna()
        out.append({**chiavi, "misura": "rapporto_std (mediana)", "n": len(r), "media": float(r.median()),
                    "% positivi": float(100 * (r > 1).mean())})
        return out

    # riepilogo per modalità, istante, canale
    rie = pd.DataFrame([r for (mod, t, c), g in df.groupby(["mod", "istante", "canale"])
                        for r in riassumi(g, {"mod": mod, "istante": int(t), "canale": c})])
    # ottico: confronto prima / dopo il 2022 (offset +1000)
    rie_periodo = pd.DataFrame([r for (c, p), g in df[df["mod"] == "OPT"].groupby(["canale", "periodo"])
                                for r in riassumi(g, {"canale": c, "periodo": p}) if r["misura"] == "diff_mediana"])

    per_evento = df.groupby(["mod", "canale", "evento"])["diff_mediana"].mean()
    coerenza = per_evento.groupby(["mod", "canale"]).apply(lambda s: float((np.sign(s) == np.sign(s.median())).mean()))
    med = df.groupby(["mod", "canale"])[["mediana_N", "mediana_A"]].median()
    pia = pd.DataFrame(piatte).groupby(["mod", "dataset", "istante"])["piatta"].mean().unstack() * 100

    pd.set_option("display.width", 220)
    print("mediane per canale (normali, anomale):\n", med.round(4).to_string(), "\n", flush=True)
    print("% istanti piatti (immagini nere o vuote):\n", pia.round(1).to_string(), "\n", flush=True)
    print("coerenza del segno tra eventi:\n", coerenza.round(2).to_string(), "\n", flush=True)
    print("===== RIEPILOGO =====\n", rie.round(4).to_string(index=False), "\n", flush=True)
    print("===== OTTICO PRIMA / DOPO 2022 =====\n", rie_periodo.round(4).to_string(index=False), flush=True)

    # ---------- salvataggio ----------
    out_root = f"/data/confronto_sorgenti_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    df.to_csv(os.path.join(out_root, "per_serie.csv"), index=False)
    rie.to_csv(os.path.join(out_root, "riepilogo.csv"), index=False)
    rie_periodo.to_csv(os.path.join(out_root, "ottico_per_periodo.csv"), index=False)
    per_evento.to_csv(os.path.join(out_root, "per_evento.csv"))
    pd.DataFrame(piatte).to_csv(os.path.join(out_root, "istanti_piatti.csv"), index=False)
    with open(os.path.join(out_root, "parametri.json"), "w") as f:
        json.dump({"job_name": job_name, "dataset_standard": dataset_standard, "dataset_anomalies": dataset_anomalies,
                   "n_series": len(campione), "istanti": ist, "canali": MOD, "emsr_dal_2022": emsr_dal_2022,
                   "seed": seed, "forme": [str(f) for f in forme]}, f, indent=2)
    shutil.make_archive(out_root, "zip", out_root)
    project_work.log_artifact(name=f"confronto_sorgenti_{job_name}", source=f"{out_root}.zip", kind="artifact")
    return "TERMINATO -> confronto sorgenti SAR/OPT"


@handler()
def confronto_sorgenti_gruppi(
    job_name: str = "confronto_gruppi",
    dataset_standard: str = "Floods_Standard_crop_norm",
    dataset_anomalies: str = "Floods_Anomalies_v3_crop_norm",
    gruppo: str = "evento",                                  # "evento" (EMSR) oppure "tile" (MGRS)
    n_per_gruppo: int = 20,                                  # serie massime per lato e per gruppo
    min_per_gruppo: int = 5,                                 # serie minime per lato per usare il gruppo
    istanti: str = "0",                                      # 0 = un mese prima: il controllo pulito
    n_images: int = 4,
    nomi_sar: str = "VV,VH",
    nomi_opt: str = "B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12",
    seed: int = 0,
):
    ist = [int(s) for s in istanti.split(",")]
    MOD = {"SAR": nomi_sar.split(","), "OPT": nomi_opt.split(",")}
    if not gruppo in ("evento", "tile"):
        raise Exception("gruppo deve essere 'evento' o 'tile'")
    if not all(0 <= t < n_images for t in ist):
        raise Exception(f"istanti {ist} fuori da 0..{n_images - 1}")

    project_data = dh.get_project("datasets")
    project_work = dh.get_project("floods")
    normal_path = project_data.get_artifact(dataset_standard).download(f"/data/{dataset_standard}")
    anom_path = project_data.get_artifact(dataset_anomalies).download(f"/data/{dataset_anomalies}")

    def indice(radice, mod):
        idx = {}
        for part_path in sorted(glob(os.path.join(radice, mod, "part*.zip"))):
            with zipfile.ZipFile(part_path, "r") as z:
                for n in z.namelist():
                    if n.endswith(".npy"):
                        idx[n[:-4]] = part_path
        if not idx:
            raise Exception(f"nessun .npy {mod} trovato in {radice}")
        return idx

    def leggi(part_path, ID, n_ch):
        with zipfile.ZipFile(part_path, "r") as z:
            arr = np.load(io.BytesIO(z.read(f"{ID}.npy"))).astype(np.float32)
        a_t = [i for i, s in enumerate(arr.shape) if s == n_images]
        a_c = [i for i, s in enumerate(arr.shape) if s == n_ch]
        if not (arr.ndim == 4 and len(a_t) == 1 and len(a_c) == 1):
            raise Exception(f"{ID}: forma non riconosciuta {arr.shape}")
        spaziali = [i for i in range(4) if i not in (a_t[0], a_c[0])]
        return np.transpose(arr, (a_t[0], a_c[0], *spaziali))

    def chiave(ID):
        parti = ID.split("_")
        return parti[0] if gruppo == "evento" else parti[2]          # EMSR258_2_34TCL_x..._y... -> EMSR258 / 34TCL

    # ID con entrambe le modalità, per dataset
    IDX = {mod: (indice(normal_path, mod), indice(anom_path, mod)) for mod in MOD}
    ids_N = sorted(set.intersection(*(set(i[0]) for i in IDX.values())))
    ids_A = sorted(set.intersection(*(set(i[1]) for i in IDX.values())))
    print(f"OK -> normali {len(ids_N)} | anomale {len(ids_A)} (con SAR e OPT)", flush=True)

    gN, gA = {}, {}
    for ID in ids_N: gN.setdefault(chiave(ID), []).append(ID)
    for ID in ids_A: gA.setdefault(chiave(ID), []).append(ID)
    gruppi = sorted(g for g in set(gN) & set(gA) if len(gN[g]) >= min_per_gruppo and len(gA[g]) >= min_per_gruppo)
    print(f"OK -> {gruppo}: normali {len(gN)} | anomale {len(gA)} | in comune utilizzabili {len(gruppi)}", "\n", flush=True)
    if len(gruppi) < 3:
        raise Exception("meno di 3 gruppi utilizzabili: abbassa min_per_gruppo o cambia gruppo")

    # statistiche per serie (non abbinate), solo per i gruppi in comune
    random.seed(seed)
    righe = []
    for g in gruppi:
        for ds, lista, radice_idx in (("N", gN[g], 0), ("A", gA[g], 1)):
            for ID in random.sample(lista, min(n_per_gruppo, len(lista))):
                for mod, nomi in MOD.items():
                    x = leggi(IDX[mod][radice_idx][ID], ID, len(nomi))
                    for t in ist:
                        for c, nome in enumerate(nomi):
                            v = x[t, c][np.isfinite(x[t, c])]
                            if not v.size:
                                continue
                            p10, p50, p90 = np.percentile(v, [10, 50, 90])
                            righe.append({"gruppo": g, "dataset": ds, "ID": ID, "mod": mod, "istante": t, "canale": nome,
                                          "mediana": p50, "contrasto": p90 - p10, "std": v.std()})
        print(f"  {g}: {min(n_per_gruppo, len(gN[g]))} normali, {min(n_per_gruppo, len(gA[g]))} anomale", flush=True)
    df = pd.DataFrame(righe)

    # differenza per gruppo: media anomale - media normali, in unità della std tra serie normali del gruppo
    chiavi = ["mod", "istante", "canale", "gruppo"]
    medie = df.groupby(chiavi + ["dataset"])[["mediana", "contrasto", "std"]].mean().unstack("dataset")
    sd_N = df[df.dataset == "N"].groupby(chiavi)[["mediana", "contrasto"]].std()
    per_gruppo = pd.DataFrame({
        "d_mediana": (medie[("mediana", "A")] - medie[("mediana", "N")]) / sd_N["mediana"],
        "d_contrasto": (medie[("contrasto", "A")] - medie[("contrasto", "N")]) / sd_N["contrasto"],
        "rapporto_std": medie[("std", "A")] / medie[("std", "N")],
    })

    # riepilogo sui gruppi: un gruppo = un voto
    def riassumi(s):
        s = s.dropna()
        se = s.std(ddof=1) / np.sqrt(len(s))
        return pd.Series({"gruppi": len(s), "mediana_gruppi": s.median(), "media": s.mean(),
                          "ic95_basso": s.mean() - 1.96 * se, "ic95_alto": s.mean() + 1.96 * se,
                          "coerenza_segno": float((np.sign(s) == np.sign(s.median())).mean())})
    rie = per_gruppo.groupby(["mod", "istante", "canale"]).agg(
        {c: riassumi for c in per_gruppo.columns}).stack(0) if False else pd.concat(
        {c: per_gruppo[c].groupby(["mod", "istante", "canale"]).apply(riassumi).unstack() for c in per_gruppo.columns},
        names=["misura"])

    pd.set_option("display.width", 220)
    print("===== RIEPILOGO SUI GRUPPI =====\n", rie.round(3).to_string(), flush=True)

    out_root = f"/data/confronto_gruppi_{job_name}"
    shutil.rmtree(out_root, ignore_errors=True)
    os.makedirs(out_root)
    df.to_csv(os.path.join(out_root, "per_serie.csv"), index=False)
    per_gruppo.to_csv(os.path.join(out_root, "per_gruppo.csv"))
    rie.to_csv(os.path.join(out_root, "riepilogo.csv"))
    with open(os.path.join(out_root, "parametri.json"), "w") as f:
        json.dump({"job_name": job_name, "gruppo": gruppo, "gruppi": gruppi, "istanti": ist,
                   "n_per_gruppo": n_per_gruppo, "seed": seed}, f, indent=2)
    shutil.make_archive(out_root, "zip", out_root)
    project_work.log_artifact(name=f"confronto_gruppi_{job_name}", source=f"{out_root}.zip", kind="artifact")
    return "TERMINATO -> confronto per gruppo"


@handler()
def verifica_csv_anomalie(
    dataset_anomalies: str = "Floods_Anomalies_v3_crop_norm",
    csv_artifact: str = "anomaly_ds_v2_bilanciato_cap80",    # nome dell'artifact del csv su DigitalHub
    n_maschere: int = 200,                                    # serie su cui ricalcolare la % allagata
    seed: int = 0,
):
    project_data = dh.get_project("datasets")

    # ---------- csv ----------
    p = project_data.get_artifact(csv_artifact).download(f"/data/{csv_artifact}.csv", overwrite=True)
    df = pd.read_csv(p)
    if not "Nome_Serie" in df.columns:
        raise Exception(f"colonna Nome_Serie assente, colonne: {list(df.columns)}")
    if not df["Nome_Serie"].is_unique:
        raise Exception(f"{df['Nome_Serie'].duplicated().sum()} Nome_Serie duplicati nel csv")
    ids_csv = set(df["Nome_Serie"].astype(str))
    print(f"csv: {len(ids_csv)} serie", flush=True)

    # ---------- dataset: ID per cartella ----------
    anom_path = project_data.get_artifact(dataset_anomalies).download(f"/data/{dataset_anomalies}")
    ids_ds, zip_mask = {}, {}
    for cartella in ("SAR", "OPT", "MASK"):
        ids = set()
        for part_path in sorted(glob(os.path.join(anom_path, cartella, "part*.zip"))):
            with zipfile.ZipFile(part_path, "r") as z:
                for n in z.namelist():
                    if n.endswith(".npy"):
                        ids.add(n[:-4])
                        if cartella == "MASK":
                            zip_mask[n[:-4]] = part_path
        ids_ds[cartella] = ids
        print(f"{cartella}: {len(ids)} serie", flush=True)

    # ---------- confronto ID ----------
    righe = []
    for cartella, ids in ids_ds.items():
        solo_csv, solo_ds = sorted(ids_csv - ids), sorted(ids - ids_csv)
        righe.append({"cartella": cartella, "in comune": len(ids_csv & ids),
                      "solo nel csv": len(solo_csv), "solo nel dataset": len(solo_ds),
                      "esempi solo csv": solo_csv[:3], "esempi solo dataset": solo_ds[:3]})
    print(pd.DataFrame(righe).set_index("cartella").to_string(), "\n", flush=True)

    # ---------- % allagata: csv contro maschere del dataset ----------
    if "flood_mask" in df.columns:
        comuni = sorted(ids_csv & set(zip_mask))
        random.seed(seed)
        campione = random.sample(comuni, min(n_maschere, len(comuni)))
        atteso = df.set_index("Nome_Serie")["flood_mask"]
        diff = []
        for ID in campione:
            with zipfile.ZipFile(zip_mask[ID], "r") as z:
                mask = np.load(io.BytesIO(z.read(f"{ID}.npy")))
            diff.append(int((mask == 2).sum()) - int(atteso[ID]))
        diff = np.array(diff)
        print(f"flood_mask (pixel classe 2): {len(diff)} serie controllate | uguali {int((diff == 0).sum())} "
              f"| differenza max {int(np.abs(diff).max())} pixel", flush=True)

    tutto_ok = all(r["solo nel csv"] == 0 and r["solo nel dataset"] == 0 for r in righe)
    print("ESITO:", "il csv corrisponde al dataset" if tutto_ok else "il csv NON corrisponde al dataset", flush=True)
    return "TERMINATO -> verifica csv"



# Costruisce la cache crop_norm delle anomale scaricate da GEE (stessa pipeline delle normali),
# con la stessa struttura di crop_norm_artifact: SAR/, OPT/, OPT_RGB/, MASK/ in partNN.zip.
#
# Riusa SENZA modifiche, dallo stesso file o importate: _write_cache_parts, _center_crop, _pad_to,
# _percentile_normalize, _true_color_rgb.
#
# Input atteso: due artifact separati (caricati uno alla volta dal notebook, per lo spazio del workspace)
#   gee_sar_artifact -> contiene SAR.zip con {ID}_SAR_t1.zip ... {ID}_SAR_t4.zip (ognuno con un tif, bande VV, VH)
#   gee_opt_artifact -> contiene OPT.zip con {ID}_OPT_t1.zip ... {ID}_OPT_t4.zip (ognuno con un tif, bande B2..B12)
# L'output è comunque UN solo artifact con SAR/, OPT/, OPT_RGB/, MASK/ come per gli altri dataset.

import io
import os
import re
import shutil
import zipfile
import traceback

import numpy as np
import rasterio
from rasterio.io import MemoryFile
import digitalhub as dh


NODATA_GEE = -9999


def _indice_istanti(zip_esterno, modalita):
    """{ID: {istante: nome del zip interno}} leggendo solo i nomi dei file."""
    pattern = re.compile(r"^(.+)_" + modalita + r"_t([1-4])\.zip$")
    indice = {}
    for nome in zip_esterno.namelist():
        m = pattern.match(os.path.basename(nome))      # funziona anche se nello zip c'è una cartella (es. "SAR/...")
        if m:
            indice.setdefault(m.group(1), {})[int(m.group(2))] = nome
    return indice


def _leggi_tif_annidato(zip_esterno, nome_zip_interno):
    """Legge il tif dentro uno zip a sua volta dentro lo zip esterno, senza scrivere su disco.
    Ritorna (n_bande, H, W) float32 con NaN al posto del nodata GEE."""
    with zipfile.ZipFile(io.BytesIO(zip_esterno.read(nome_zip_interno))) as z_in:
        tif = [n for n in z_in.namelist() if n.endswith(".tif")]
        if not len(tif) == 1:
            raise ValueError(f"{nome_zip_interno}: attesi 1 tif, trovati {len(tif)}")
        with MemoryFile(z_in.read(tif[0])) as mem, mem.open() as src:
            arr = src.read().astype(np.float32)
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
    arr[arr <= NODATA_GEE + 1] = np.nan                         # -9999 dell'unmask GEE
    return arr


def _serie_da_zip(zip_esterno, istanti, n_bande_attese):
    """Impila i 4 istanti in (n_canali, 4, H, W). Gli istanti possono avere H, W diversi di 1 pixel
    (export GEE): si riportano tutti alla forma più piccola prima del ritaglio centrato."""
    if not sorted(istanti) == [1, 2, 3, 4]:
        raise ValueError(f"istanti presenti {sorted(istanti)}, attesi 1-4")
    imgs = [_leggi_tif_annidato(zip_esterno, istanti[t]) for t in (1, 2, 3, 4)]
    for t, im in enumerate(imgs, 1):
        if not im.shape[0] == n_bande_attese:
            raise ValueError(f"istante t{t}: {im.shape[0]} bande, attese {n_bande_attese}")
    h = min(im.shape[1] for im in imgs)
    w = min(im.shape[2] for im in imgs)

    def _ritaglia(im):                                          # ritaglio centrato a (h, w), stesso criterio di _center_crop
        y0, x0 = (im.shape[1] - h) // 2, (im.shape[2] - w) // 2
        return im[:, y0:y0 + h, x0:x0 + w]

    return np.stack([_ritaglia(im) for im in imgs], axis=1)     # (canali, tempo, H, W)


def _scarica_zip_unico(project_data, nome_artifact, nome_zip):
    """Scarica un artifact e restituisce il percorso dello zip `nome_zip` che contiene (cercato anche nelle sottocartelle)."""
    print(f"Download: {nome_artifact}", flush=True)
    percorso = project_data.get_artifact(nome_artifact).download(f"/data/{nome_artifact}", overwrite=True)
    if os.path.isfile(percorso) and os.path.basename(percorso) == nome_zip:
        return percorso
    trovati = [os.path.join(r, f) for r, _, fs in os.walk(percorso) for f in fs if f == nome_zip]
    if not len(trovati) == 1:
        raise FileNotFoundError(f"in {nome_artifact} attesi 1 file {nome_zip}, trovati {len(trovati)}: {trovati}")
    return trovati[0]


@handler()
def crop_norm_gee_artifact(
    gee_sar_artifact: str = "Floods_Anomalies_GEE_raw_SAR",    # artifact con SAR.zip
    gee_opt_artifact: str = "Floods_Anomalies_GEE_raw_OPT",    # artifact con OPT.zip
    mask_artifact: str = "Floods_Anomalies_v3_crop_norm",       # cache già esistente da cui copiare MASK/
    output_name: str = "Floods_Anomalies_GEE_crop_norm",
    max_part_gb: float = 15.0,
    max_series: int = 0,                                        # 0 = tutte; N > 0 = solo le prime N (prova veloce)
    rgb_gain: float = 2.5,
    rgb_gamma: float = 2.2,
    include_mask: bool = True,
    patch_size: int = 256,
    invalid_as_zero: bool = False,                              # stesso significato di crop_norm_artifact
):
    """
    Artifact unico con le stesse cartelle di crop_norm_artifact:
      SAR/      (2, 4, H, W)  float32 [0,1], percentili 2-98 sulla serie
      OPT/      (10, 4, H, W) float32 [0,1], percentili 2-98 sulla serie
      OPT_RGB/  (3, 4, H, W)  float32 [0,1], true color per la visualizzazione
      MASK/     (H, W)        uint8, copiata da mask_artifact (solo con include_mask=True)
    """
    project_data = dh.get_project("datasets")
    max_part_bytes = int(max_part_gb * 1024 ** 3)
    opt_bands_project = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    rgb_idx = [opt_bands_project.index(b) for b in ("B4", "B3", "B2")]

    local_root = "/data/floods_anomalies_gee_cache_upload"
    shutil.rmtree(local_root, ignore_errors=True)
    os.makedirs(local_root, exist_ok=True)
    cache_dirs = {"SAR": "/data/cache_gee_SAR", "OPT": "/data/cache_gee_OPT", "OPT_RGB": "/data/cache_gee_OPT_RGB"}
    if include_mask:
        cache_dirs["MASK"] = "/data/cache_gee_MASK"
    for d in cache_dirs.values():
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    n_ok, n_failed, n_with_flood, n_no_mask = 0, 0, 0, 0
    try:
        # ---------- download dei due artifact grezzi ----------
        sar_zip_path = _scarica_zip_unico(project_data, gee_sar_artifact, "SAR.zip")
        opt_zip_path = _scarica_zip_unico(project_data, gee_opt_artifact, "OPT.zip")
        print(f"OK -> SAR.zip {os.path.getsize(sar_zip_path) / 1e9:.2f} GB | OPT.zip {os.path.getsize(opt_zip_path) / 1e9:.2f} GB", flush=True)

        maschere = {}
        if include_mask:
            print(f"Download maschere: {mask_artifact}", flush=True)
            mask_path = project_data.get_artifact(mask_artifact).download(f"/data/{mask_artifact}")
            for part in sorted(os.listdir(os.path.join(mask_path, "MASK"))):
                if part.endswith(".zip"):
                    with zipfile.ZipFile(os.path.join(mask_path, "MASK", part)) as z:
                        for n in z.namelist():
                            if n.endswith(".npy"):
                                maschere[n[:-4]] = (os.path.join(mask_path, "MASK", part), n)
            print(f"OK -> {len(maschere)} maschere disponibili", flush=True)

        with zipfile.ZipFile(sar_zip_path) as z_sar, zipfile.ZipFile(opt_zip_path) as z_opt:
            idx_sar, idx_opt = _indice_istanti(z_sar, "SAR"), _indice_istanti(z_opt, "OPT")
            ids = sorted(set(idx_sar) & set(idx_opt))
            print(f"OK -> SAR {len(idx_sar)} serie | OPT {len(idx_opt)} serie | in comune {len(ids)}", flush=True)
            if max_series > 0:
                ids = ids[:max_series]

            for ID in ids:
                try:
                    if include_mask and ID not in maschere:
                        n_no_mask += 1
                        raise ValueError(f"maschera assente in {mask_artifact}")

                    raw_sar = _serie_da_zip(z_sar, idx_sar[ID], 2)       # (2, 4, H, W) dB, NaN = nodata
                    raw_opt = _serie_da_zip(z_opt, idx_opt[ID], 10)      # (10, 4, H, W) DN, NaN = nodata
                    raw_hw = raw_opt.shape[2:]

                    # stesso ordine di crop_norm_artifact: ritaglio -> percentili sul ritaglio -> normalizzo -> padding
                    raw_sar = _center_crop(raw_sar, patch_size)
                    raw_opt = _center_crop(raw_opt, patch_size)
                    invalid_sar = 100.0 * float(np.isnan(raw_sar).mean())
                    invalid_opt = 100.0 * float(np.isnan(raw_opt).mean())

                    im_sar = _pad_to(_percentile_normalize(raw_sar, invalid_as_zero), patch_size)
                    im_opt = _pad_to(_percentile_normalize(raw_opt, invalid_as_zero), patch_size)
                    im_rgb, rgb_stats = _true_color_rgb(raw_opt, rgb_idx, gain=rgb_gain, gamma=rgb_gamma)
                    im_rgb = _pad_to(im_rgb, patch_size)

                    if include_mask:
                        part_path, nome = maschere[ID]
                        with zipfile.ZipFile(part_path) as z:
                            mask = np.load(io.BytesIO(z.read(nome)))

                    np.save(os.path.join(cache_dirs["SAR"], f"{ID}.npy"), im_sar)
                    np.save(os.path.join(cache_dirs["OPT"], f"{ID}.npy"), im_opt)
                    np.save(os.path.join(cache_dirs["OPT_RGB"], f"{ID}.npy"), im_rgb)
                    if include_mask:
                        np.save(os.path.join(cache_dirs["MASK"], f"{ID}.npy"), mask)
                        if (mask == 2).any():
                            n_with_flood += 1

                    n_ok += 1
                    if n_ok <= 3 or n_ok % 500 == 0:
                        print(f"  [{n_ok}] {ID} | immagine {tuple(raw_hw)} -> {im_opt.shape[2:]} | pixel non validi: "
                              f"SAR {invalid_sar:.2f}%, OPT {invalid_opt:.2f}% | OPT_RGB {rgb_stats}", flush=True)
                except Exception as e:
                    n_failed += 1
                    print(f"EXC -> serie {ID}: {e}", flush=True)

        print(f"OK -> {n_ok} serie processate, {n_failed} fallite"
              + (f" ({n_no_mask} senza maschera)" if include_mask else ""), flush=True)
        if n_ok == 0:
            return "TERMINATO -> nessuna serie processata, controlla i log EXC sopra"

        for label in cache_dirs:
            _write_cache_parts(cache_dirs[label], local_root, label, max_part_bytes)

        print("Upload dell'intera cartella come artifact unico...", flush=True)
        project_data.log_artifact(name=output_name, kind='artifact', source=local_root)
        print(f"OK -> artifact unico caricato ({output_name})", flush=True)
        shutil.rmtree(local_root, ignore_errors=True)

    except Exception as e:
        print(f"EXC -> costruzione cache fallita: {e}", flush=True)
        print(traceback.format_exc(), flush=True)
        raise

    folders = ", ".join(f"{k}/" for k in cache_dirs)
    flood_info = f"{n_with_flood} con flood, " if include_mask else ""
    return f"TERMINATO -> {n_ok} serie in '{output_name}' ({folders}), {flood_info}{n_failed} fallite"



def _leggi_tif_come_normali(zip_esterno, nome_zip_interno):
    """Come read_tiff_from_zip delle normali: valori del tif così come sono (il -9999 del nodata GEE resta -9999),
    solo i NaN diventano 0. (n_bande, H, W) float32"""
    with zipfile.ZipFile(io.BytesIO(zip_esterno.read(nome_zip_interno))) as z_in:
        tif = [n for n in z_in.namelist() if n.endswith(".tif")]
        if not len(tif) == 1:
            raise ValueError(f"{nome_zip_interno}: attesi 1 tif, trovati {len(tif)}")
        with MemoryFile(z_in.read(tif[0])) as mem, mem.open() as src:
            img = src.read()
    return np.nan_to_num(img, nan=0.0).astype(np.float32)


def _processa_come_normali(serie_temporale, patch_size, n_channels):
    """Copia di Singlemodal_Loader._load_and_process delle normali, dalla lista dei 4 istanti già letti in poi:
    ritaglio con la posizione calcolata sull'istante 1, percentili 2-98 con np.percentile su tutta la serie
    (nodata compreso), clip [0,1], padding. Ritorna (im, p_low, p_high)"""
    n_images = len(serie_temporale)
    c_tot, h_tot, w_tot = serie_temporale[0].shape
    start_y = max(0, (h_tot - patch_size) // 2)
    start_x = max(0, (w_tot - patch_size) // 2)
    pad_y = max(0, patch_size - h_tot)
    pad_x = max(0, patch_size - w_tot)

    cropped = []
    for t in range(n_images):
        img = serie_temporale[t]
        img_channels = min(n_channels, img.shape[0])
        cropped.append(img[:img_channels, start_y:start_y + patch_size, start_x:start_x + patch_size])

    serie_to_array = np.stack(cropped, axis=1)
    p_low = np.percentile(serie_to_array, 2)
    p_high = np.percentile(serie_to_array, 98)
    scale = p_high - p_low if (p_high - p_low) > 1e-6 else 1.0

    im = np.zeros((n_channels, n_images, patch_size, patch_size), dtype=np.float32)
    for t in range(n_images):
        img_norm = (cropped[t] - p_low) / scale
        img_norm = np.clip(img_norm, 0.0, 1.0)
        img_channels = cropped[t].shape[0]
        if pad_y > 0 or pad_x > 0:
            img_norm = np.pad(img_norm, ((0, 0), (0, pad_y), (0, pad_x)), mode='constant', constant_values=0.0)
        im[:img_channels, t, :, :] = img_norm
    return im, float(p_low), float(p_high)


@handler()
def crop_norm_gee_come_normali(
    gee_sar_artifact: str = "Floods_Anomalies_GEE_raw_SAR",
    gee_opt_artifact: str = "Floods_Anomalies_GEE_raw_OPT",
    mask_artifact: str = "Floods_Anomalies_v3_crop_norm",
    output_name: str = "Floods_Anomalies_v6_crop_norm",
    max_part_gb: float = 15.0,
    max_series: int = 0,
    rgb_gain: float = 2.5,
    rgb_gamma: float = 2.2,
    include_mask: bool = True,
    patch_size: int = 256,
):
    """
    Come crop_norm_gee_artifact, ma SAR/ e OPT/ sono lavorati ESATTAMENTE come le normali
    (read_tiff_from_zip + Singlemodal_Loader._load_and_process): stesso trattamento del nodata,
    stesso ritaglio, stessi percentili. OPT_RGB e MASK restano come in crop_norm_gee_artifact.
    Nel log: quante serie hanno p2 sul nodata (p_low <= -9998), cioè quante finirebbero "schiacciate".
    """
    project_data = dh.get_project("datasets")
    max_part_bytes = int(max_part_gb * 1024 ** 3)
    opt_bands_project = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
    rgb_idx = [opt_bands_project.index(b) for b in ("B4", "B3", "B2")]

    local_root = "/data/floods_anomalies_gee_cn_upload"
    shutil.rmtree(local_root, ignore_errors=True)
    os.makedirs(local_root, exist_ok=True)
    cache_dirs = {"SAR": "/data/cache_gcn_SAR", "OPT": "/data/cache_gcn_OPT", "OPT_RGB": "/data/cache_gcn_OPT_RGB"}
    if include_mask:
        cache_dirs["MASK"] = "/data/cache_gcn_MASK"
    for d in cache_dirs.values():
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    n_ok, n_failed, n_no_mask = 0, 0, 0
    schiacciate = {"SAR": [], "OPT": []}                        # ID con p_low sul nodata
    try:
        sar_zip_path = _scarica_zip_unico(project_data, gee_sar_artifact, "SAR.zip")
        opt_zip_path = _scarica_zip_unico(project_data, gee_opt_artifact, "OPT.zip")

        maschere = {}
        if include_mask:
            mask_path = project_data.get_artifact(mask_artifact).download(f"/data/{mask_artifact}")
            for part in sorted(os.listdir(os.path.join(mask_path, "MASK"))):
                if part.endswith(".zip"):
                    with zipfile.ZipFile(os.path.join(mask_path, "MASK", part)) as z:
                        for n in z.namelist():
                            if n.endswith(".npy"):
                                maschere[n[:-4]] = (os.path.join(mask_path, "MASK", part), n)
            print(f"OK -> {len(maschere)} maschere disponibili", flush=True)

        with zipfile.ZipFile(sar_zip_path) as z_sar, zipfile.ZipFile(opt_zip_path) as z_opt:
            idx_sar, idx_opt = _indice_istanti(z_sar, "SAR"), _indice_istanti(z_opt, "OPT")
            ids = sorted(set(idx_sar) & set(idx_opt))
            print(f"OK -> SAR {len(idx_sar)} serie | OPT {len(idx_opt)} serie | in comune {len(ids)}", flush=True)
            if max_series > 0:
                ids = ids[:max_series]

            for ID in ids:
                try:
                    if include_mask and ID not in maschere:
                        n_no_mask += 1
                        raise ValueError(f"maschera assente in {mask_artifact}")
                    if not sorted(idx_sar[ID]) == [1, 2, 3, 4] or not sorted(idx_opt[ID]) == [1, 2, 3, 4]:
                        raise ValueError("istanti mancanti")

                    # SAR e OPT esattamente come le normali
                    serie = {}
                    for mod, idx_mod, z, n_ch in (("SAR", idx_sar, z_sar, 2), ("OPT", idx_opt, z_opt, 10)):
                        istanti = [_leggi_tif_come_normali(z, idx_mod[ID][t]) for t in (1, 2, 3, 4)]
                        for t, im_t in enumerate(istanti, 1):
                            if not im_t.shape[0] >= n_ch:
                                raise ValueError(f"{mod} istante t{t}: {im_t.shape[0]} bande, attese almeno {n_ch}")
                        im, p_low, p_high = _processa_come_normali(istanti, patch_size, n_ch)
                        if p_low <= NODATA_GEE + 1:
                            schiacciate[mod].append(ID)
                        serie[mod] = im

                    # OPT_RGB solo per la visualizzazione, come in crop_norm_gee_artifact (nodata = NaN)
                    raw_opt = _center_crop(_serie_da_zip(z_opt, idx_opt[ID], 10), patch_size)
                    im_rgb, _ = _true_color_rgb(raw_opt, rgb_idx, gain=rgb_gain, gamma=rgb_gamma)
                    im_rgb = _pad_to(im_rgb, patch_size)

                    if include_mask:
                        part_path, nome = maschere[ID]
                        with zipfile.ZipFile(part_path) as z:
                            mask = np.load(io.BytesIO(z.read(nome)))

                    np.save(os.path.join(cache_dirs["SAR"], f"{ID}.npy"), serie["SAR"])
                    np.save(os.path.join(cache_dirs["OPT"], f"{ID}.npy"), serie["OPT"])
                    np.save(os.path.join(cache_dirs["OPT_RGB"], f"{ID}.npy"), im_rgb)
                    if include_mask:
                        np.save(os.path.join(cache_dirs["MASK"], f"{ID}.npy"), mask)
                    n_ok += 1
                    if n_ok <= 3 or n_ok % 500 == 0:
                        print(f"  [{n_ok}] {ID} ok", flush=True)
                except Exception as e:
                    n_failed += 1
                    print(f"EXC -> serie {ID}: {e}", flush=True)

        print(f"OK -> {n_ok} serie processate, {n_failed} fallite"
              + (f" ({n_no_mask} senza maschera)" if include_mask else ""), flush=True)
        for mod, lista_id in schiacciate.items():
            print(f"{mod}: {len(lista_id)} serie su {n_ok} ({100 * len(lista_id) / max(n_ok, 1):.2f}%) con p2 sul nodata "
                  f"(valori veri schiacciati verso 1), es. {lista_id[:5]}", flush=True)
        if n_ok == 0:
            return "TERMINATO -> nessuna serie processata, controlla i log EXC sopra"

        for label in cache_dirs:
            _write_cache_parts(cache_dirs[label], local_root, label, max_part_bytes)
        project_data.log_artifact(name=output_name, kind='artifact', source=local_root)
        print(f"OK -> artifact unico caricato ({output_name})", flush=True)
        shutil.rmtree(local_root, ignore_errors=True)

    except Exception as e:
        print(f"EXC -> costruzione cache fallita: {e}", flush=True)
        print(traceback.format_exc(), flush=True)
        raise

    return (f"TERMINATO -> {n_ok} serie in '{output_name}', {n_failed} fallite | "
            f"p2 sul nodata: SAR {len(schiacciate['SAR'])}, OPT {len(schiacciate['OPT'])}")