# Riscarica da GEE le serie ANOMALE (ImpactMesh) con la STESSA pipeline usata per le normali:
# stessa collezione (COPERNICUS/S1_GRD, sigma0 in dB), stesse bande, stessa bbox (buffer 1280 m sul
# centro ottico), stessa proiezione/scala di export (EPSG:3857, 10 m), stesso unmask(-9999).
#
# Differenza rispetto alle normali: le date NON si cercano anni prima. Per ogni istante si cerca la
# STESSA acquisizione usata da ImpactMesh (timestamp in Data_i_org_SAR, finestra di pochi minuti),
# così l'istante dell'alluvione resta quello a cui si riferisce la maschera.
#
# FASE 1: ricerca degli ID GEE  -> complete_anomalie.csv / incomplete_anomalie.csv
# FASE 2: download dei GeoTIFF  -> data/dataset_anomalie/SAR (e OPT se SCARICA_OTTICO = True)
#
# INPUT:
#   csv/anomaly_ds_v2_bilanciato_cap80.csv

import ee
import pandas as pd
import os
import requests
import zipfile
import io
import time
from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

# percorsi
script_dir = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(script_dir)

# --- COSTANTI (identiche agli script delle normali) ---
TARGET_SCALE = 10
RAGGIO_METRI = 1280
PIXEL_PERCENT = 5             # % max pixel nodata nella bbox
CLOUDY_PERCENTAGE = 25        # usato solo per l'ottico

# --- COSTANTI NUOVE ---
FINESTRA_MINUTI = 3           # tolleranza attorno al timestamp ImpactMesh per trovare la stessa acquisizione
SCARICA_OTTICO = False        # l'ottico ImpactMesh è risultato coerente con le normali: di default solo SAR
MAX_WORKERS_RICERCA = 10
MAX_WORKERS_DOWNLOAD = 4
FASE_RICERCA = True
FASE_DOWNLOAD = True

# righe da elaborare (None = tutte)
RIGA_INIZIO = 1
RIGA_FINE = 20

INPUT_CSV = os.path.join(PROJECT_ROOT, "csv", "anomaly_ds_v2_bilanciato_cap80.csv")
CSV_COMPLETE = os.path.join(PROJECT_ROOT, "csv", "complete_anomalie.csv")
CSV_INCOMPLETE = os.path.join(PROJECT_ROOT, "csv", "incomplete_anomalie.csv")
S1_FOLDER = os.path.join(PROJECT_ROOT, "data", "dataset_anomalie", "SAR")
S2_FOLDER = os.path.join(PROJECT_ROOT, "data", "dataset_anomalie", "OPT")
os.makedirs(S1_FOLDER, exist_ok=True)
os.makedirs(S2_FOLDER, exist_ok=True)

try:
    ee.Initialize(project='impactmeshprova-498219')
    print("🟢 Connessione a GEE riuscita!\n")
except Exception as e:
    print(f"❌ ERRORE: impossibile autenticarsi a GEE: {e}")
    exit()


# ======================================================================
# FASE 1: ricerca della stessa acquisizione su GEE
# ======================================================================

def leggi_timestamp(valore):
    """'2016-08-15T19:32:02.808085Z' -> datetime UTC"""
    s = str(valore).strip()
    if not s or s.lower() == "nan":
        raise ValueError("timestamp mancante")
    s = s.replace("Z", "+00:00")
    t = datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def centro_e_bbox(riga):
    # stessa logica delle normali: centro ottico prioritario, fallback SAR
    if not pd.isna(riga.get('Lat_Centro_OPT')) and str(riga.get('Lat_Centro_OPT')).lower() != 'nan':
        lat, lon = float(riga['Lat_Centro_OPT']), float(riga['Lon_Centro_OPT'])
    else:
        lat, lon = float(riga['Lat_Centro_SAR']), float(riga['Lon_Centro_SAR'])
    punto = ee.Geometry.Point([lon, lat])
    return punto, punto.buffer(RAGGIO_METRI).bounds()


def cerca_scena(collezione, punto, bbox, t, fn_qualita, filtri_extra=None):
    """Immagine della collezione più vicina al timestamp t (entro FINESTRA_MINUTI) con nodata < soglia.
    Restituisce un dict con id, tempo, orbita, nodata (una sola chiamata getInfo)."""
    t0 = (t - timedelta(minutes=FINESTRA_MINUTI)).strftime('%Y-%m-%dT%H:%M:%S')
    t1 = (t + timedelta(minutes=FINESTRA_MINUTI)).strftime('%Y-%m-%dT%H:%M:%S')
    col = ee.ImageCollection(collezione).filterBounds(punto).filterDate(t0, t1)
    for f in (filtri_extra or []):
        col = col.filter(f)
    t_ms = int(t.timestamp() * 1000)
    col = (col.map(fn_qualita)
              .map(lambda img: img.set('dt_ms', ee.Number(img.get('system:time_start')).subtract(t_ms).abs()))
              .filter(ee.Filter.lt('nan_percent', PIXEL_PERCENT))
              .sort('dt_ms'))
    info = ee.Dictionary({
        'n': col.size(),
        'id': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('system:id'), None),
        'time_start': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('system:time_start'), None),
        'pass': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('orbitProperties_pass'), None),
        'rel_orbit': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('relativeOrbitNumber_start'), None),
        'nan_percent': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('nan_percent'), None),
        'cloud_percent': ee.Algorithms.If(col.size().gt(0), ee.Image(col.first()).get('roi_cloud_percent'), None),
    }).getInfo()
    return info if info.get('n', 0) > 0 else None


def processa_ricerca(riga):
    nome_serie = riga['Nome_Serie']
    try:
        punto, bbox = centro_e_bbox(riga)
    except (ValueError, TypeError):
        return ('incomplete', riga, "coordinate mancanti o malformate")

    # stesse funzioni di qualità degli script delle normali
    def calcola_nan_sar(img):
        img_globale = img.select(0).unmask(-9999, False).clip(bbox)
        stats = img_globale.gt(-9999).reduceRegion(reducer=ee.Reducer.mean(), geometry=bbox, scale=100, maxPixels=1e9)
        valid_pct = ee.Number(stats.get(img.select(0).bandNames().get(0))).multiply(100)
        return img.set('nan_percent', ee.Number(100).subtract(valid_pct))

    def analizza_pixel_ottici(img):
        img_globale = img.select('B4').unmask(-9999, False).clip(bbox)
        mask_validi = img_globale.neq(-9999).And(img_globale.gt(0))
        stats_nodata = mask_validi.reduceRegion(reducer=ee.Reducer.mean(), geometry=bbox, scale=10, maxPixels=1e9)
        nan_pct = ee.Number(100).subtract(ee.Number(stats_nodata.get('B4')).multiply(100))
        scl = img.select('SCL').unmask(-9999, False).clip(bbox)
        nuvole = scl.eq(8).Or(scl.eq(9)).Or(scl.eq(10))
        stats_nuvole = nuvole.reduceRegion(reducer=ee.Reducer.mean(), geometry=bbox, scale=20, maxPixels=1e9)
        return img.set('nan_percent', nan_pct).set('roi_cloud_percent', ee.Number(stats_nuvole.get('SCL')).multiply(100))

    nuova = dict(riga)
    try:
        for i in range(1, 5):
            t = leggi_timestamp(riga[f'Data_{i}_org_SAR'])
            s1 = cerca_scena('COPERNICUS/S1_GRD', punto, bbox, t, calcola_nan_sar, [
                ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'),
                ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'),
                ee.Filter.eq('instrumentMode', 'IW'),
            ])
            if s1 is None:
                return ('incomplete', riga, f"SAR t{i}: nessuna scena GRD entro {FINESTRA_MINUTI} min con nodata < {PIXEL_PERCENT}%")
            nuova[f'ID_{i}_SAR'] = s1['id']
            nuova[f'Data_{i}_SAR'] = datetime.fromtimestamp(s1['time_start'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
            nuova[f'Orbita_{i}_SAR'] = s1['pass']
            nuova[f'OrbitaRel_{i}_SAR'] = s1['rel_orbit']
            nuova[f'Nan_{i}_SAR'] = s1['nan_percent']
            nuova[f'DeltaSec_{i}_SAR'] = round(abs(s1['time_start'] / 1000 - t.timestamp()), 1)

            if SCARICA_OTTICO:
                t_opt = leggi_timestamp(riga[f'Data_{i}_org_OPT'])
                s2 = cerca_scena('COPERNICUS/S2_SR_HARMONIZED', punto, bbox, t_opt, analizza_pixel_ottici)
                if s2 is None:
                    return ('incomplete', riga, f"OPT t{i}: nessuna scena L2A entro {FINESTRA_MINUTI} min con nodata < {PIXEL_PERCENT}%")
                nuova[f'ID_{i}_OPT'] = s2['id']
                nuova[f'Data_{i}_OPT'] = datetime.fromtimestamp(s2['time_start'] / 1000, tz=timezone.utc).strftime('%Y-%m-%d')
                nuova[f'Cloud_{i}_OPT_gee'] = s2['cloud_percent']
    except Exception as e:
        return ('incomplete', riga, f"errore: {e}")

    nuova['Orbita_costante'] = len({nuova[f'Orbita_{i}_SAR'] for i in range(1, 5)}) == 1
    print(f"🟢 {nome_serie}: trovata")
    return ('complete', nuova, "OK")


# ======================================================================
# FASE 2: download (identico a quello delle normali)
# ======================================================================

def scarica_geotiff(immagine_ee, bbox_ee, nome_file_out, cartella_dest):
    percorso_finale_zip = os.path.join(cartella_dest, f"{nome_file_out}.zip")
    if os.path.exists(percorso_finale_zip) and os.path.getsize(percorso_finale_zip) > 0:
        return percorso_finale_zip
    try:
        url = immagine_ee.unmask(-9999, False).getDownloadURL({
            'scale': TARGET_SCALE,
            'crs': 'EPSG:3857',              # come per le normali
            'region': bbox_ee,
            'format': 'GEO_TIFF'
        })
        max_tentativi = 5
        for tentativo in range(max_tentativi):
            try:
                response = requests.get(url, timeout=120)
                if response.status_code == 200:
                    break
                elif response.status_code == 429:
                    attesa = 15 + tentativo * 5
                    print(f"🟡 429 {nome_file_out} ({tentativo + 1}/{max_tentativi}), attendo {attesa}s")
                    time.sleep(attesa)
                else:
                    print(f"🟡 Errore {response.status_code} | {nome_file_out} ({tentativo + 1}/{max_tentativi})")
                    time.sleep(5)
            except requests.exceptions.RequestException:
                print(f"Timeout rete per {nome_file_out} ({tentativo + 1}/{max_tentativi})")
                time.sleep(10)
        else:
            print(f"❌ Impossibile scaricare {nome_file_out} dopo {max_tentativi} tentativi.")
            return None

        file_bytes = io.BytesIO(response.content)
        successo = False
        with zipfile.ZipFile(percorso_finale_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z_out:
            if zipfile.is_zipfile(file_bytes):
                with zipfile.ZipFile(file_bytes) as z_in:
                    for file_name in z_in.namelist():
                        if file_name.endswith('.tif'):
                            z_out.writestr(f"{nome_file_out}.tif", z_in.read(file_name))
                            successo = True
                            break
            elif len(response.content) > 1000:
                z_out.writestr(f"{nome_file_out}.tif", response.content)
                successo = True
        if successo:
            return percorso_finale_zip
        if os.path.exists(percorso_finale_zip):
            os.remove(percorso_finale_zip)
        print(f"🔴 ELIMINATO: {nome_file_out}")
        return None
    except Exception as e:
        if os.path.exists(percorso_finale_zip):
            os.remove(percorso_finale_zip)
        print(f"🔴 {nome_file_out}: {e}")
        return None


def processa_download(riga):
    nome_serie = riga['Nome_Serie']
    _, bbox = centro_e_bbox(riga)
    ok = True
    for step in range(1, 5):
        img = ee.Image(str(riga[f'ID_{step}_SAR'])).select(['VV', 'VH'])
        ok &= scarica_geotiff(img, bbox, f"{nome_serie}_SAR_t{step}", S1_FOLDER) is not None
        if SCARICA_OTTICO:
            img = ee.Image(str(riga[f'ID_{step}_OPT'])).select(['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'])
            ok &= scarica_geotiff(img, bbox, f"{nome_serie}_OPT_t{step}", S2_FOLDER) is not None
    print(f"{'🟢' if ok else '🔴'} download {nome_serie}")
    return ok


if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        raise Exception(f"file input non trovato: {INPUT_CSV}")
    df = pd.read_csv(INPUT_CSV)
    if not df['Nome_Serie'].is_unique:
        raise Exception("Nome_Serie duplicati nel csv di input")
    if RIGA_INIZIO is not None and RIGA_FINE is not None:
        df = df.iloc[max(0, RIGA_INIZIO - 1):min(len(df), RIGA_FINE)]
    print(f"CSV input: {INPUT_CSV} | {len(df)} serie\n")

    # ---------- FASE 1 ----------
    if FASE_RICERCA:
        completi, incompleti = [], []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_RICERCA) as ex:
            futures = [ex.submit(processa_ricerca, r) for r in df.to_dict('records')]
            for fut in as_completed(futures):
                stato, riga, msg = fut.result()
                if stato == 'complete':
                    completi.append(riga)
                else:
                    riga = dict(riga); riga['Motivo_Scarto'] = msg
                    incompleti.append(riga)
                    print(f"🟡 {riga['Nome_Serie']}: {msg}")
        pd.DataFrame(completi).to_csv(CSV_COMPLETE, index=False)
        pd.DataFrame(incompleti).to_csv(CSV_INCOMPLETE, index=False)

        dc = pd.DataFrame(completi)
        print(f"\nRICERCA: {len(completi)} complete, {len(incompleti)} incomplete su {len(df)}")
        if len(dc):
            delta = dc[[f'DeltaSec_{i}_SAR' for i in range(1, 5)]].to_numpy().ravel()
            print(f"scarto dal timestamp ImpactMesh: mediana {pd.Series(delta).median():.1f}s | max {delta.max():.1f}s")
            print(f"serie con orbita costante sui 4 istanti: {int(dc['Orbita_costante'].sum())} su {len(dc)}")

    # ---------- FASE 2 ----------
    if FASE_DOWNLOAD:
        if not os.path.exists(CSV_COMPLETE):
            raise Exception(f"manca {CSV_COMPLETE}: esegui prima la fase di ricerca")
        dc = pd.read_csv(CSV_COMPLETE)
        print(f"\nDOWNLOAD: {len(dc)} serie")
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_DOWNLOAD) as ex:
            esiti = list(ex.map(processa_download, dc.to_dict('records')))
        print(f"\nFINITO: {sum(esiti)} serie scaricate su {len(dc)} | cartella {S1_FOLDER}")