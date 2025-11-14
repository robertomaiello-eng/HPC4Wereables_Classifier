# Inserico come input una cartella di file CVS per ogni atleta, che verranno unificati in un file unico,
# oppure direttamente un file JSON completo. Le singole osservazioni presenti nel file, verrano poi
# classificate mediante delle soglie empiricamente ottenute a seguito di un'opportuna fase di preprocessing.


import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json


# ===================== CONFIGURAZIONE DI BASE =====================

# I risultati verranno salvati direttamente in questo percorso.
OUTPUT_DIR = r"C:\Users\maiel\Downloads"


# Definizione dei cluster/thresholds per la classificazione
# Formato: ((Low_Basso, High_Basso), (Low_Medio, High_Medio), (Low_Alto, High_Alto))
CLASSIFICATION_THRESHOLDS = ((115, 134), (125, 151), (142, 169))

# Calcoli pre-vettoriali (eseguiti una sola volta per ottimizzare la classificazione)
CENTROIDS = np.array([(low + high) / 2 for (low, high) in CLASSIFICATION_THRESHOLDS], dtype=np.float32)
DIST_LIMITS = np.array([
    min(abs(c - low), abs(c - high)) * 1.5
    for c, (low, high) in zip(CENTROIDS, CLASSIFICATION_THRESHOLDS)
], dtype=np.float32)

CLASS_LABELS = ["Stress Basso", "Stress Medio", "Stress Alto", "Fuori range"]


def _vectorized_classify_hr(hr_means):
    """
    Funzione ausiliaria vettorizzata per applicare la logica di classificazione
    a un intero array di medie HR (hr_means).
    """
    
    # 1. Calcola la distanza di ogni media da ciascun centroide (Array N x 3)
    distances = np.abs(hr_means[:, np.newaxis] - CENTROIDS)
    
    # 2. Trova l'indice del centroide più vicino per ogni media (Array N)
    min_indices = np.argmin(distances, axis=1)
    
    # 3. Estrai la distanza dal centroide più vicino e il limite di distanza associato
    chosen_distances = distances[np.arange(len(hr_means)), min_indices]
    chosen_limits = DIST_LIMITS[min_indices]
    
    # 4. Inizializza l'array dei risultati con 'Fuori range'
    results = np.full(len(hr_means), CLASS_LABELS[-1], dtype=object)
    
    # 5. Condizioni per le classi valide (distanza <= limite)
    is_valid = chosen_distances <= chosen_limits
    
    # 6. Mappa gli indici validi alle classi corrette
    conditions = [
        (is_valid) & (min_indices == 0),
        (is_valid) & (min_indices == 1),
        (is_valid) & (min_indices == 2)
    ]
    choices = CLASS_LABELS[:3]
    
    # 7. Applica le scelte in modo vettorizzato
    results = np.select(conditions, choices, default=CLASS_LABELS[-1])
    
    return results


# ===================== UTILITY =====================

def load_and_transform_json(file_path):
    """Carica un file JSON, estrae i dati di HeartRate e li formatta in un DataFrame."""
    data = []
    try:
        # Legge il file riga per riga (ottimale per NDJSON e grandi file)
        with open(file_path, 'r') as f:
            for line in f:
                # Salta le righe non JSON o metadati
                if line.startswith('2025') or not line.strip():
                    continue

                try:
                    record = json.loads(line.strip())
                    
                    # Filtra solo i record di HeartRate
                    if record.get("measureType") == "HeartRate":
                        # Tenta di estrarre il valore HR, assumendo che sia il primo elemento di 'value'
                        hr_value = record.get("value")[0] if record.get("value") and isinstance(record["value"], list) else None
                        
                        if hr_value is not None:
                            # Usa solo i dati essenziali
                            data.append(hr_value) 
                            
                except (json.JSONDecodeError, IndexError, TypeError):
                    # Ignora record malformati o senza 'value'
                    continue

        if not data:
            return pd.DataFrame()

        # Crea un DataFrame con il tipo di dato float32 per ottimizzazione memoria
        df = pd.DataFrame(data, columns=['hr'], dtype=np.float32)
        return df

    except Exception as e:
        print(f"Errore generale leggendo {file_path}: {e}")
        return pd.DataFrame()


def load_and_merge_csv_from_folder(folder_path):
    """Carica tutti i CSV/JSON da una cartella e li unisce. (Nome funzione invariato)"""
    dfs = []
    file_count = 0
    
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        
        try:
            df = pd.DataFrame()
            if file.lower().endswith(".csv"):
                # Specifica dtype e usecols per ottimizzazione memoria e I/O
                df = pd.read_csv(file_path, dtype={'hr': np.float32}, usecols=['hr'])
            elif file.lower().endswith(".json"):
                df = load_and_transform_json(file_path) # Carica e trasforma i file JSON
            
            if not df.empty and "hr" in df.columns:
                dfs.append(df)
                file_count += 1
            elif not df.empty:
                 print(f"Attenzione: File {file} ignorato (colonna 'hr' mancante).")
            
        except Exception as e:
            print(f"Errore leggendo {file_path}: {e}")

    if dfs:
        df_final = pd.concat(dfs, ignore_index=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        merged_file = os.path.join(OUTPUT_DIR, "dataset_complessivo_classificazione.csv")
        df_final.to_csv(merged_file, index=False)
        print(f"\n Salvato dataset complessivo (da {file_count} file): {merged_file} ({len(df_final)} righe)")
        return merged_file
    else:
        print(" Nessun CSV/JSON con dati 'hr' trovato nella cartella.")
        return None

def filter_and_interpolate(df):
    """Interpolazione dei valori mancanti e rimozione righe con NaN nel parametro 'hr'"""
    df = df.interpolate(method='linear', limit=5, axis=0)
    df = df.dropna(subset=["hr"]).reset_index(drop=True) # Reset index dopo dropna
    return df


# ===================== CLASSIFICAZIONE =====================

def classify_stress_window(hr_values, thresholds=CLASSIFICATION_THRESHOLDS):
    """
    Classifica lo stress in base al valore medio HR nella finestra (usata per il plotting dei batch).
    """
    hr_mean = np.mean(hr_values) 

    # Calcolo centroidi
    centroids = [ (low + high) / 2 for (low, high) in thresholds ]

    # Trovo centroide più vicino
    distances = [ abs(hr_mean - c) for c in centroids ]
    min_idx = int(np.argmin(distances))
    chosen_centroid = centroids[min_idx]
    low, high = thresholds[min_idx]

    # Verifica distanza dal centroide
    dist = abs(hr_mean - chosen_centroid)
    dist_limit = min(abs(chosen_centroid - low), abs(chosen_centroid - high)) * 1.5

    if dist > dist_limit:
        return CLASS_LABELS[-1] # "Fuori range"
    else:
        if min_idx == 0:
            return CLASS_LABELS[0] # "Stress Basso"
        elif min_idx == 1:
            return CLASS_LABELS[1] # "Stress Medio"
        elif min_idx == 2:
            return CLASS_LABELS[2] # "Stress Alto"
    return CLASS_LABELS[-1] # "Fuori range"


def sliding_window_classification(df, athlete_id, window_size=60, step=55): #Finestre di 1 minuto, con sovrapposizione di 5 sec
    """
    Applica la classificazione su finestre mobili (sliding window) in modo VETTORIALE (Ottimizzato).
    """
    
    athlete_data = df.reset_index(drop=True)
    if "hr" not in athlete_data.columns:
        print(f"Dataset atleta {athlete_id} senza colonna 'hr'")
        return pd.DataFrame()

    # 1. Calcolo VETTORIALE di media e mediana per tutte le finestre con rolling()
    hr_stats = athlete_data['hr'].rolling(window=window_size, step=step).agg(['mean', 'median'])
    hr_stats = hr_stats.dropna() # Rimuove le finestre parziali

    if hr_stats.empty:
        return pd.DataFrame()

    # Calcola gli indici di inizio e fine
    end_indices = hr_stats.index
    start_indices = end_indices - window_size + 1
    
    hr_means = hr_stats['mean'].values.astype(np.float32)

    # 2. Applicazione VETTORIALE della logica di classificazione
    labels = _vectorized_classify_hr(hr_means)

    # 3. Creazione VETTORIALE del DataFrame dei risultati
    results = pd.DataFrame({
        "athlete_id": athlete_id,
        "start_idx": start_indices,
        "end_idx": end_indices,
        "hr_mean": hr_means,
        "hr_median": hr_stats['median'].values.astype(np.float32),
        "class": labels
    })
    
    # Assicura i tipi di dato più piccoli possibili (int32 per gli indici)
    results['start_idx'] = results['start_idx'].astype(np.int32)
    results['end_idx'] = results['end_idx'].astype(np.int32)
    
    return results


# ===================== PLOT TEMPORALE (Funzioni invariate) =====================

def plot_batches(df, batch_size=500):
    """Mostra un lotto batch in modo dettagliato, inclusi i 'Fuori range'."""
    class_colors = {
        "Stress Basso": "green",
        "Stress Medio": "orange",
        "Stress Alto": "red",
        "Fuori range": "gray"
    }

    try:
        num_batches = len(df) // batch_size
        batch_index = int(input(f"Inserisci il numero di batch da visualizzare (0 - {num_batches}): ").strip())
    except ValueError:
        batch_index = 0
        print(" Valore non valido, uso batch_index=0 (primo batch).")

    start = batch_index * batch_size
    end = start + batch_size
    selected_batch = df.iloc[start:end]

    plt.figure(figsize=(12, 6))
    for cls, color in class_colors.items():
        subset = selected_batch[selected_batch["class"] == cls]
        plt.scatter(
            subset.index,
            subset["hr_mean"],
            label=cls,
            color=color,
            alpha=0.7,
            s=60
        )

    plt.title(f"Batch {batch_index} - Classificazione finestre (con Fuori range) - batch_size={batch_size}")
    plt.xlabel("Indice finestra")
    plt.ylabel("HR medio (bpm)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


def plot_majority_per_batch(df, batch_size=500, with_line=False, show_foutrange=True):
    """Mostra un punto per ogni batch. La classe è determinata dalla classificazione del valore medio HR del batch."""

    class_colors = {
        "Stress Basso": "green",
        "Stress Medio": "orange",
        "Stress Alto": "red",
        "Fuori range": "gray"
    }

    batch_classes, batch_means, batch_times = [], [], []

    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i+batch_size]
        if batch.empty:
            continue

        mean_hr = batch["hr_mean"].mean()
        mean_time = int(batch["start_idx"].mean())
        
        # Usa la funzione di classificazione standard che prende una lista
        label = classify_stress_window([mean_hr]) 

        if not show_foutrange and label == "Fuori range":
            continue
        batch_classes.append(label)
        batch_means.append(mean_hr)
        batch_times.append(mean_time)

    if not batch_classes:
        print(" Nessun batch valido da visualizzare.")
        return

    plt.figure(figsize=(14, 6))
    for t, cls, hr in zip(batch_times, batch_classes, batch_means):
        plt.scatter(t, hr, color=class_colors[cls], s=80, label=cls if t == batch_times[0] else "")

    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=cls)
               for cls, c in class_colors.items() if (show_foutrange or cls != "Fuori range")]

    if with_line:
        plt.plot(batch_times, batch_means, color="lightgray", linestyle="--", alpha=0.6, label="Trend HR")
        handles.append(plt.Line2D([0], [0], color="lightgray", linestyle="--", label="Trend HR"))

    plt.legend(handles=handles)
    title_suffix = "con Fuori range" if show_foutrange else "senza Fuori range"
    plt.title(f"Timeline Stress - Classe per valore medio del batch ({title_suffix}) - batch_size={batch_size}")
    plt.xlabel("Indice temporale (start_idx medio)")
    plt.ylabel("HR medio (bpm)")
    plt.grid(alpha=0.3)
    plt.show()


# ===================== PROCESSING =====================

def process_file_or_folder(path, window_size=100, batch_size=30, step=20, batch_sizes=None):
    """Gestisce sia file singolo (CSV o JSON) che cartella, salva anche classified.csv"""
    file_path = None
    df = None
    
    if os.path.isdir(path):
        merged_file = load_and_merge_csv_from_folder(path)
        if merged_file:
            file_path = merged_file
            df = pd.read_csv(file_path)
            if 'hr' in df.columns:
                df['hr'] = df['hr'].astype(np.float32)
        else:
            return
            
    elif os.path.isfile(path):
        if path.lower().endswith(".csv"):
            file_path = path
            df = pd.read_csv(file_path, dtype={'hr': np.float32}, usecols=['hr'])
        elif path.lower().endswith(".json"):
            file_path = path
            df = load_and_transform_json(file_path) # Usa la funzione per i JSON
        else:
            print(f" Errore: percorso non valido o non è un CSV/JSON: {path}")
            return
            
    else:
        print(f" Errore: percorso non valido o non è un CSV/JSON/cartella: {path}")
        return
    
    if df is None or df.empty:
        return

    print(f"Dataset caricato: {file_path} ({len(df)} righe)")

    if "hr" not in df.columns:
        print(" Il dataset non contiene la colonna 'hr'.")
        return

    df = filter_and_interpolate(df)
    # L'ID dell'atleta è il nome del file originale (senza estensione)
    athlete_id = os.path.splitext(os.path.basename(file_path))[0]
    
    # CHIAMATA ALLA FUNZIONE SLIDING-WINDOW VETTORIZZATA
    classified_df = sliding_window_classification(df, athlete_id, window_size=window_size, step=step)

    if classified_df.empty:
        print(" Nessuna finestra classificata.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    classified_file = os.path.join(OUTPUT_DIR, f"{athlete_id}_classified.csv")
    classified_df.to_csv(classified_file, index=False)
    print(f" File classificato salvato: {classified_file} ({len(classified_df)} righe)")

    # Plot primo batch con "Fuori range"
    plot_batches(classified_df, batch_size=batch_size)

    # Plot timeline completa con i "Fuori range"
    plot_majority_per_batch(classified_df, batch_size=batch_size, with_line=False, show_foutrange=True)

    # Plot complessivo senza i "Fuori range"
    plot_majority_per_batch(classified_df, batch_size=batch_size, with_line=False, show_foutrange=False)

    # GRAFICI CON BATCH MULTIPLI
    if batch_sizes:
        for bs in [50, 100, 200]:
            print(f"\n Grafici aggiuntivi con batch_size={bs}")
            plot_majority_per_batch(classified_df, batch_size=bs, with_line=False, show_foutrange=True)
            plot_majority_per_batch(classified_df, batch_size=bs, with_line=False, show_foutrange=False)


# ===================== MAIN =====================

def main():
    print("=== Classificazione Stress Atleti (Ottimizzata) ===")
    print(f"I file elaborati verranno salvati in: {OUTPUT_DIR}")
    path = input("Inserisci percorso file CSV/JSON classificato o cartella con CSV/JSON: ").strip('"')
    try:
        window_size = int(input("Inserisci finestra di osservazione (es. 500): ").strip())
    except ValueError:
        window_size = 500
        print("Valore non valido, uso default window_size=500")
    
    # Imposto i batch multipli (uso i valori definiti nel codice originale, modificando solo la dimensione iniziale)
    process_file_or_folder(path, window_size=window_size, batch_size=20, step=100, batch_sizes=[50, 100, 200])

if __name__ == "__main__":
    main()
    