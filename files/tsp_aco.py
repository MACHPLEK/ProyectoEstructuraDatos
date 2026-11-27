#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TSP con ACO (Ant Colony Optimization) implementado desde cero.

Datasets: WG59, USCAP, SGB128 (Burkardt, FSU). Si los archivos no estan en
./data, se descargan automaticamente de:
    https://people.sc.fsu.edu/~jburkardt/datasets/cities/

Uso interactivo:      python tsp_aco.py
Uso por argumentos:   python tsp_aco.py --dataset WG59 --start 5 --iters 300

Convencion: los indices que ve el usuario son 1..N (como en los archivos de
nombres). Internamente el codigo trabaja con 0..N-1.

Salidas (en results/<DATASET>/):
    reporte_tsp.txt, convergencia.csv, ruta.png, convergencia.png
"""
import argparse
import csv
import os
import random
import sys
import time
import urllib.request

import numpy as np

BASE_URL = "https://people.sc.fsu.edu/~jburkardt/datasets/cities/"
DATASETS = {            # nombre -> (prefijo de archivo, numero esperado de ciudades)
    "WG59": ("wg59", 59),
    "USCAP": ("uscap", 50),
    "SGB128": ("sgb128", 128),
}


# --------------------------------------------------------------------------
# 1. Lectura y representacion de datasets
# --------------------------------------------------------------------------
def _get_file(fname, data_dir, required):
    """Devuelve la ruta local del archivo; lo descarga si no existe."""
    path = os.path.join(data_dir, fname)
    if os.path.exists(path):
        return path
    try:
        os.makedirs(data_dir, exist_ok=True)
        print(f"  Descargando {fname} ...")
        urllib.request.urlretrieve(BASE_URL + fname, path)
        return path
    except Exception as exc:
        if required:
            raise FileNotFoundError(
                f"No se encontro '{path}' y no se pudo descargar ({exc}). "
                f"Descargalo de {BASE_URL}{fname} y colocalo en '{data_dir}'.")
        return None


def read_xy(path):
    """Lee un archivo con una coordenada (x y) por linea; ignora '#' y vacias."""
    pts = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                raise ValueError(f"{path}, linea {ln}: faltan datos ('{s}')")
            try:
                pts.append((float(parts[0]), float(parts[1])))
            except ValueError:
                raise ValueError(f"{path}, linea {ln}: valor no numerico ('{s}')")
    return np.array(pts, dtype=float)


def read_names(path, n):
    """Lee nombres de ciudades; si no coinciden con n, devuelve None."""
    if path is None:
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        names = [l.strip().strip("'\"") for l in f
                 if l.strip() and not l.strip().startswith("#")]
    return names if len(names) == n else None


def load_dataset(name, data_dir="data"):
    """Devuelve (coords [n,2], nombres o None). Valida cantidad y valores."""
    name = name.upper()
    if name not in DATASETS:
        raise ValueError(f"Dataset desconocido '{name}'. Opciones: {list(DATASETS)}")
    prefix, expected = DATASETS[name]
    xy_path = _get_file(f"{prefix}_xy.txt", data_dir, required=True)
    coords = read_xy(xy_path)
    if coords.ndim != 2 or len(coords) != expected:
        raise ValueError(f"{name}: se esperaban {expected} ciudades y se leyeron "
                         f"{len(coords)} (faltan registros o archivo danado).")
    if not np.isfinite(coords).all():
        raise ValueError(f"{name}: hay coordenadas no finitas (NaN/inf).")
    names = read_names(_get_file(f"{prefix}_name.txt", data_dir, required=False),
                       expected)
    return coords, names


def distance_matrix(coords):
    """Matriz de distancias euclidiana n x n."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


# --------------------------------------------------------------------------
# 2. ACO (Ant System elitista + 2-opt + reinicio por estancamiento)
# --------------------------------------------------------------------------
def tour_length(tour, D):
    t = np.asarray(tour)
    return float(D[t, np.roll(t, -1)].sum())


def nearest_neighbor_length(D, start):
    n = len(D)
    visited = np.zeros(n, bool)
    visited[start] = True
    cur, total = start, 0.0
    for _ in range(n - 1):
        d = np.where(visited, np.inf, D[cur])
        nxt = int(d.argmin())
        total += D[cur, nxt]
        visited[nxt] = True
        cur = nxt
    return total + D[cur, start]


def two_opt(tour, Dl):
    """2-opt (primera mejora). La primera ciudad (inicio) queda fija."""
    t = list(tour)
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a, b = t[i - 1], t[i]
            for j in range(i + 1, n):
                c, d = t[j], t[(j + 1) % n]
                if Dl[a][c] + Dl[b][d] < Dl[a][b] + Dl[c][d] - 1e-9:
                    t[i:j + 1] = t[i:j + 1][::-1]
                    b = t[i]
                    improved = True
    return t


def construct_tours(weights, start, m, rng):
    """Construye m tours en paralelo con la regla de transicion:
        p_ij = [tau_ij^alpha * eta_ij^beta] / sum_{l no visitada}(...)
    weights = tau^alpha * eta^beta (matriz n x n)."""
    n = weights.shape[0]
    tours = np.empty((m, n), dtype=np.int64)
    tours[:, 0] = start
    visited = np.zeros((m, n), bool)
    visited[:, start] = True
    cur = np.full(m, start)
    rows = np.arange(m)
    for step in range(1, n):
        w = weights[cur].copy()
        w[visited] = 0.0
        cum = np.cumsum(w, axis=1)
        r = rng.random(m) * cum[:, -1]
        nxt = np.minimum((cum < r[:, None]).sum(axis=1), n - 1)
        bad = visited[rows, nxt]                    # seguridad numerica
        for i in np.flatnonzero(bad):
            nxt[i] = np.flatnonzero(~visited[i])[0]
        tours[:, step] = nxt
        visited[rows, nxt] = True
        cur = nxt
    return tours


def aco_tsp(D, start, n_ants=30, iters=200, alpha=1.0, beta=3.0, rho=0.1,
            q=1.0, elite=2.0, local_search=True, stall_limit=40,
            seed=None, verbose=True):
    """Devuelve (mejor_tour, mejor_longitud, historial).
    historial: lista de (iter, mejor_global, mejor_iteracion, media_iteracion)."""
    n = len(D)
    rng = np.random.default_rng(seed)
    Dl = D.tolist()
    eta = 1.0 / (D + np.eye(n))          # heuristica eta_ij = 1 / d_ij
    np.fill_diagonal(eta, 0.0)
    eta_b = eta ** beta

    tau0 = n_ants / nearest_neighbor_length(D, start)
    tau = np.full((n, n), tau0)

    best_tour, best_len = None, np.inf
    history, stall = [], 0

    for it in range(1, iters + 1):
        weights = np.maximum((tau ** alpha) * eta_b, 1e-300)
        tours = construct_tours(weights, start, n_ants, rng)
        t_next = np.roll(tours, -1, axis=1)
        lengths = D[tours, t_next].sum(axis=1)

        ib = int(lengths.argmin())
        if local_search:                                  # 2-opt al mejor de la iteracion
            improved = two_opt(tours[ib], Dl)
            tours[ib] = improved
            lengths[ib] = tour_length(improved, D)
            t_next = np.roll(tours, -1, axis=1)
        iter_best, iter_mean = float(lengths[ib]), float(lengths.mean())

        if iter_best < best_len - 1e-9:
            best_len, best_tour, stall = iter_best, tours[ib].copy(), 0
        else:
            stall += 1

        # Evaporacion: tau <- (1 - rho) * tau
        tau *= (1.0 - rho)
        # Refuerzo: cada hormiga deposita q / L_k en sus aristas
        dep = q / lengths
        for k in range(n_ants):
            a, b = tours[k], t_next[k]
            tau[a, b] += dep[k]
            tau[b, a] += dep[k]
        # Refuerzo elitista del mejor global
        bt = best_tour
        bn = np.roll(bt, -1)
        tau[bt, bn] += elite * q / best_len
        tau[bn, bt] += elite * q / best_len

        # Convergencia prematura: reinicio de feromona si hay estancamiento
        if stall >= stall_limit:
            tau[:] = tau0
            stall = 0
            if verbose:
                print(f"  [it {it}] estancamiento -> feromona reiniciada")

        history.append((it, best_len, iter_best, iter_mean))
        if verbose and (it == 1 or it % 10 == 0 or it == iters):
            print(f"  it {it:4d}/{iters}  mejor global = {best_len:12.3f}  "
                  f"mejor iter = {iter_best:12.3f}")

    return [int(c) for c in best_tour], best_len, history


# --------------------------------------------------------------------------
# 3. Salidas: CSV, graficas y reporte
# --------------------------------------------------------------------------
def save_csv(history, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["iteracion", "mejor_costo_global", "mejor_costo_iteracion",
                    "costo_medio_iteracion"])
        w.writerows(history)


def plot_route(coords, tour, length, title, path, names=None, show=False,
               show_names=False):
    import matplotlib.pyplot as plt
    n = len(coords)
    closed = list(tour) + [tour[0]]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(coords[closed, 0], coords[closed, 1], "-", color="tab:blue",
            lw=1.4, zorder=1, label="Ruta")
    ax.scatter(coords[:, 0], coords[:, 1], c="tab:red", s=28, zorder=2,
               label="Ciudades")
    s = tour[0]
    ax.scatter(coords[s, 0], coords[s, 1], c="limegreen", s=130, marker="*",
               edgecolors="k", zorder=3, label=f"Inicio ({s + 1})")
    fs = 7 if n <= 60 else 5
    for i in range(n):
        label = str(i + 1)
        if show_names and names:
            label += f" {names[i]}"
        ax.annotate(label, coords[i], textcoords="offset points", xytext=(3, 3),
                    fontsize=fs)
    ax.set_title(f"{title}\nLongitud total = {length:.2f}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def plot_convergence(history, title, path, show=False):
    import matplotlib.pyplot as plt
    its = [h[0] for h in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(its, [h[1] for h in history], lw=2, label="Mejor global")
    ax.plot(its, [h[2] for h in history], lw=0.8, alpha=0.6, label="Mejor de la iteracion")
    ax.set_xlabel("Iteracion")
    ax.set_ylabel("Costo (longitud del tour)")
    ax.set_title(f"Convergencia - {title}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def write_report(path, info):
    tour = info["tour"]
    seq = " -> ".join(str(c + 1) for c in tour + [tour[0]])
    lines = [
        "REPORTE TSP - SWARM INTELLIGENCE (ACO)",
        "=" * 60,
        f"Dataset:                {info['dataset']} ({len(tour)} ciudades)",
        f"Algoritmo:              Ant Colony Optimization (Ant System elitista"
        f"{' + 2-opt' if info['params']['local_search'] else ''})",
        "Parametros:",
    ]
    for k, v in info["params"].items():
        lines.append(f"    {k:<14} = {v}")
    lines += [
        f"Ciudad de inicio:       {info['start'] + 1}"
        + (f" ({info['names'][info['start']]})" if info["names"] else "")
        + (" [aleatoria]" if info["random_start"] else " [elegida por el usuario]"),
        f"Distancia total:        {info['length']:.4f}",
        f"Tiempo de ejecucion:    {info['time']:.2f} s",
        f"Archivo convergencia:   {info['csv']}",
        f"Imagen de la ruta:      {info['route_png']}",
        f"Imagen convergencia:    {info['conv_png']}",
        "",
        "Mejor ruta (indices 1..N, ciclo cerrado):",
        seq,
    ]
    if info["names"]:
        lines += ["", "Mejor ruta (nombres):",
                  " -> ".join(info["names"][c] for c in tour + [tour[0]])]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# 4. Interfaz de linea de comandos
# --------------------------------------------------------------------------
def ask_dataset():
    keys = list(DATASETS)
    print("Datasets disponibles:")
    for i, k in enumerate(keys, 1):
        print(f"  {i}) {k} ({DATASETS[k][1]} ciudades)")
    while True:
        s = input("Elige dataset [1-3]: ").strip()
        if s.isdigit() and 1 <= int(s) <= len(keys):
            return keys[int(s) - 1]
        if s.upper() in DATASETS:
            return s.upper()
        print("  Opcion invalida.")


def ask_start(n):
    while True:
        s = input(f"Ciudad de inicio [1-{n}] (Enter = aleatoria): ").strip()
        if s == "":
            return None
        if s.isdigit() and 1 <= int(s) <= n:
            return int(s)
        print("  Valor invalido.")


def main():
    p = argparse.ArgumentParser(description="TSP con ACO (Swarm Intelligence)")
    p.add_argument("--dataset", choices=list(DATASETS), type=str.upper)
    p.add_argument("--start", type=int, help="ciudad de inicio 1..N (omitir = aleatoria)")
    p.add_argument("--ants", type=int, default=30)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=3.0)
    p.add_argument("--rho", type=float, default=0.1)
    p.add_argument("--q", type=float, default=1.0)
    p.add_argument("--elite", type=float, default=2.0)
    p.add_argument("--stall", type=int, default=40,
                   help="iteraciones sin mejora antes de reiniciar feromona")
    p.add_argument("--no-2opt", action="store_true", help="desactivar busqueda local 2-opt")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--show-names", action="store_true", help="nombres en la grafica")
    p.add_argument("--no-show", action="store_true", help="solo guardar PNG, sin ventana")
    a = p.parse_args()

    interactive = a.dataset is None
    dataset = a.dataset or ask_dataset()

    try:
        coords, names = load_dataset(dataset, a.data_dir)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"ERROR: {e}")
    n = len(coords)
    D = distance_matrix(coords)

    start1 = ask_start(n) if interactive else a.start
    if start1 is not None and not (1 <= start1 <= n):
        sys.exit(f"ERROR: --start debe estar entre 1 y {n}")
    random_start = start1 is None
    start = random.randrange(n) if random_start else start1 - 1
    print(f"\n{dataset}: {n} ciudades | inicio = {start + 1}"
          f"{' (aleatorio)' if random_start else ''}")

    t0 = time.perf_counter()
    tour, length, hist = aco_tsp(
        D, start, n_ants=a.ants, iters=a.iters, alpha=a.alpha, beta=a.beta,
        rho=a.rho, q=a.q, elite=a.elite, local_search=not a.no_2opt,
        stall_limit=a.stall, seed=a.seed)
    elapsed = time.perf_counter() - t0
    print(f"\nMejor distancia: {length:.3f}  |  tiempo: {elapsed:.2f} s")

    out = os.path.join(a.out_dir, dataset)
    os.makedirs(out, exist_ok=True)
    csv_p = os.path.join(out, "convergencia.csv")
    route_p = os.path.join(out, "ruta.png")
    conv_p = os.path.join(out, "convergencia.png")
    save_csv(hist, csv_p)

    show = not a.no_show
    if a.no_show:
        import matplotlib
        matplotlib.use("Agg")
    plot_route(coords, tour, length, f"{dataset} - ACO (inicio {start + 1})",
               route_p, names, show=show, show_names=a.show_names)
    plot_convergence(hist, dataset, conv_p, show=show)

    write_report(os.path.join(out, "reporte_tsp.txt"), {
        "dataset": dataset, "names": names, "start": start,
        "random_start": random_start, "tour": tour, "length": length,
        "time": elapsed, "csv": csv_p, "route_png": route_p, "conv_png": conv_p,
        "params": {"hormigas": a.ants, "iteraciones": a.iters, "alpha": a.alpha,
                   "beta": a.beta, "rho": a.rho, "Q": a.q, "elite": a.elite,
                   "stall_limit": a.stall, "local_search": not a.no_2opt,
                   "semilla": a.seed},
    })
    print(f"Resultados guardados en: {out}/")


if __name__ == "__main__":
    main()
