# TSP con ACO (Swarm Intelligence)

Requisitos: Python 3.9+, `numpy`, `matplotlib` (`pip install numpy matplotlib`).

## Ejecucion
    python tsp_aco.py                                   # modo interactivo (menu)
    python tsp_aco.py --dataset WG59 --start 5          # inicio manual (ciudad 5)
    python tsp_aco.py --dataset SGB128 --iters 300      # inicio aleatorio
    python tsp_aco.py --dataset USCAP --no-show --seed 1

Los datasets (`*_xy.txt`, `*_name.txt`) se descargan solos a `data/` desde
people.sc.fsu.edu/~jburkardt/datasets/cities/ (o copialos a mano).

Salida en `results/<DATASET>/`: `reporte_tsp.txt`, `convergencia.csv`,
`ruta.png`, `convergencia.png`. Indices 1..N (el archivo de reporte tambien).

Parametros: --ants --iters --alpha --beta --rho --q --elite --stall --no-2opt --seed
