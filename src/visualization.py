"""Funciones de visualización para el análisis político-territorial."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import osmnx as ox

from .metrics import puntos_representativos


def mapa_red(G_proj, titulo: str = "Red urbana") -> None:
    fig, ax = ox.plot_graph(
        G_proj, node_size=0, edge_linewidth=0.35,
        edge_color="white", bgcolor="black", show=False, close=False,
    )
    ax.set_title(titulo)
    plt.show()


def orientacion_calles(
    G_bearing,
    titulo: str = "Orientación de calles",
    num_bins: int = 36,
    ponderar_por_longitud: bool = True,
) -> None:
    if G_bearing is None:
        print("No hay grafo con bearings.")
        return

    bearings, weights = [], []
    for _, _, _, data in G_bearing.edges(keys=True, data=True):
        b = data.get("bearing")
        if b is None or pd.isna(b):
            continue
        bearings.append(float(b))
        weights.append(float(data.get("length", 1)) if ponderar_por_longitud else 1.0)

    if not bearings:
        print("El grafo no tiene bearings calculados.")
        return

    orientaciones = np.array(bearings) % 180
    counts, _ = np.histogram(orientaciones, bins=np.linspace(0, 180, num_bins + 1), weights=np.array(weights))
    counts_360 = np.concatenate([counts, counts])
    theta = np.deg2rad(np.linspace(0, 360, 2 * num_bins + 1))[:-1]
    width = np.deg2rad(180 / num_bins)
    radii = counts_360 / counts_360.max() if counts_360.max() > 0 else counts_360

    fig = plt.figure(figsize=(7, 7))
    ax = plt.subplot(111, projection="polar")
    ax.bar(theta, radii, width=width, bottom=0.0, align="edge", color="#7f7f7f", alpha=0.88, edgecolor="#4d4d4d", linewidth=0.25)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["N", "NE", "E", "SE", "S", "SO", "O", "NO"])
    ax.grid(True, color="#bdbdbd", linewidth=0.8, alpha=0.85)
    ax.set_yticklabels([])
    ax.set_title(titulo, pad=24, color="#111111")
    ax.text(0.5, -0.08, "Ponderado por longitud" if ponderar_por_longitud else "Conteo de segmentos",
            transform=ax.transAxes, ha="center", fontsize=9, color="#222222")
    plt.show()


def mapa_centralidad(G_proj, nodes_centralidad: gpd.GeoDataFrame, capital: str) -> None:
    _, edges = ox.graph_to_gdfs(G_proj)
    fig, ax = plt.subplots(figsize=(9, 9))
    edges.plot(ax=ax, linewidth=0.20, alpha=0.18, color="lightsteelblue")

    if nodes_centralidad is not None and len(nodes_centralidad) > 0:
        gdf = nodes_centralidad.copy()
        valores = gdf["betweenness_aprox"].fillna(0)
        vmin, vmax = valores.min(), valores.max()
        norm = (valores - vmin) / (vmax - vmin) if vmax > vmin else valores * 0 + 0.5
        gdf["_norm"] = norm
        gdf["_size"] = 3 + (gdf["_norm"] ** 1.8) * 45
        gdf["_alpha"] = 0.08 + (gdf["_norm"] ** 1.6) * 0.90
        gdf = gdf.sort_values("_norm")

        for i, (lo, hi) in enumerate(zip([0, .2, .4, .6, .8], [.2, .4, .6, .8, 1.01])):
            parte = gdf[(gdf["_norm"] >= lo) & (gdf["_norm"] < hi)]
            if len(parte) == 0:
                continue
            parte.plot(ax=ax, column="betweenness_aprox", cmap="viridis",
                       markersize=parte["_size"], alpha=float(parte["_alpha"].median()), legend=(i == 4))

        top = gdf[gdf["betweenness_aprox"] >= gdf["betweenness_aprox"].quantile(0.99)]
        if len(top):
            top.plot(ax=ax, column="betweenness_aprox", cmap="viridis",
                     markersize=top["_size"] * 1.35, alpha=1.0, edgecolor="white", linewidth=0.25)

    ax.set_title(f"Centralidad aproximada - {capital}")
    ax.set_axis_off()
    plt.show()


def mapa_amenidades(G_proj, amenidades: dict, capital: str, max_puntos: int = 1000) -> None:
    _, edges = ox.graph_to_gdfs(G_proj)
    fig, ax = plt.subplots(figsize=(9, 9))
    edges.plot(ax=ax, linewidth=0.25, alpha=0.7)

    for nombre, gdf in amenidades.items():
        if gdf is None or len(gdf) == 0:
            continue
        pts = puntos_representativos(gdf, edges.crs)
        if len(pts) > max_puntos:
            pts = pts.sample(max_puntos, random_state=42)
        pts.plot(ax=ax, markersize=8, alpha=0.65, label=nombre)

    ax.set_title(f"Amenidades sobre la red - {capital}")
    ax.set_axis_off()
    ax.legend(loc="best", fontsize=7)
    plt.show()


def barh_comparativo(df: pd.DataFrame, columna: str, titulo: str, xlabel: str) -> None:
    if columna not in df.columns:
        print(f"Columna no existe: {columna}")
        return
    tmp = df[["capital", columna]].dropna().sort_values(columna)
    if tmp.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(4, len(tmp) * 0.45)))
    ax.barh(tmp["capital"], tmp[columna])
    ax.set_title(titulo)
    ax.set_xlabel(xlabel)
    plt.tight_layout()
    plt.show()


def heatmap_comparativo(pivot: pd.DataFrame, titulo: str, label_color: str) -> None:
    fig, ax = plt.subplots(figsize=(12, max(5, len(pivot) * 0.45)))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=75, ha="right")
    ax.set_title(titulo)
    plt.colorbar(im, ax=ax, label=label_color)
    plt.tight_layout()
    plt.show()
