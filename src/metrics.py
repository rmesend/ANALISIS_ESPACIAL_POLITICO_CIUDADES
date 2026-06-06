"""Cálculo de métricas de red, amenidades y accesibilidad."""

import numpy as np
import pandas as pd
import networkx as nx
import geopandas as gpd
import osmnx as ox

from .osm_utils import obtener_area_lugar, descargar_grafo


def _llamar_osmnx(nombre_funcion, *args, **kwargs):
    if hasattr(ox, nombre_funcion):
        return getattr(ox, nombre_funcion)(*args, **kwargs)
    for modulo in ["stats", "bearing", "plot", "features", "projection", "convert"]:
        if hasattr(ox, modulo) and hasattr(getattr(ox, modulo), nombre_funcion):
            return getattr(getattr(ox, modulo), nombre_funcion)(*args, **kwargs)
    raise AttributeError(f"No se encontró {nombre_funcion} en OSMnx.")


def gini(x) -> float:
    arr = np.array(pd.Series(x).dropna(), dtype=float)
    if len(arr) == 0:
        return np.nan
    if np.any(arr < 0):
        arr = arr - np.min(arr)
    if np.sum(arr) == 0:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    return (2 * np.sum(np.arange(1, n + 1) * arr) / (n * np.sum(arr))) - ((n + 1) / n)


def estadisticas_red(
    capital: str,
    lugar: str,
    network_type: str = "drive",
    radio_forzado_m: float | None = None,
) -> dict:
    """Descarga el grafo y calcula estadísticas básicas + entropía de orientación."""
    G, G_proj, area_tipo, area_radio = descargar_grafo(
        lugar, network_type=network_type, capital=capital, radio_forzado_m=radio_forzado_m
    )

    if area_tipo == "limite_administrativo":
        _, area_km2 = obtener_area_lugar(lugar)
        area_m2 = area_km2 * 1_000_000
    else:
        area_m2 = np.pi * (area_radio ** 2)
        area_km2 = area_m2 / 1_000_000

    try:
        stats = dict(_llamar_osmnx("basic_stats", G_proj, area=area_m2))
    except TypeError:
        stats = dict(_llamar_osmnx("basic_stats", G_proj))

    try:
        G_bearing = _llamar_osmnx("add_edge_bearings", G.copy())
        try:
            entropy = _llamar_osmnx("orientation_entropy", G_bearing)
        except Exception:
            entropy = np.nan
    except Exception:
        G_bearing = None
        entropy = np.nan

    stats.update({
        "capital": capital,
        "lugar": lugar,
        "network_type": network_type,
        "area_km2": area_km2,
        "area_tipo": area_tipo,
        "radio_m": area_radio,
        "orientation_entropy": entropy,
    })

    return stats, G, G_proj, G_bearing


def centralidad_aproximada(G_proj, k: int = 400, seed: int = 42) -> gpd.GeoDataFrame:
    G_simple = nx.Graph(G_proj)
    n = len(G_simple.nodes)
    if n == 0:
        return gpd.GeoDataFrame()
    bc = nx.betweenness_centrality(G_simple, k=min(k, n), weight="length", seed=seed, normalized=True)
    nodes, _ = ox.graph_to_gdfs(G_proj)
    nodes = nodes.copy()
    nodes["betweenness_aprox"] = nodes.index.map(bc)
    return nodes


def puntos_representativos(gdf: gpd.GeoDataFrame, crs_destino) -> gpd.GeoDataFrame:
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=crs_destino)
    gdf2 = gdf.copy()
    if gdf2.crs is None:
        gdf2 = gdf2.set_crs("EPSG:4326")
    gdf2 = gdf2.to_crs(crs_destino)
    gdf2["geometry"] = gdf2.geometry.representative_point()
    return gdf2


def accesibilidad_a_amenidad(G_proj, gdf_amenidad, nombre_amenidad: str, capital: str) -> tuple:
    nodes, _ = ox.graph_to_gdfs(G_proj)
    puntos = puntos_representativos(gdf_amenidad, nodes.crs)

    resumen_vacio = {
        "capital": capital, "amenidad": nombre_amenidad, "n_amenidades": 0,
        "dist_media_m": np.nan, "dist_mediana_m": np.nan,
        "dist_p90_m": np.nan, "gini_distancia": np.nan,
    }

    if len(puntos) == 0:
        return resumen_vacio, None

    try:
        dest_nodes = list(set(ox.nearest_nodes(G_proj, X=puntos.geometry.x.values, Y=puntos.geometry.y.values)))
        distancias = nx.multi_source_dijkstra_path_length(
            G_proj.reverse(copy=False), sources=dest_nodes, weight="length"
        )
        nodes_acc = nodes.copy()
        nodes_acc[f"dist_{nombre_amenidad}_m"] = nodes_acc.index.map(distancias)
        valores = nodes_acc[f"dist_{nombre_amenidad}_m"].dropna()

        return {
            "capital": capital, "amenidad": nombre_amenidad,
            "n_amenidades": len(puntos),
            "dist_media_m": valores.mean() if len(valores) else np.nan,
            "dist_mediana_m": valores.median() if len(valores) else np.nan,
            "dist_p90_m": valores.quantile(0.90) if len(valores) else np.nan,
            "gini_distancia": gini(valores),
        }, nodes_acc

    except Exception as e:
        print(f"Error accesibilidad {nombre_amenidad}/{capital}: {e}")
        return resumen_vacio, None


def resumen_amenidades(capital: str, lugar: str, area_km2: float, amenidades: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "capital": capital, "lugar": lugar, "amenidad": nombre,
            "conteo": len(gdf) if gdf is not None else 0,
            "densidad_por_km2": len(gdf) / area_km2 if (gdf is not None and area_km2 > 0) else np.nan,
        }
        for nombre, gdf in amenidades.items()
    ])


def normalizar_serie(s: pd.Series, mayor_es_peor: bool = True) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.dropna().empty:
        return s * np.nan
    mn, mx = s.min(), s.max()
    out = pd.Series(0.5, index=s.index) if mx == mn else (s - mn) / (mx - mn)
    return out if mayor_es_peor else 1 - out


def construir_indice_poder_territorial(
    df_stats: pd.DataFrame,
    df_accesibilidad: pd.DataFrame,
    df_amenidades: pd.DataFrame,
) -> pd.DataFrame:
    servicios_clave = [
        "hospitales_estado_salud", "escuelas_estado_educacion",
        "parques_comunidad", "gobierno_estado_institucional", "policia_estado_control",
    ]

    acc = df_accesibilidad[df_accesibilidad["amenidad"].isin(servicios_clave)]
    acc_res = acc.groupby("capital", as_index=False).agg(
        distancia_media_servicios_m=("dist_media_m", "mean"),
        distancia_p90_servicios_m=("dist_p90_m", "mean"),
        gini_distancia_servicios=("gini_distancia", "mean"),
    )

    amen = df_amenidades[df_amenidades["amenidad"].isin(servicios_clave)].groupby("capital", as_index=False).agg(
        densidad_servicios_clave_km2=("densidad_por_km2", "sum"),
        conteo_servicios_clave=("conteo", "sum"),
    )

    out = df_stats.merge(acc_res, on="capital", how="left").merge(amen, on="capital", how="left")

    col_inter = next(
        (c for c in ["intersection_density_km", "intersection_density_km2", "node_density_km", "node_density_km2"] if c in out.columns),
        None,
    )
    out["fragmentacion_proxy"] = normalizar_serie(out[col_inter], mayor_es_peor=False) if col_inter else np.nan
    out["exclusion_distancia"] = normalizar_serie(out["distancia_media_servicios_m"], mayor_es_peor=True)
    out["desigualdad_interna"] = normalizar_serie(out["gini_distancia_servicios"], mayor_es_peor=True)
    out["baja_presencia_servicios"] = normalizar_serie(out["densidad_servicios_clave_km2"], mayor_es_peor=False)

    componentes = ["exclusion_distancia", "desigualdad_interna", "baja_presencia_servicios", "fragmentacion_proxy"]
    out["indice_exclusion_poder_territorial"] = out[componentes].mean(axis=1)

    return out.sort_values("indice_exclusion_poder_territorial", ascending=False)
