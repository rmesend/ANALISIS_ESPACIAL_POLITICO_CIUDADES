"""
Funciones de descarga y configuración de datos OSM.

El cambio principal respecto al notebook original: todas las ciudades usan
graph_from_place primero. Solo si eso falla se cae a graph_from_point con
radio progresivo (5000m → 8000m → 12000m). Esto soluciona el problema donde
solo San José y Bogotá importaban porque eran las únicas en `capitales_usar_place`.
"""

import time
import osmnx as ox
import numpy as np

# Coordenadas centrales para el fallback por radio
COORDENADAS = {
    "San José":        (9.9325,  -84.0796),
    "Bogotá":          (4.5981,  -74.0758),
    "Lima":            (-12.0464, -77.0428),
    "Santiago":        (-33.4372, -70.6506),
    "Buenos Aires":    (-34.6037, -58.3816),
    "Ciudad de México":(19.4326,  -99.1332),
    "Guatemala":       (14.6349,  -90.5069),
    "Tegucigalpa":     (14.0723,  -87.1921),
    "San Salvador":    (13.6929,  -89.2182),
    "Managua":         (12.1140,  -86.2362),
    "Panamá":          (8.9824,   -79.5199),
    "Quito":           (-0.2202,  -78.5127),
    "La Paz":          (-16.4955, -68.1336),
    "Montevideo":      (-34.9011, -56.1645),
    "Asunción":        (-25.2637, -57.5759),
    "Brasília":        (-15.7939, -47.8828),
    "Caracas":         (10.4806,  -66.9036),
    "Santo Domingo":   (18.4861,  -69.9312),
    "La Habana":       (23.1136,  -82.3666),
    "San Juan":        (18.4655,  -66.1057),
}

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.osm.ch/api",
    "https://overpass.openstreetmap.ru/api",
]

# Radios de fallback en metros. Deben cubrir una zona metropolitana representativa.
# 5000m ≈ área central de la mayoría de capitales LATAM; 12000m para ciudades muy extendidas.
RADIOS_FALLBACK = [5000, 8000, 12000]


def _set_endpoint(endpoint_base: str) -> None:
    if hasattr(ox.settings, "overpass_url"):
        ox.settings.overpass_url = endpoint_base
    if hasattr(ox.settings, "overpass_endpoint"):
        ox.settings.overpass_endpoint = endpoint_base + "/interpreter"


def configurar_osmnx(timeout: int = 180, cache: bool = True) -> None:
    ox.settings.use_cache = cache
    ox.settings.log_console = False
    ox.settings.timeout = timeout
    if hasattr(ox.settings, "requests_timeout"):
        ox.settings.requests_timeout = timeout


def descargar_grafo(
    lugar: str,
    network_type: str = "drive",
    capital: str | None = None,
    radio_forzado_m: float | None = None,
) -> tuple:
    """
    Descarga y proyecta un grafo desde OSM.

    Si radio_forzado_m se especifica, va directo a graph_from_point con ese radio
    (útil para análisis comparativos donde todas las ciudades deben cubrir la misma escala).
    Si no, intenta graph_from_place y cae a graph_from_point si falla.

    Returns (G, G_proj, area_tipo, radio_m)
    """
    errores = []
    nombre = capital or lugar

    # Radio fijo: skip graph_from_place, análisis comparable entre ciudades
    if radio_forzado_m is not None:
        punto = COORDENADAS.get(nombre)
        if punto is None:
            try:
                punto = ox.geocode(lugar)
            except Exception as e:
                raise RuntimeError(f"No se pudo geocodificar {nombre}: {e}")
        for endpoint_base in OVERPASS_ENDPOINTS:
            _set_endpoint(endpoint_base)
            try:
                print(f"  {nombre} → graph_from_point | radio={radio_forzado_m:.0f}m | {endpoint_base}")
                G = ox.graph_from_point(
                    punto,
                    dist=radio_forzado_m,
                    network_type=network_type,
                    simplify=True,
                    retain_all=False,
                    truncate_by_edge=True,
                )
                G_proj = ox.project_graph(G)
                print(f"  OK: {nombre} | nodos={len(G.nodes):,} | aristas={len(G.edges):,}")
                return G, G_proj, "muestra_central_radio", radio_forzado_m
            except Exception as e:
                errores.append(f"point/{radio_forzado_m}m/{endpoint_base}: {str(e)[:80]}")
                time.sleep(2)
        raise RuntimeError(f"No se pudo descargar {nombre} con radio {radio_forzado_m}m. Errores: {errores[-2:]}")

    # Sin radio fijo: intenta graph_from_place primero
    for endpoint_base in OVERPASS_ENDPOINTS:
        _set_endpoint(endpoint_base)
        try:
            print(f"  {nombre} → graph_from_place | {endpoint_base}")
            G = ox.graph_from_place(lugar, network_type=network_type, simplify=True, retain_all=False)
            G_proj = ox.project_graph(G)
            print(f"  OK: {nombre} | nodos={len(G.nodes):,} | aristas={len(G.edges):,}")
            return G, G_proj, "limite_administrativo", None
        except Exception as e:
            errores.append(f"place/{endpoint_base}: {str(e)[:120]}")
            print(f"  Falló graph_from_place con {endpoint_base}: {str(e)[:100]}")
            time.sleep(3)

    # Fallback por radio progresivo
    punto = COORDENADAS.get(nombre)
    if punto is None:
        try:
            punto = ox.geocode(lugar)
        except Exception as e:
            raise RuntimeError(f"No se pudo geocodificar {nombre}: {e}")

    for radio in RADIOS_FALLBACK:
        for endpoint_base in OVERPASS_ENDPOINTS:
            _set_endpoint(endpoint_base)
            try:
                print(f"  {nombre} → graph_from_point | radio={radio}m | {endpoint_base}")
                G = ox.graph_from_point(
                    punto,
                    dist=radio,
                    network_type=network_type,
                    simplify=True,
                    retain_all=False,
                    truncate_by_edge=True,
                )
                G_proj = ox.project_graph(G)
                print(f"  OK (radio {radio}m): {nombre} | nodos={len(G.nodes):,} | aristas={len(G.edges):,}")
                return G, G_proj, "muestra_central_radio", radio
            except Exception as e:
                errores.append(f"point/{radio}m/{endpoint_base}: {str(e)[:80]}")
                time.sleep(2)

    raise RuntimeError(f"No se pudo descargar {nombre}. Errores: {errores[-3:]}")


def _radio_desde_bbox(lugar: str) -> float:
    """
    Calcula el radio en metros que cubre la diagonal del bounding box del lugar.
    Se usa como fallback point-based cuando features_from_place falla pero el
    polígono del lugar sí existe — garantiza cobertura geográfica equivalente.
    """
    try:
        gdf = ox.geocode_to_gdf(lugar)
        gdf_proj = gdf.to_crs(gdf.estimate_utm_crs())
        minx, miny, maxx, maxy = gdf_proj.total_bounds
        # Mitad de la diagonal del bbox — cubre toda la extensión desde el centro
        return float(((maxx - minx) ** 2 + (maxy - miny) ** 2) ** 0.5 / 2)
    except Exception:
        return RADIOS_FALLBACK[-1]


def descargar_amenidades(
    lugar: str,
    tags_dict: dict,
    capital: str | None = None,
    area_tipo: str | None = None,
    radio_m: float | None = None,
) -> dict:
    """
    Descarga amenidades usando el mismo método y área que se usó para el grafo.

    Parámetros:
    - area_tipo: "limite_administrativo" | "muestra_central_radio"
                 Si es None, intenta features_from_place con fallback automático.
    - radio_m:   Radio del grafo cuando area_tipo == "muestra_central_radio".
                 Las amenidades se descargan exactamente con ese radio.

    Esto evita la inconsistencia grafo-grande / amenidades-en-recuadro-pequeño.
    """
    import geopandas as gpd

    amenidades = {}
    nombre = capital or lugar
    punto = COORDENADAS.get(nombre)

    # Timeout corto para amenidades: fallar rápido y rotar al siguiente servidor.
    # ox.settings.timeout controla el timeout del query en Overpass (server-side).
    # ox.settings.requests_timeout es el timeout HTTP del cliente, pero en OSMnx 2.x
    # no siempre se aplica correctamente — por eso también bajamos el timeout del query.
    timeout_amenidad = min(45, ox.settings.requests_timeout)
    timeout_query_orig = ox.settings.timeout

    # Si el grafo usó radio fijo, las amenidades van directamente por radio — sin intentar place.
    # Así ambos cubren exactamente la misma zona geográfica.
    if area_tipo == "muestra_central_radio" and radio_m is not None:
        if punto is None:
            try:
                punto = ox.geocode(lugar)
            except Exception:
                pass
        if punto is not None:
            timeout_orig = ox.settings.requests_timeout
            ox.settings.requests_timeout = timeout_amenidad
            ox.settings.timeout = timeout_amenidad
            for nombre_amen, tags in tags_dict.items():
                descargado = False
                for endpoint_base in OVERPASS_ENDPOINTS:
                    _set_endpoint(endpoint_base)
                    try:
                        gdf = ox.features_from_point(punto, tags=tags, dist=radio_m)
                        gdf = gdf.reset_index()
                        gdf = gdf[gdf.geometry.notnull()].copy()
                        amenidades[nombre_amen] = gdf
                        descargado = True
                        break
                    except Exception as e:
                        msg = str(e)
                        # "No matching features" desde features_from_point con bbox fijo
                        # sí es confiable — si no hay datos en esa caja, no los hay.
                        if "No matching features" in msg:
                            print(f"  Sin datos: {nombre_amen}/{nombre}")
                            break
                        time.sleep(1)
                if not descargado:
                    amenidades[nombre_amen] = gpd.GeoDataFrame(
                        columns=["geometry"], geometry="geometry", crs="EPSG:4326"
                    )
            ox.settings.requests_timeout = timeout_orig
            ox.settings.timeout = timeout_query_orig
            return amenidades

    # El grafo usó límite administrativo (o no se especificó) → intenta features_from_place.
    # Si falla por rate-limit/timeout, el fallback usa el radio del bbox del lugar
    # para que la cobertura sea equivalente al polígono completo.
    radio_fallback_lugar = None
    timeout_orig = ox.settings.requests_timeout
    ox.settings.requests_timeout = timeout_amenidad
    ox.settings.timeout = timeout_amenidad

    for nombre_amen, tags in tags_dict.items():
        descargado = False
        no_matching_count = 0
        for endpoint_base in OVERPASS_ENDPOINTS:
            _set_endpoint(endpoint_base)
            try:
                gdf = ox.features_from_place(lugar, tags=tags)
                gdf = gdf.reset_index()
                gdf = gdf[gdf.geometry.notnull()].copy()
                amenidades[nombre_amen] = gdf
                descargado = True
                break
            except Exception as e:
                msg = str(e)
                if "No matching features" in msg:
                    no_matching_count += 1
                    # Un servidor puede dar falso negativo (e.g. osm.ch).
                    # Solo se acepta ausencia real si la mayoría de servidores confirman.
                    if no_matching_count >= 2:
                        print(f"  Sin datos confirmado: {nombre_amen}/{nombre}")
                        break
                    # Continúa al siguiente endpoint
                    continue
                print(f"  features_from_place {nombre_amen}/{nombre} falló: {msg[:80]}")
                time.sleep(2)

        if not descargado and punto is not None:
            # Calcular radio del bbox la primera vez que se necesita
            if radio_fallback_lugar is None:
                radio_fallback_lugar = _radio_desde_bbox(lugar)
                print(f"  Usando fallback por radio bbox: {radio_fallback_lugar/1000:.1f} km para {nombre}")

            radios_a_intentar = [radio_fallback_lugar] + RADIOS_FALLBACK
            for radio in radios_a_intentar:
                exito = False
                for endpoint_base in OVERPASS_ENDPOINTS:
                    _set_endpoint(endpoint_base)
                    try:
                        gdf = ox.features_from_point(punto, tags=tags, dist=radio)
                        gdf = gdf.reset_index()
                        gdf = gdf[gdf.geometry.notnull()].copy()
                        amenidades[nombre_amen] = gdf
                        exito = True
                        descargado = True
                        break
                    except Exception:
                        time.sleep(1)
                if exito:
                    break

        if not descargado:
            amenidades[nombre_amen] = gpd.GeoDataFrame(
                columns=["geometry"], geometry="geometry", crs="EPSG:4326"
            )

    ox.settings.requests_timeout = timeout_orig
    ox.settings.timeout = timeout_query_orig
    return amenidades


def obtener_area_lugar(lugar: str):
    """Retorna (GeoDataFrame, área en km²) del polígono del lugar."""
    gdf = ox.geocode_to_gdf(lugar)
    gdf_proj = gdf.to_crs(gdf.estimate_utm_crs())
    area_km2 = float(gdf_proj.area.iloc[0] / 1_000_000)
    return gdf, area_km2
