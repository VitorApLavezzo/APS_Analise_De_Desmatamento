import requests
import cv2
import numpy as np
import os
import json
import matplotlib.pyplot as plt
from datetime import datetime

# ================================
# CONFIGURAÇÕES
# ================================
COLLECTION = "LANDSAT-16D-1"
YEARS = [2020, 2021, 2022, 2023, 2024, 2025]

DIR = "land16d_mt"
os.makedirs(DIR, exist_ok=True)

STAC = "https://data.inpe.br/bdc/stac/v1/search"

# Bbox de Cuiabá (coordenadas corretas)
BBOX_MT = [-56.2218, -15.7196, -55.9211, -15.4960]  # Cuiabá, MT

# IMPORTANTE: Item específico que você quer usar
# Deixe None para o código descobrir automaticamente
# Ou defina manualmente, ex: ITEM_FIXO = "LANDSAT-16D_V1_010011"
ITEM_FIXO = None

# Resolução espacial do LANDSAT em metros
PIXEL_SIZE = 30  # metros

# ================================
# FUNÇÕES AUXILIARES
# ================================
def calcular_area_km2(pixels):
    """Converte número de pixels em km²"""
    area_m2 = pixels * (PIXEL_SIZE ** 2)
    return area_m2 / 1_000_000

def buscar_item(ano, bbox=BBOX_MT, item_prefix=None):
    """
    Busca item no STAC, podendo filtrar por prefixo de item_id
    """
    print(f"\n🔎 Buscando item para {ano}...")
    
    query = {
        "collections": [COLLECTION],
        "datetime": f"{ano}-01-01T00:00:00/{ano}-12-31T23:59:59",
        "limit": 50,
        "bbox": bbox,
        "query": {
            "eo:cloud_cover": {"lte": 30}
        }
    }
    
    r = requests.post(STAC, json=query)
    if r.status_code != 200:
        print("❌ Erro:", r.text)
        return None, None
    
    data = r.json()
    if "features" not in data or len(data["features"]) == 0:
        print(f"⚠️ Nenhuma cena encontrada")
        return None, None
    
    features = data["features"]
    print(f"📦 Encontradas {len(features)} cenas")
    
    # Extrair prefixo do item_id (ex: LANDSAT-16D_V1_010011)
    # Isso identifica a grade/localização
    items_info = {}
    for f in features:
        item_id = f.get("id", "")
        # Pega prefixo até a data (ex: LANDSAT-16D_V1_010011)
        parts = item_id.split("_")
        if len(parts) >= 3:
            prefix = "_".join(parts[:3])  # LANDSAT-16D_V1_010011
        else:
            prefix = item_id
        
        cloud = f.get("properties", {}).get("eo:cloud_cover", 100)
        
        if prefix not in items_info or cloud < items_info[prefix]["cloud"]:
            items_info[prefix] = {
                "cloud": cloud,
                "feature": f,
                "full_id": item_id
            }
    
    # Se item_prefix foi especificado, FILTRAR apenas esse
    if item_prefix:
        if item_prefix not in items_info:
            print(f"❌ ERRO: Item {item_prefix} NÃO encontrado em {ano}!")
            print(f"   Items disponíveis neste ano:")
            for prefix, info in sorted(items_info.items()):
                print(f"      • {prefix} (cloud: {info['cloud']}%)")
            return None, None
        
        feat = items_info[item_prefix]["feature"]
        found_prefix = item_prefix
        print(f"✅ Usando item {item_prefix}")
    else:
        # Listar todos os items disponíveis
        print(f"🗺️  Items disponíveis em {ano}:")
        for prefix, info in sorted(items_info.items()):
            print(f"   • {prefix} (cloud: {info['cloud']}%)")
        
        # Pega o item com menos nuvens
        best = min(items_info.items(), key=lambda x: x[1]["cloud"])
        found_prefix = best[0]
        feat = best[1]["feature"]
        print(f"✅ Selecionado: {found_prefix}")
    
    item_id = feat.get("id", "unknown")
    cloud = feat.get("properties", {}).get("eo:cloud_cover", "N/A")
    
    print(f"🆔 Item ID completo: {item_id}")
    print(f"☁️  Cloud cover: {cloud}%")
    
    return feat["assets"], found_prefix

def baixar_asset(assets, band, ano):
    if band not in assets:
        print(f"❌ asset '{band}' não disponível em {ano}")
        return None
    url = assets[band]["href"]
    out = f"{DIR}/{band}_{ano}.tif"
    if not os.path.exists(out):
        print("⬇️ Baixando:", url)
        img_bytes = requests.get(url).content
        with open(out, "wb") as f:
            f.write(img_bytes)
        print("✅ Salvo:", out)
    return out

def carregar_tif(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return img.astype(np.float32)

def calc_ndvi(red, nir):
    return (nir - red) / (nir + red + 1e-5)

def calc_bsi(swir, red, nir, blue):
    return (swir + red - nir - blue) / (swir + red + nir + blue + 1e-5)

def calc_ndbi(swir, nir):
    """
    Normalized Difference Built-up Index (NDBI)
    Identifica áreas urbanas/construídas
    Valores altos = área urbana (correlaciona com ilhas de calor)
    """
    return (swir - nir) / (swir + nir + 1e-5)

def calc_ndwi(green, nir):
    """
    Normalized Difference Water Index (NDWI)
    Identifica corpos d'água
    Valores altos = água (áreas frias)
    """
    return (green - nir) / (green + nir + 1e-5)

def calc_urban_heat_proxy(ndbi, ndvi, bsi):
    """
    Proxy para ilhas de calor urbanas (sem banda termal)
    Combina:
    - NDBI alto (área construída)
    - NDVI baixo (sem vegetação)
    - BSI alto (solo exposto/impermeabilizado)
    """
    # Normaliza cada índice para 0-1
    ndbi_norm = (ndbi - np.min(ndbi)) / (np.max(ndbi) - np.min(ndbi) + 1e-5)
    ndvi_inv = 1 - ((ndvi - np.min(ndvi)) / (np.max(ndvi) - np.min(ndvi) + 1e-5))
    bsi_norm = (bsi - np.min(bsi)) / (np.max(bsi) - np.min(bsi) + 1e-5)
    
    # Combina os índices (média ponderada)
    heat_proxy = (0.4 * ndbi_norm) + (0.3 * ndvi_inv) + (0.3 * bsi_norm)
    
    return heat_proxy

def colorir_mudanca(diff):
    """
    CORRIGIDO: Converte diferença de NDVI em mapa colorido
    - Vermelho: perda de vegetação (negativo)
    - Amarelo: mudança neutra
    - Verde: ganho de vegetação (positivo)
    """
    # Normaliza para -1 a +1
    d = diff.astype(np.float32)
    max_abs = np.max(np.abs(d))
    if max_abs > 0:
        d = d / max_abs
    
    h, w = d.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Define máscaras com threshold
    perda = d < -0.15      # Perda significativa
    neutro = (d >= -0.15) & (d <= 0.15)  # Pouca mudança
    ganho = d > 0.15       # Ganho significativo
    
    # BGR format (OpenCV)
    rgb[perda] = [0, 0, 255]      # Vermelho
    rgb[neutro] = [0, 255, 255]   # Amarelo
    rgb[ganho] = [0, 255, 0]      # Verde
    
    return rgb

def classificar_cobertura(ndvi, threshold=0.3):
    """
    Classifica pixels em floresta (1) ou não-floresta (0)
    """
    return (ndvi > threshold).astype(np.uint8)

# ================================
# PIPELINE PRINCIPAL
# ================================
resultados = {}
estatisticas = {
    "desmatamento": {},
    "solo_exposto": {},
    "temperatura": {}
}

print("\n" + "="*50)
print("🌳 ANÁLISE DE DESMATAMENTO E ILHAS DE CALOR")
print("="*50)

# ETAPA 1: Descobrir qual item está disponível em TODOS os anos
print("\n🔍 ETAPA 1: Identificando items disponíveis em todos os anos...")
items_por_ano = {}

for ano in YEARS:
    print(f"\n--- Ano {ano} ---")
    assets, item_prefix = buscar_item(ano, item_prefix=None)
    if item_prefix:
        items_por_ano[ano] = item_prefix

# Encontrar item comum
if items_por_ano:
    from collections import Counter
    item_counts = Counter(items_por_ano.values())
    print(f"\n📊 Resumo de items encontrados:")
    for item, count in item_counts.most_common():
        anos_com_item = [ano for ano, i in items_por_ano.items() if i == item]
        print(f"   • {item}: presente em {count} anos {anos_com_item}")
    
    # Selecionar item mais frequente
    item_mais_comum = item_counts.most_common(1)[0][0]
    
    # Verificar se está em todos os anos
    anos_faltantes = [ano for ano in YEARS if items_por_ano.get(ano) != item_mais_comum]
    
    if anos_faltantes:
        print(f"\n⚠️  AVISO: Item {item_mais_comum} não está disponível em: {anos_faltantes}")
        print(f"   Continuando apenas com anos disponíveis...")
        YEARS = [ano for ano in YEARS if ano not in anos_faltantes]
    
    ITEM_FIXO = item_mais_comum
    print(f"\n✅ ITEM SELECIONADO: {ITEM_FIXO}")
    print(f"   Este item será usado para anos: {YEARS}")
else:
    print("❌ Nenhum item encontrado. Verifique bbox e datas.")
    exit()

print("\n" + "="*50)
print("🔄 ETAPA 2: Processando dados com item fixo...")
print("="*50)

for ano in YEARS:
    print(f"\n{'='*50}")
    print(f" PROCESSANDO {ano} (ITEM: {ITEM_FIXO})")
    print(f"{'='*50}")
    
    # Buscar item usando prefixo fixo obrigatoriamente
    assets, item_prefix = buscar_item(ano, item_prefix=ITEM_FIXO)
    if not assets or item_prefix != ITEM_FIXO:
        print(f"⚠️ Pulando ano {ano} - item {ITEM_FIXO} não disponível")
        continue
    
    # Baixar bandas
    red_p = baixar_asset(assets, "red", ano)
    nir_p = baixar_asset(assets, "nir08", ano)
    blue_p = baixar_asset(assets, "blue", ano)
    green_p = baixar_asset(assets, "green", ano)
    swir_p = baixar_asset(assets, "swir16", ano)
    
    if not all([red_p, nir_p, blue_p, green_p, swir_p]):
        print(f"⚠️ Bandas faltando para {ano}, pulando...")
        continue
    
    # Carregar imagens
    red = carregar_tif(red_p)
    nir = carregar_tif(nir_p)
    blue = carregar_tif(blue_p)
    green = carregar_tif(green_p)
    swir = carregar_tif(swir_p)
    
    # NDVI (mantém valores float para cálculos)
    ndvi = calc_ndvi(red, nir)
    
    # BSI (Solo exposto)
    bsi = calc_bsi(swir, red, nir, blue)
    
    # NDBI (Áreas construídas/urbanas)
    ndbi = calc_ndbi(swir, nir)
    
    # NDWI (Corpos d'água)
    ndwi = calc_ndwi(green, nir)
    
    # Proxy de ilhas de calor (sem banda termal)
    heat_proxy = calc_urban_heat_proxy(ndbi, ndvi, bsi)
    
    # Classificação de floresta
    floresta = classificar_cobertura(ndvi, threshold=0.3)
    
    # Identificar áreas urbanas (NDBI alto + NDVI baixo)
    area_urbana = ((ndbi > 0.1) & (ndvi < 0.3)).astype(np.uint8)
    
    # Identificar ilhas de calor (heat_proxy acima do percentil 80)
    threshold_heat = np.percentile(heat_proxy, 80)
    ilhas_calor = (heat_proxy > threshold_heat).astype(np.uint8)
    
    # Ilhas de calor URBANAS (sobreposição)
    ilhas_calor_urbanas = (ilhas_calor & area_urbana).astype(np.uint8)
    
    # Calcular áreas
    total_pixels = floresta.size
    pixels_floresta = np.sum(floresta)
    pixels_solo_exposto = np.sum(bsi > 0.1)
    pixels_urbano = np.sum(area_urbana)
    pixels_ilhas_calor = np.sum(ilhas_calor_urbanas)
    
    area_total_km2 = calcular_area_km2(total_pixels)
    area_floresta_km2 = calcular_area_km2(pixels_floresta)
    area_solo_km2 = calcular_area_km2(pixels_solo_exposto)
    area_urbana_km2 = calcular_area_km2(pixels_urbano)
    area_calor_km2 = calcular_area_km2(pixels_ilhas_calor)
    
    # Armazenar estatísticas (converter para float nativo)
    estatisticas["desmatamento"][ano] = {
        "area_floresta_km2": float(round(area_floresta_km2, 2)),
        "percentual_floresta": float(round((pixels_floresta / total_pixels) * 100, 2))
    }
    
    estatisticas["solo_exposto"][ano] = {
        "area_solo_km2": float(round(area_solo_km2, 2)),
        "percentual_solo": float(round((pixels_solo_exposto / total_pixels) * 100, 2))
    }
    
    estatisticas["temperatura"][ano] = {
        "area_urbana_km2": float(round(area_urbana_km2, 2)),
        "area_ilhas_calor_km2": float(round(area_calor_km2, 2)),
        "intensidade_calor_media": float(round(np.mean(heat_proxy), 4)),
        "intensidade_calor_max": float(round(np.max(heat_proxy), 4))
    }
    
    # Salvar visualizações
    ndvi_norm = cv2.normalize(ndvi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(f"{DIR}/ndvi_{ano}.png", ndvi_norm)
    
    bsi_norm = cv2.normalize(bsi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(f"{DIR}/bsi_{ano}.png", bsi_norm)
    
    ndbi_norm = cv2.normalize(ndbi, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(f"{DIR}/ndbi_urbano_{ano}.png", ndbi_norm)
    
    cv2.imwrite(f"{DIR}/floresta_{ano}.png", floresta * 255)
    cv2.imwrite(f"{DIR}/area_urbana_{ano}.png", area_urbana * 255)
    
    # Mapas de calor (coloridos)
    heat_norm = cv2.normalize(heat_proxy, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_norm, cv2.COLORMAP_JET)
    cv2.imwrite(f"{DIR}/proxy_calor_{ano}.png", heat_color)
    cv2.imwrite(f"{DIR}/ilhas_calor_{ano}.png", ilhas_calor_urbanas * 255)
    
    # Armazenar para comparação temporal (IMPORTANTE: guardar valores FLOAT)
    resultados[ano] = {
        "ndvi": ndvi,
        "bsi": bsi,
        "ndbi": ndbi,
        "heat_proxy": heat_proxy,
        "floresta": floresta,
        "area_urbana": area_urbana
    }
    
    print(f"\n📊 ESTATÍSTICAS {ano}:")
    print(f"  🌲 Área de floresta: {area_floresta_km2:.2f} km²")
    print(f"  🏜️  Área solo exposto: {area_solo_km2:.2f} km²")
    print(f"  🏙️  Área urbana: {area_urbana_km2:.2f} km²")
    print(f"  🌡️  Ilhas de calor urbanas: {area_calor_km2:.2f} km²")

# ================================
# ANÁLISE TEMPORAL - DIFERENÇAS
# ================================
print("\n" + "="*50)
print("📈 ANÁLISE TEMPORAL")
print("="*50)

mudancas_anuais = []

for i in range(len(YEARS)-1):
    a1 = YEARS[i]
    a2 = YEARS[i+1]
    
    if a1 not in resultados or a2 not in resultados:
        continue
    
    print(f"\n🔍 Comparando {a1} → {a2}...")
    
    # CORRIGIDO: Usar valores FLOAT para diferença
    ndvi1 = resultados[a1]["ndvi"]
    ndvi2 = resultados[a2]["ndvi"]
    
    diff = ndvi2 - ndvi1  # Agora preserva o sinal!
    
    # Detectar desmatamento (perda significativa de NDVI)
    desmatamento = (diff < -0.2).astype(np.uint8)
    pixels_desmatados = np.sum(desmatamento)
    area_desmatada = calcular_area_km2(pixels_desmatados)
    
    mudancas_anuais.append({
        "periodo": f"{a1}-{a2}",
        "area_desmatada_km2": float(round(area_desmatada, 2))
    })
    
    print(f"  🚨 Área desmatada: {area_desmatada:.2f} km²")
    
    # Salvar mapas coloridos
    color = colorir_mudanca(diff)
    cv2.imwrite(f"{DIR}/mudanca_{a1}_{a2}_color.png", color)
    cv2.imwrite(f"{DIR}/desmatamento_{a1}_{a2}.png", desmatamento * 255)

# ================================
# DIFERENÇA GLOBAL (primeiro → último ano)
# ================================
if len(resultados) >= 2:
    primeiro_ano = min(resultados.keys())
    ultimo_ano = max(resultados.keys())
    
    print(f"\n{'='*50}")
    print(f"🌍 ANÁLISE GLOBAL: {primeiro_ano} → {ultimo_ano}")
    print(f"{'='*50}")
    
    ndvi_inicio = resultados[primeiro_ano]["ndvi"]
    ndvi_fim = resultados[ultimo_ano]["ndvi"]
    
    diff_global = ndvi_fim - ndvi_inicio
    
    desmatamento_global = (diff_global < -0.2).astype(np.uint8)
    area_desmatada_total = calcular_area_km2(np.sum(desmatamento_global))
    
    area_floresta_inicio = estatisticas["desmatamento"][primeiro_ano]["area_floresta_km2"]
    area_floresta_fim = estatisticas["desmatamento"][ultimo_ano]["area_floresta_km2"]
    perda_total = area_floresta_inicio - area_floresta_fim
    
    print(f"\n📊 RESULTADOS FINAIS:")
    print(f"  🌲 Floresta {primeiro_ano}: {area_floresta_inicio:.2f} km²")
    print(f"  🌲 Floresta {ultimo_ano}: {area_floresta_fim:.2f} km²")
    print(f"  🚨 Perda total: {perda_total:.2f} km²")
    print(f"  📉 Redução: {(perda_total/area_floresta_inicio)*100:.2f}%")
    
    # Salvar mapas
    color_global = colorir_mudanca(diff_global)
    cv2.imwrite(f"{DIR}/mudanca_{primeiro_ano}_{ultimo_ano}_color.png", color_global)
    cv2.imwrite(f"{DIR}/desmatamento_{primeiro_ano}_{ultimo_ano}.png", desmatamento_global * 255)
    
    # Atualizar relatório com anos dinâmicos
    resumo_global = {
        f"area_floresta_{primeiro_ano}_km2": float(area_floresta_inicio),
        f"area_floresta_{ultimo_ano}_km2": float(area_floresta_fim),
        "perda_total_km2": float(round(perda_total, 2)),
        "percentual_perda": float(round((perda_total/area_floresta_inicio)*100, 2))
    }
else:
    print("\n⚠️ Dados insuficientes para análise global (menos de 2 anos)")
    resumo_global = {}

# ================================
# SALVAR RELATÓRIO JSON
# ================================
relatorio = {
    "data_geracao": datetime.now().isoformat(),
    "area_estudo": "Cuiabá, Mato Grosso, Brasil",
    "bbox": BBOX_MT,
    "item_id": ITEM_FIXO,
    "anos_analisados": list(resultados.keys()),
    "resolucao_espacial_m": PIXEL_SIZE,
    "estatisticas_anuais": estatisticas,
    "mudancas_anuais": mudancas_anuais,
    "resumo_global": resumo_global
}

with open(f"{DIR}/relatorio.json", "w", encoding="utf-8") as f:
    json.dump(relatorio, f, indent=2, ensure_ascii=False)

print(f"\n✅ Relatório salvo: {DIR}/relatorio.json")

# ================================
# GERAR GRÁFICOS
# ================================
print("\n📊 Gerando gráficos...")

# Gráfico 1: Evolução da área de floresta
if estatisticas["desmatamento"]:
    anos_disponiveis = sorted(estatisticas["desmatamento"].keys())
    areas_floresta = [estatisticas["desmatamento"][ano]["area_floresta_km2"] 
                      for ano in anos_disponiveis]
    
    plt.figure(figsize=(10, 6))
    plt.plot(anos_disponiveis, areas_floresta, marker='o', linewidth=2, markersize=8)
    plt.title('Evolução da Área de Floresta - Cuiabá, MT', fontsize=14, fontweight='bold')
    plt.xlabel('Ano', fontsize=12)
    plt.ylabel('Área (km²)', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{DIR}/grafico_floresta.png", dpi=300)
    plt.close()

# Gráfico 2: Desmatamento anual
if mudancas_anuais:
    periodos = [m["periodo"] for m in mudancas_anuais]
    desmat = [m["area_desmatada_km2"] for m in mudancas_anuais]
    
    plt.figure(figsize=(10, 6))
    plt.bar(periodos, desmat, color='red', alpha=0.7)
    plt.title('Desmatamento Anual - Mato Grosso', fontsize=14, fontweight='bold')
    plt.xlabel('Período', fontsize=12)
    plt.ylabel('Área Desmatada (km²)', fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{DIR}/grafico_desmatamento.png", dpi=300)
    plt.close()

# Gráfico 3: Evolução urbana e ilhas de calor
if estatisticas["temperatura"]:
    anos_temp = sorted(estatisticas["temperatura"].keys())
    areas_urbanas = [estatisticas["temperatura"][ano]["area_urbana_km2"] for ano in anos_temp]
    areas_calor = [estatisticas["temperatura"][ano]["area_ilhas_calor_km2"] for ano in anos_temp]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Subplot 1: Área urbana
    ax1.plot(anos_temp, areas_urbanas, marker='o', linewidth=2, markersize=8, color='gray')
    plt.title('Evolução da Área Urbana - Cuiabá, MT', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Ano', fontsize=12)
    ax1.set_ylabel('Área Urbana (km²)', fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Subplot 2: Ilhas de calor
    ax2.plot(anos_temp, areas_calor, marker='o', linewidth=2, markersize=8, color='red')
    ax2.set_title('Evolução das Ilhas de Calor Urbanas', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Ano', fontsize=12)
    ax2.set_ylabel('Área com Calor Elevado (km²)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{DIR}/grafico_urbano_calor.png", dpi=300)
    plt.close()

print(f"\n{'='*50}")
print("✅ ANÁLISE COMPLETA FINALIZADA!")
print(f"{'='*50}")
print(f"\n📁 Resultados salvos em: {DIR}/")
print("\n📄 Arquivos gerados:")
print("  • relatorio.json - Estatísticas completas")
print("  • grafico_*.png - Gráficos de análise")
print("  • ndvi_*.png - Mapas de vegetação")
print("  • bsi_*.png - Mapas de solo exposto")
print("  • ndbi_urbano_*.png - Mapas de áreas construídas")
print("  • proxy_calor_*.png - Mapas de intensidade térmica (coloridos)")
print("  • ilhas_calor_*.png - Máscaras de ilhas de calor urbanas")
print("  • mudanca_*_color.png - Mapas coloridos de mudança")
print("  • desmatamento_*.png - Máscaras de desmatamento")
print("\n💡 Nota: Ilhas de calor calculadas usando proxy (NDBI+NDVI+BSI)")
print("   sem banda termal. Focado em áreas urbanas impermeabilizadas.")