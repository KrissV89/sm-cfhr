"""Inserta la lectura de cada figura en los cuadernos de notebooks/actuales.

Cada lectura es una celda Markdown con la etiqueta ``lectura-grafica`` que va
justo después de la celda de código que dibuja la figura. El script es
idempotente: borra las lecturas anteriores y las vuelve a insertar, así que se
puede ejecutar de nuevo después de regenerar un cuaderno.

Uso:
    python scripts/evaluacion/lecturas_graficas.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat

RAIZ = Path(__file__).resolve().parents[2]
CUADERNOS = RAIZ / "notebooks" / "actuales"
ETIQUETA = "lectura-grafica"
TITULO = "**Lectura de la figura.** "

# (texto único en el código de la celda que dibuja la figura, lectura)
LECTURAS: dict[str, list[tuple[str, str]]] = {
    "01_analisis_exploratorio_datos.ipynb": [
        ("build_cohort_reconciliation(", (
            "Observamos que de los 30 964 registros recurso-día que publica XM llegamos a un panel de "
            "12 756 planta-días: la mayor pérdida está en el primer filtro (capacidad neta y energía mayores "
            "que cero), que deja 19 685, y en la verificación de coordenadas y FC ≤ 1,05, que deja 13 651. "
            "Del panel solo excluimos 31 días incompletos (≤ 6 horas reportadas), de modo que la cohorte útil "
            "queda en 12 725 planta-días de 17 plantas y 7 grupos.")),
        ("display(group_tbl)", (
            "Observamos que las 17 plantas forman 7 zonas bien separadas. La zona 6 reúne 6 plantas en la "
            "costa Caribe (latitud 10,5°–10,8°); la zona 7 tiene una sola "
            "planta, aislada en el oriente (cerca de 6,7° N, 71,4° O). Por eso, en la validación "
            "espaciotemporal, predecir la zona 7 es el caso más difícil: no hay ninguna planta vecina de la "
            "que aprender.")),
        ("make_cobertura_y_horas", (
            "Observamos que las series tienen longitudes muy distintas: 3EDL y 3EFY cubren 1 032 días desde "
            "enero de 2024, mientras 5F43 solo tiene 251 días desde febrero de 2026. 3IRX tiene un hueco "
            "hacia octubre de 2025. Esta entrada escalonada es la razón por la que el error se promedia por "
            "planta (MAE_macro): con el promedio simple, las plantas con más días pesarían más.")),
        ("q05, q25, q50, q75, q95", (
            "Observamos que el factor de capacidad diario se concentra alrededor de 0,25 (mediana 0,250; la "
            "mitad central de los días entre 0,203 y 0,295), con una cola ligera hacia valores bajos "
            "(asimetría −0,25) que corresponde a días nublados. Por planta, la mediana va de cerca de 0,19 "
            "(3IQA) a cerca de 0,31 (EPFV). Esa diferencia de nivel entre plantas es estable, y es lo que el "
            "modelo aprende de la historia de cada planta (cf30).")),
        ("detect_capacity_steps", (
            "Observamos que la capacidad instalada va de 9,8 MW a 388 MW (39,6 veces) y que la generación "
            "diaria crece en proporción casi exacta con ella (panel a, escala log-log). Esto justifica "
            "trabajar en factor de capacidad: el tamaño de la planta deja de dominar el error. El panel b "
            "muestra 7 ampliaciones en 6 plantas; la mayoría son pequeñas (1 %–5 %, en septiembre y octubre "
            "de 2026), y las dos grandes son 3HF5 (+11,1 % en diciembre de 2024) y TPUY (83 → 100 MW, "
            "+20,5 %, al final del periodo). Como normalizamos con la capacidad del día de origen, después "
            "de una ampliación el modelo tiende a subestimar mientras la historia de la planta no se "
            "actualiza; lo declaramos como limitación.")),
        ("audit_incomplete_and_anomalies", (
            "Observamos que el 94,9 % de los planta-días reporta entre 12 y 14 horas, como se espera en "
            "Colombia. Los 31 días con 6 horas o menos (en rojo) tienen un FC mediano de 0,013, así que son "
            "días de reporte incompleto y no días de baja producción: por eso los excluimos. En el diagrama "
            "de rendimiento específico quedan 39 días por debajo de 0,3 (cruces rojas) y 446 días por encima "
            "de 1,5, concentrados en 5F43 (17,93 % de sus días) y en 3EDL/3EFY (8,33 %). No los borramos: "
            "son menos del 1 % del panel en el caso de los bajos, y la pérdida de Huber del modelo está "
            "pensada para limitar su peso.")),
        ("compute_irradiation_and_forecast_relations", (
            "Observamos tres cosas. Primero, la irradiación es la variable más ligada al FC (r = 0,64 con la "
            "irradiación inclinada a 10°), pero las diferencias de nivel entre plantas no se explican por su "
            "irradiación media (ρ = −0,10 entre medianas), sino por características propias de cada planta. "
            "Segundo, el pronóstico D+1 sigue bien a la irradiación observada (r = 0,76). Tercero, el "
            "pronóstico GEFSv12 se degrada rápido con el horizonte: su correlación con el FC baja de 0,47 a "
            "un día a 0,39 a 7 días, 0,24 a 14 y 0,17 a 21. Por eso esperamos que el clima ayude mucho en "
            "D+1 y cada vez menos a 21 y 28 días.")),
        ("cal_month = (", (
            "Observamos que no hay una tendencia de largo plazo en el FC: la mediana mensual entre plantas "
            "se mueve entre 0,21 y 0,29 sin subir ni bajar de forma sostenida (el punto de enero de 2024, "
            "0,355, corresponde solo a 3EDL y 3EFY). Sí hay estacionalidad: por mes calendario, el FC medio "
            "más alto es el de marzo (0,266) y el más bajo el de noviembre (0,227), que coincide con la "
            "temporada de lluvias. El mapa de calor muestra además que el orden entre plantas se mantiene "
            "mes a mes.")),
        ('pairs_df = dep_res["pares_espaciales"]', (
            "Observamos que la memoria del FC diario es corta: la autocorrelación mediana es de 0,33 a un "
            "día, baja a cerca de 0,17 a dos días y queda por debajo de 0,10 desde el quinto día. Por eso el "
            "valor de ayer sirve poco para pronosticar a 7 o 28 días y el modelo se apoya en promedios de 30 "
            "días. Entre plantas, la correlación cae con la distancia: dentro de una misma zona la mediana "
            "es 0,78 (de 0,57 a 0,99) y entre zonas distintas es 0,31 (de 0,06 a 0,68). Esto confirma que "
            "agrupar a menos de 100 km separa bien las zonas y que la validación espaciotemporal, que deja "
            "fuera zonas completas, es una prueba exigente.")),
        ("compute_meteorological_summary", (
            "Observamos un clima tropical sin extremos: irradiación horizontal mediana de 5,65 kWh/m²/día, "
            "temperatura mediana de 27,3 °C (con un grupo pequeño de días alrededor de 20–22 °C), humedad "
            "mediana de 81,5 % y viento débil (1,87 m/s). La nubosidad diurna es alta (mediana 87,4 %) y se "
            "acumula en 100 %, por lo que separa mal los días: la irradiación es mejor predictor. En el "
            "panel f, best-match y ERA5 coinciden en promedio, pero ERA5 tiene más dispersión y una mediana "
            "algo menor (5,49 frente a 5,65 kWh/m²/día).")),
    ],
    "02_entrenamiento_y_protocolo_oof.ipynb": [
        ("Cobertura comun alineada por escenario", (
            "En el esquema observamos que cada partición entrena solo con fechas anteriores a las de "
            "validación y deja una brecha entre ambas: 30 días en D+1, 7 en recursivo y 14 en directo. Así "
            "ningún dato del periodo evaluado entra al ajuste. En la cobertura vemos que los escenarios D+1 "
            "tienen unas 4 300 observaciones alineadas y los recursivos entre 10 800 y 12 000, mientras los "
            "directos bajan de unas 1 650 (7 días) a unas 330 (28 días), porque cada observación es una "
            "ventana completa sin solapamiento. Las conclusiones en los directos largos descansan, entonces, "
            "en muchos menos datos.")),
        ("Coste computacional por escenario", (
            "Observamos que la configuración fija cuesta 941 segundos de cómputo acumulado en total, frente "
            "a 348 929 segundos de Optuna (unas 97 horas): la razón mediana por escenario es de 354 veces, y "
            "en los recursivos supera las 450 veces. En la curva de aprendizaje, el error en CF baja de 0,28 "
            "con el 10 % de los datos a 0,045 con el 25 % y se estabiliza en 0,035 desde el 50 %: con la "
            "mitad del historial el modelo ya rinde igual que con todo. El tiempo de ajuste se mantiene entre "
            "16 y 20 milisegundos entre 700 y 7 000 observaciones.")),
        ("Distribucion de hiperparametros elegidos", (
            "En la convergencia observamos que Optuna mejora su error interno sobre todo en los primeros "
            "ensayos: la mejora mediana frente al primer ensayo es de −2,4 % en el tercero, −4,0 % en el "
            "décimo y −5,0 % en el vigésimo quinto. En las distribuciones vemos que los valores elegidos no "
            "se concentran en un óptimo: δ se acumula en su límite inferior (0,5), α_lin en su límite "
            "superior (1) y α_meteo tiene su moda en 1, lejos de los valores fijos (1,35; 0,01; 0,1). La sensibilidad explica por qué "
            "esto importa poco: mover δ de 0,5 a 3 cambia el MAE en CF de 0,03481 a 0,03496 (0,4 %), y "
            "α_lin y α_meteo solo empeoran el error cuando llegan a 1 o más. Los valores fijos están en la "
            "zona plana, de modo que buscar hiperparámetros por escenario aporta poco.")),
        ("tabla_ablaciones.csv", (
            "En la ablación observamos que el único componente que cambia el resultado es la normalización "
            "por capacidad: sin ella el MAE sube de 60,6 a 270,0 MWh/día (4,45 veces). Quitar la pérdida "
            "de Huber, la penalización estructurada, la monotonía o cambiar la escala deja el error entre "
            "60,6 y 60,8 MWh/día. En la prueba de robustez, el ajuste L2 pasa de 0,03496 a 0,03749 de MAE en "
            "CF cuando contaminamos el 10 % de los datos con atípicos, mientras Huber se mantiene en "
            "0,03491. Huber, por tanto, no mejora el caso limpio, pero protege frente a días anómalos como "
            "los que vimos en el análisis exploratorio.")),
        ("Rango medio por suite experimental", (
            "Observamos que la configuración fija gana a la optimizada en 19 de 28 escenarios. Las 9 "
            "victorias de HPO son todas intraplanta; las más grandes están en DirectoSinClima_intraplanta "
            "a 21 y 28 días (cerca de −13 %), justo donde la versión fija pierde frente a k-NN. En rango "
            "medio sobre 23 modelos, la fija queda mejor en las cuatro suites; la mayor diferencia está en "
            "D+1 (4,25 frente a 6,25) y en recursivo con clima (1,50 frente a 3,12). Por eso adoptamos la "
            "configuración fija como modelo principal.")),
    ],
    "auditoria_inferencia_estadistica.ipynb": [
        ("Plantas con cambios temporales de capacidad instalada", (
            "En la serie D+1 de GYPO, la planta más grande, observamos que SM-CFHR-Fixed y SM-CFHR-HPO "
            "siguen el nivel y la estacionalidad de la generación, pero no anticipan las caídas bruscas de "
            "un día (por ejemplo, el mínimo cercano a 300 MWh en junio de 2026): esas caídas vienen de "
            "eventos que el pronóstico meteorológico no captura. En el recursivo a 28 días, ni SM-CFHR ni "
            "Lasso alcanzan el mínimo de noviembre de 2025 (1 530 MWh/día observados). En el directo "
            "intraplanta sin clima, el caso desfavorable, SM-CFHR sobreestima entre julio y octubre de 2025 "
            "(66 frente a 58 GWh) y subestima en diciembre de 2025 (39,6 frente a 52 GWh), mientras k-NN "
            "sigue mejor esos cambios. En los dos últimos paneles vemos que el error en CF de los directos es "
            "menor porque es un error del total acumulado, y que no crece con el tamaño de "
            "la planta: el mayor es el de 5F43 (0,064), la planta más pequeña y con la serie más corta.")),
        ("supera las tres pruebas en", (
            "Observamos que la superioridad demostrada se limita a un bloque: los 5 escenarios "
            "espaciotemporales con clima (D1_espaciotemporal_cinco_variables y RecGEFSv12_espaciotemporal a "
            "7, 14, 21 y 28 días) son los únicos verdes en las tres columnas, y en 3 de ellos SM-CFHR es el "
            "único modelo que sobrevive al MCS. En los otros 23 escenarios la columna DM-HLN está en rojo: "
            "SM-CFHR puede tener menor error, pero la diferencia no es significativa tras Holm. Cuatro "
            "escenarios fallan además el SPA (alguna referencia es mejor) y solo "
            "D1_intraplanta_cinco_variables queda fuera del conjunto de mejores modelos del MCS.")),
    ],
    "evaluacion_cientifica_ashr_oof.ipynb": [
        ("HPO_TRIALS_DIR.glob", (
            "Observamos que en los 14 552 estudios de Optuna la mejora mediana sobre el primer ensayo llega "
            "a −5,0 % al ensayo 25 y casi no cambia desde el ensayo 15, con una banda intercuartílica de "
            "−1,9 % a −16,7 %. Esa mejora es sobre el error interno de ajuste, no fuera de muestra. En el "
            "esquema de particiones vemos que todas las ventanas de validación quedan después del "
            "entrenamiento, con brechas de 7 a 30 días según la suite.")),
        ("ranking_bibliotecas_only.csv", (
            "Observamos que, entre los 10 modelos, SM-CFHR-Fixed tiene el mejor rango medio (1,64), seguido "
            "de BayesianRidge (3,29), Lasso (3,75) y Ridge (3,96); los modelos de árboles y k-NN quedan "
            "entre 4,96 y 9,11. En los enfrentamientos uno a uno, SM-CFHR tiene menor MAE_macro que "
            "DecisionTree en 28 de 28 escenarios, que los demás modelos de árboles y Ridge en 27, y que "
            "BayesianRidge, su rival más cercano, en 23. Son victorias descriptivas: la significancia se "
            "evalúa en el capítulo 4.")),
        ('ped_figs["P02"]', (
            "Observamos que casi todo el mapa es azul (SM-CFHR con menor error). Las ventajas grandes, de "
            "−40 % a −73 %, están frente a los modelos no lineales en los escenarios espaciotemporales; "
            "frente a los lineales (BayesianRidge, Lasso, Ridge) las diferencias son pequeñas, salvo en "
            "D1_ET_5var y RecGEFSv12_ET, donde rondan −11 % a −22 %. Las casillas rojas se concentran en "
            "DirSinClima_IP a 14, 21 y 28 días, sobre todo frente a k-NN (+7,4 %, +22,7 % y +24,2 %) y SVR "
            "(+15,1 % a 21 días), y en RecGEFSv12_IP frente a BayesianRidge (+0,7 % a +1,8 %).")),
        ('ped_figs["P03"]', (
            "Observamos que SM-CFHR-Fixed tiene menor MAE_macro que la mejor biblioteca en 18 de 28 "
            "escenarios (barras verdes) y mayor en 10 (barras rojas). Las cinco ventajas más grandes son "
            "las espaciotemporales con clima: −22,2 % en D1 y entre −10,7 % y −13,4 % en RecGEFSv12 a 7–28 "
            "días; con el análisis v2 de la auditoría, las cinco son significativas tras Holm (en esta "
            "figura, que usa el protocolo original, el asterisco aparece solo en dos). Las otras 13 "
            "ventajas están entre −4,6 % y 0 %. De las 10 desventajas, 9 son intraplanta; tres son grandes "
            "y todas frente a k-NN en DirSinClima_IP (+7,4 %, +22,7 % y +24,2 %), ninguna significativa.")),
        ('ped_figs["P04"]', (
            "Observamos que en los escenarios diarios y recursivos los puntos intraplanta (morados) caen "
            "casi sobre la diagonal: SM-CFHR y la mejor biblioteca empatan. Los puntos espaciotemporales "
            "(verdes) quedan por debajo, y el más alejado es D1_ET_5var (unos 60 frente a 77 MWh). En los "
            "directos acumulados, los espaciotemporales siguen en la diagonal o por debajo, pero dos "
            "intraplanta quedan claramente por encima (unos 1 140 frente a 920 y 890 frente a 730 MWh): "
            "son los casos en que pierde frente a k-NN.")),
        ('ped_figs["P05"]', (
            "Observamos que el error de SM-CFHR-Fixed casi no crece con el horizonte (de unos 69 MWh/día en "
            "D+1 a unos 67–68 entre 7 y 21 días) y que queda por debajo de la mejor biblioteca en D+1, 7 y 14 "
            "días. Por suite, la ventaja media está en los regímenes espaciotemporales con clima (−11,3 % en "
            "D+1 y −11,8 % en recursivo con clima). La desventaja media está en directo sin clima "
            "intraplanta (+13,3 %); ahí HPO la reduce a cerca de +4 %, pero no la elimina.")),
        ('ped_figs["P06"]', (
            "Observamos los intervalos de confianza al 95 % de la diferencia de error. En este gráfico, con "
            "el protocolo original v1.0.3, solo D1_ET_5var y RecGEFSv12_ET_7d tienen el intervalo entero a "
            "la izquierda de cero y cumplen T_eff ≥ 2H; los otros tres espaciotemporales con clima también "
            "quedan a la izquierda, pero en gris, porque ese protocolo los excluye por tener pocas series "
            "efectivas. En los intraplanta los intervalos cruzan cero o quedan ligeramente a la derecha. En "
            "los directos acumulados, DirSinClima_IP a 21 y 28 días quedan a la derecha de cero (SM-CFHR "
            "peor), también en gris.")),
        ('ped_figs["P07"]', (
            "En el panel izquierdo observamos que solo dos escenarios combinan un efecto grande a favor y un "
            "p-valor muy pequeño: D1_ET_5var (dz cercano a −0,9) y RecGEFSv12_ET_7d (dz cercano a −0,65). "
            "En los escenarios en que SM-CFHR pierde (rojos, dz entre 0 y 0,3) "
            "el efecto es pequeño y ninguno es significativo tras Holm. En el "
            "panel derecho, SM-CFHR sobrevive al MCS entre los 23 modelos en todos los escenarios salvo "
            "D1_intraplanta_cinco_variables. La lectura consolidada con el análisis v2 (las tres pruebas por "
            "escenario) está en la sección 5 de la auditoría estadística.")),
        ("intra_por_planta_capacidad_corregido", (
            "Observamos que el error absoluto crece con la capacidad (GYPO, de 371 MW, tiene el mayor), "
            "pero el error normalizado se mantiene entre 2,46 % y 5,49 % de la capacidad diaria, y "
            "SM-CFHR supera a Lasso en las 17 plantas en D1_ET_5var; las diferencias más grandes están en "
            "5F43 (5,5 % frente a 14,2 %), 3EDL, 3K8E y 3K8C. Por bloques temporales, el error sube de "
            "3,08 % en D1 a 3,36 % en D2 y 3,95 % en D3, lo que indica deriva en la flota. Por estrategia, "
            "el recursivo con GEFSv12 tiene menos error que el recursivo sin clima en todos los horizontes "
            "(75 frente a 83 MWh/día a 7 días), aunque la ventaja se reduce a 28 días; la curva del directo "
            "no se compara de forma directa, porque es un error del total dividido por H. En D+1, los "
            "errores diarios con clima tienen una mediana cercana a 2,8 % de la capacidad, frente a 3,6 % "
            "sin clima.")),
        ("inter_grupo_et_vs_ip_pareado", (
            "Observamos que predecir una planta de una zona no vista (ET) da un error parecido al de "
            "predecirla con su propia historia (IP) en los grupos 1 a 6: entre 2,9 % y 4,6 % de la "
            "capacidad en ambos casos. El grupo 7, de una sola planta y 91 pares, es la excepción: 6,2 % "
            "en ET y 11,7 % en IP, porque tiene muy poca historia propia. Frente a las 9 bibliotecas, "
            "SM-CFHR queda primero en 5 de los 7 grupos, segundo en el grupo 2 y tercero en el grupo 5.")),
        ("comparacion_fixed_vs_hpo.csv", (
            "Observamos que HPO solo mejora a Fixed en 9 de 28 escenarios, todos intraplanta, y que sus "
            "mayores ganancias (cerca de −13 %) están en DirSinClima_IP a 21 y 28 días. Los valores que "
            "elige Optuna están dispersos y los valores fijos caen dentro de su rango. En coste, Fixed "
            "logra 18 de 28 victorias frente a la mejor biblioteca en 8,3 minutos de pared y 2,07 GB, y HPO "
            "13 de 28 en 492,5 minutos y 4,20 GB (con distinto número de workers). El benchmark de "
            "paralelismo muestra que pasar de 8 a 12 workers solo sube el rendimiento de 41,1 a 45,5 "
            "unidades por minuto.")),
    ],
}


def _es_lectura(celda) -> bool:
    return ETIQUETA in celda.get("metadata", {}).get("tags", [])


def aplicar(nombre: str, lecturas: list[tuple[str, str]]) -> int:
    ruta = CUADERNOS / nombre
    nb = nbformat.read(ruta, as_version=4)
    celdas = [c for c in nb.cells if not _es_lectura(c)]
    for n, (ancla, texto) in enumerate(lecturas, 1):
        idx = [i for i, c in enumerate(celdas) if c.cell_type == "code" and ancla in c.source]
        if len(idx) != 1:
            raise SystemExit(f"{nombre}: el ancla {ancla!r} aparece en {len(idx)} celdas; debe ser una")
        nueva = nbformat.v4.new_markdown_cell(TITULO + texto, metadata={"tags": [ETIQUETA]})
        nueva["id"] = f"lectura-grafica-{n:02d}"  # id fijo: sin ruido en git al regenerar
        celdas.insert(idx[0] + 1, nueva)
    nb.cells = celdas
    nbformat.write(nb, ruta)
    return len(lecturas)


if __name__ == "__main__":
    for archivo, lista in LECTURAS.items():
        print(f"{archivo}: {aplicar(archivo, lista)} lecturas")
