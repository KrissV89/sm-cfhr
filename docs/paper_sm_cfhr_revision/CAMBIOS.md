# Revisión del paper según la guía del profesor (borrador para revisión manual)

Esta carpeta es una **copia** de `docs/paper_sm_cfhr/` (rama `docs/revision-estilo`) con las modificaciones
pedidas por el formato del profesor (`Presentación.pdf`: resumen e introducción) y por su guía de
metodología (`PaperMethodologyExample.pdf`). **La carpeta original no se tocó.** Nada está commiteado.

- Comparar con el original: `diff -ru docs/paper_sm_cfhr docs/paper_sm_cfhr_revision` (ya generado en `cambios.diff`, sin PDF).
- Compilar: `./compilar.sh main` y `./compilar.sh suplemento` (usa el LaTeX local, ver abajo).
- Estado de la compilación: `main.pdf` 30 páginas (original: 26), `suplemento.pdf` 13 páginas (original: 11);
  0 errores, 0 referencias o citas sin resolver, 0 `??`. Los tres `Overfull \hbox` que reporta el log ya existían en el original.
- Lo que está en rojo en el PDF (`\revisar{...}`) es una decisión o dato pendiente. Hay **1** marca. Borrar la macro antes de entregar.

## 1. Cambios de texto

| Archivo | Cambio | Motivo (guía) |
|---|---|---|
| `main.tex` | **Resumen** reescrito (~255 palabras, antes ~317): contexto → qué hace la literatura y su vacío → metodología propuesta → resultados (menos cifras) → aporte y significancia → cautelas. Macro `\revisar{}` y contador `algoritmo`. | Resumen: faltaban *metodologías de la literatura y vacíos* y *aporte y significancia*. |
| `01_introduccion.tex` | Frase explícita de **problema**; párrafo nuevo de **estado del arte y tres vacíos**; párrafo de enfoque acortado; párrafo de **objetivo y novedad**; **hoja de ruta** de secciones con `\ref`. | Introducción: faltaban estado del arte con vacíos, novedad y estructura del artículo. |
| `03_datos_eda.tex` | Párrafo **«Tipo de estudio»** (cuantitativo, retrospectivo, comparativo, datos observacionales, OOF congeladas). | Metodología: tipo de estudio. |
| `04_conjuntos_experimentales.tex` | Subsección **4.1 Formulación y notación** (tarea f: X→Y, pérdida, métrica) + **Tabla 1 de notación**; subsección final **4.5 Modelos de referencia y comparación justa**. | Guía 3.1, 3.2 y 3.5 (recuadro «Comparación justa»). |
| `05_modelo_sm_cfhr.tex` | Párrafo de **qué es nuevo y qué se reutiliza**; subsección **5.4** con **Algoritmo 1** (ajuste y predicción), **complejidad**, **número de parámetros** (p+1 = 8 u 18) y semilla/entorno. | Guía 3.3 y 3.4. |
| `07_protocolo_inferencia.tex` | Semilla global 2026 y hardware/versiones en el cuerpo (con puntero a S4); explicación de por qué **no hay media ± desviación estándar** y qué la sustituye; subsección propia **7.4 Diseño del estudio de ablación**. | Guía 3.4, 3.6 y 3.7. |
| `10_conclusiones_disponibilidad.tex` | Frase de disponibilidad con el **dashboard definitivo**: <https://dashboard-sm-cfhr.vercel.app/>. | Enlace a los resultados interactivos. |
| `08_resultados.tex` | Pie de la Fig. 4 con paneles (a)/(b) (el título salió de la figura). | Guía 3.9. |
| `suplemento.tex` | `width=\linewidth` en las 4 figuras regeneradas; pie de la Fig. S6 con (a)/(b). | Guía 3.9. |

Todas las cifras añadidas salen del propio paper o del repositorio: p = 7/17, 400 iteraciones y tolerancia 1e-7
(Tabla de configuración), O(np)/O(np+mp) (S1), semilla 2026 y Ryzen 7 8845HS/16 GB/Python 3.11.15 (S4),
rejilla de 4 configuraciones (§7), scikit-learn 1.9.0 (`requirements-lock.txt`).

### Correcciones a mis notas anteriores
- El **espacio de búsqueda del HPO sí estaba** en el cuerpo (§5.2: δ ∈ [0,5; 3,0], α_lin ∈ [1e-4; 1,0], α_meteo ∈ [1e-3; 10,0]). No hacía falta añadirlo.
- **Skill_RMSE sí existe** (definido en §7 frente a `MM30`); no falta una métrica escalada, aunque no hay MASE.

## 2. Figuras (guía 3.9)

Reglas aplicadas en `scripts/figstyle.py`: PDF vectorial desde Python; creada al **tamaño final**; sans-serif con fuentes incrustadas
(`pdf.fonttype 42`); texto **en inglés**; líneas ≥ 2 pt; cuadrícula tenue; leyenda sin marco; **sin título dentro de la figura** (va en `\caption`);
`width=\linewidth`; formas/hachurado además de color para escala de grises. Los diagramas tienen una **comprobación automática de que
el texto cabe en su caja** (a 12 pt).

**Anchos reales.** La guía supone 6,3 in. Este paper usa `\textwidth = 372 pt = 5,15 in` (texto principal) y el suplemento 6,3 in.
Las figuras del texto principal se crearon a 5,15 in y las del suplemento a 6,3 in. El alto útil de página es 7,65 in, así que las figuras apiladas se limitaron a ≈ 6 in.

### Regeneradas y verificadas (6)
`fig_sm_cfhr_arquitectura`, `fig_res_oof_rankings_y_fixed_hpo` (con datos reales, ver `scripts/data_snapshot/`),
`fig_huber_estructura`, `fig_validacion_anidada`, `fig_despliegue_multihorizonte`, `fig_pipeline_reproduccion`.

**Se corrigió además contenido que contradecía el alcance oficial:**
`fig_pipeline_reproduccion` decía «Inferencia y v3 / Equivalencia CF vs kWh» y «Cero datos sintéticos en modo confirmatorio»;
`fig_validacion_anidada` decía «Rejilla B (v3)». La campaña v3 está excluida y el estudio es retrospectivo, no confirmatorio.
Ahora dicen «Retrospective inference (v2.0.0)… D+1 ablations» y «Baselines: 4-configuration grid».

### Pendientes (14) — requieren datos que no están en esta máquina
| Figuras | Dónde | Estado |
|---|---|---|
| `eda_distribucion_fc`, `eda_rendimiento_especifico`, `eda_dependencia` | **texto principal** | Siguen en español, con título interno y de 7–9 in de ancho reducidas a ≈ 0,34–0,86 del ancho (texto efectivo ≈ 4–6 pt). **Es la prioridad.** |
| `eda_flujo_cohorte`, `eda_mapa_plantas`, `eda_cobertura_temporal`, `eda_horas_y_anomalos`, `eda_estacionalidad`, `eda_clima` | suplemento | Igual. Necesitan `base_generacion_clima/base_planta_dia.csv`. |
| `fig_res_oof_planta_y_grupos`, `fig_res_oof_ablaciones_y_conformal` | texto principal | **Script ya reestilizado** en `generate_oof_figures.py` y probado con datos sintéticos (solo layout). Falta ejecutarlo con `resultados/` reales; el PDF de esta carpeta sigue siendo el antiguo. |
| `fig_res_oof_real_vs_pred_{d1,rec,dir}` | texto principal | Copias de PDF «congelados» generados fuera del script. Hay que regenerarlos con el mismo estilo en el proceso que los produce. |

Para los 9 de EDA: `import figstyle as fs; fs.apply_style()`, crear a `fs.MAIN_W` o `fs.SUPP_W`, traducir rótulos, quitar `set_title`, `lw ≥ 2`.
En `eda_flujo_cohorte` los conteos de la cohorte están escritos a mano en el script (30 964 → 19 685 → 13 651 → 12 756).

### Desviaciones respecto a la guía
- Latin Modern Sans no está instalada: se usa DejaVu Sans, que la guía admite como alternativa.
- Los pies de figura siguen en español (el paper está en español); solo el texto *dentro* de la figura está en inglés.

## 3. A validar con Enma antes de entregar
1. **Versión de `xgboost`** (marca roja en §4.5): no figura en `requirements-lock.txt` y la guía pide «versión de cada baseline».
2. **«Rejilla de 4 configuraciones»**: §7 ya lo afirmaba, pero conviene confirmar que aplica a *todas* las referencias con hiperparámetros (`MM30` no tiene). Ver `GRIDS` en `scripts/evaluacion/produccion_intraplanta.py`.
3. **«Presupuesto no idéntico»** (§4.5): se declara explícitamente que Fixed (B=0) no busca y las referencias tienen 4 configuraciones; los valores fijos de Fixed se definieron tras inspeccionar el panel (se remite a §1). Revisar que ese tono guste a ambos.
4. **Novedad (criterio de Enma, 2026-11-30):** lo nuevo es la **combinación** de piezas conocidas en un solo estimador convexo, con el **factor de capacidad dentro del modelo** (autocontenido); los teoremas son resultados establecidos de la teoría convexa y la estimación M, demostrados en sus propias fuentes. Se ajustó la introducción en consecuencia: «estimador convexo y autocontenido, que incorpora la normalización causal por capacidad dentro del modelo» y la contribución (2) «instancia resultados establecidos… y su verificación formal en Lean 4». §5 y §6 ya lo decían así. El dashboard usa el mismo encuadre (pregunta P13). Enma debe confirmar la redacción.
5. **Vacíos (i) y (iii)** de la introducción y la frase de **novedad**: están apoyados en lo que ya decía §2 (Pico et al., Yang et al., Bloomfield, Hampel), pero son afirmaciones de originalidad; confirmar contra `INFORME_AUDITORIA_BIBLIOGRAFICA_ORIGINALIDAD.md`.
6. **Resumen**: la frase «de bajo coste computacional» se apoya en 499,75 s (Fixed, 28 escenarios); «asociación favorable» mantiene el lenguaje retrospectivo del paper.
7. **Longitud**: +4 páginas en el principal y +2 en el suplemento (tabla de notación, algoritmo, introducción más larga y figuras ahora más altas). Si hay límite de páginas, candidatos a recortar: Tabla 1, párrafo de la 4.5, o pasar el Algoritmo 1 al suplemento.
8. **Extensión de metodología**: la guía dice 3 500 palabras (p. 1) y 2 500 (lista de verificación, p. 6). Con los añadidos, §3–§7 suman unas 2 900 palabras de prosa (conteo aproximado). Cumple 3 500; **supera 2 500**. Preguntar al profesor cuál vale, o mover §3.2 (EDA) y §6 (demostraciones) al apéndice como sugiere la guía.
9. **No se tocó**: reorganizar/acortar §7 (≈ 900 palabras, el doble del presupuesto de la guía), mover §6 al apéndice, ni el generador del notebook (`generar_notebook_ashr.py`, línea 233).

## 4. Entorno LaTeX local (instalado en esta sesión)

No había `pdflatex` ni `sudo`. Se instaló **TinyTeX v2026.11** (TeX Live 2026) fuera del repositorio, en `~/.local/share/smcfhr-tools/`, y `.tools` en la raíz del repo es un enlace a esa carpeta (ignorado por git).
Dos particularidades:
- `tlmgr` falla con espacios en la ruta («PROYECTO FINAL»), por eso la instalación real vive fuera del proyecto.
- Fedora separa módulos core de Perl; se extrajeron los RPM oficiales necesarios en `~/.local/share/smcfhr-tools/perl5/` y `env.sh` define `PERL5LIB`. **`latexmk` no funciona** (necesita `sigtrap.pm`); `compilar.sh` usa la secuencia `pdflatex → bibtex → pdflatex ×2`.
- Paquetes añadidos: `babel-spanish`, `hyphen-spanish`, `ncctools` (da `manyfoot.sty`). Repositorio de paquetes: CTAN.
- Python para las figuras: `~/.local/share/smcfhr-tools/pyenv` (matplotlib 3.11, numpy, pandas). Ejecutar: `cd scripts && ~/.local/share/smcfhr-tools/pyenv/bin/python generate_conceptual_figures.py`.

Para usar el LaTeX en otra terminal: `source ~/.local/share/smcfhr-tools/env.sh`.

## 5. Archivos nuevos o modificados en esta carpeta
`CAMBIOS.md`, `cambios.diff`, `compilar.sh`, `main.pdf`, `suplemento.pdf` (recompilados), `scripts/figstyle.py`,
`scripts/generate_conceptual_figures.py`, `scripts/generate_oof_figures.py`, `scripts/data_snapshot/*.csv`
(copia de `dashboard-nuevo/data/fuente/37_…` y `38_…`) y las 6 figuras regeneradas.

## 6. Revisión final de AI slop (paper y notebooks)

**Método:** escaneo de patrones en español (metadiscurso, intensificadores, adjetivos vacíos, cierres genéricos, «no X sino Y», verbos pomposos, conectores, guiones largos) más lectura completa del texto de los notebooks. Los notebooks se leyeron **sin ejecutarlos ni modificarlos**.

**Paper — resultado:** muy limpio (casi 0 hallazgos por cada 1 000 palabras; 4 guiones largos en todo el cuerpo). Se corrigieron los pocos casos reales, incluido uno mío:
- §4.5: «…no es idéntico, y conviene explicitarlo» → «…no es idéntico.»
- §1: «la novedad no está en cada componente… sino en combinarlos» → «Huber, MAD, L2 y L-BFGS-B son técnicas establecidas; lo nuevo es combinarlas…».
- §7 y §8: «constituye» → «es»; §10 y suplemento: «reproducción integral» → «completa»; apéndice C: se quitó «claramente».
- No se tocó el lenguaje matemático («Claramente» en un ejemplo de la demostración, «Asimismo», «robusta» como término técnico).
- Sigue pendiente (decisión de los autores): partir las frases de más de 100 palabras (p. ej. §4.3, §6 y §8) y acortar el resumen.

**Notebooks — resultado:** también limpios. **No se editaron**: son artefactos ejecutados (5,7 MB), el generador y el notebook deben mantenerse sincronizados, y `docs/auditoria_preflight_final/MANIFIESTO_PREFLIGHT.json` fija un SHA-256 del notebook (que, además, **ya no coincide** con el archivo actual). Cambios opcionales, para hacerlos en `scripts/evaluacion/generar_notebook_ashr.py` y regenerar:
1. `evaluacion_cientifica_ashr_oof.ipynb`, celda 3: «el estado criptográfico del manifiesto OOF» → «el hash del manifiesto OOF».
2. Celda 18: «separando explícitamente» → «distinguiendo».
3. «sin datasets externos» aparece tres veces (celdas 1, 24 y 28). El test exige la frase: conservarla en el Capítulo 8 y quitarla de la celda 24; en el punto 4 del Capítulo 8, «la ausencia de conjuntos externos (sin datasets externos)» es tautología.
4. Celda 28, punto 2: una sola frase de ≈ 150 palabras; partirla en dos.
5. Decimales mezclados (`0.7%` en código, `0{,}05` en LaTeX).
6. Celda 1: la etiqueta de paquete `v3.0.0` puede confundirse con la campaña v3, que está excluida; aclararlo.
7. `auditoria_inferencia_estadistica.ipynb`, celda 8: «y especialmente en» (menor).
