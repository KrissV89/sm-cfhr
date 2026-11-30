# Contexto para el agente: revisión del paper según la guía del profesor

Léelo completo antes de tocar nada en esta carpeta. Orden de lectura: este archivo → `LEEME.md` (guía humana, con el prompt de arranque y los comandos para integrar al paper oficial) → `CAMBIOS.md` (detalle de cada cambio, validaciones pendientes y revisión de AI slop) → `cambios.diff` (diff contra el original).

## Qué es esto
`docs/paper_sm_cfhr_revision/` es una **copia de trabajo** de `docs/paper_sm_cfhr/` (estado de la rama `docs/revision-estilo`) con modificaciones para cumplir el formato que dio el profesor de Seminario de Profundización 2:
1. **Resumen** con cinco elementos: contexto, metodologías de la literatura y vacíos, metodología propuesta, resultados, conclusiones/aporte/significancia.
2. **Introducción** con seis componentes: contexto y motivación, definición del problema, estado del arte breve con vacíos, objetivo y contribución (qué es nuevo), enfoque, estructura del artículo.
3. **Metodología** (guía de redacción): tipo de estudio, variables y fuentes; formulación y notación; datos y preprocesamiento sin fuga; modelo con ecuaciones, diagrama, pseudocódigo y complejidad; entrenamiento (semillas, hardware); baselines con comparación justa; protocolo de evaluación; diseño de ablación; disponibilidad.
4. **Figuras**: PDF vectorial generado desde Python, creado al tamaño final de impresión, texto en inglés, sans-serif ≥ 12 pt, líneas ≥ 2 pt, sin título dentro de la figura (va en `\caption`), `width=\linewidth`.

La carpeta original **no se modificó**. Cuando los autores aprueben, los cambios se integran en `docs/paper_sm_cfhr/` y se recompilan los PDF.

## Alcance científico (no lo cambies)
- Alcance oficial: protocolo congelado **v1.0.3** (OOF) + análisis retrospectivo **v2.0.0** + auditoría F01–F22. La campaña **v3** (equivalencia CF/ablación) queda **excluida**.
- El estudio es **retrospectivo, no confirmatorio**. No declarar superioridad algorítmica universal ni validación prospectiva.
- Las 22 referencias operan en energía bruta (kWh) y SM-CFHR en factor de capacidad: se comparan **sistemas completos**, no algoritmos aislados.
- No inventar cifras. Toda cifra nueva debe salir del paper, del suplemento, de `requirements-lock.txt` o de las tablas OOF. Los números de referencia: rango medio 2,93/23 (kWh) y 4,00/23 (CF); 18/28 y 16/28 victorias frente a `Mejor_Bib`; Fixed gana a HPO en 19/28 con coste 59× menor; ET con clima 5/5 tras Holm (p ≤ 5,21e-6); peor pérdida +24,24 %.
- Estilo: español, sin muletillas ni énfasis exagerado («ventaja real», «confirma que», «En suma»).

## Qué se cambió (resumen)
Resumen y Introducción reescritos; §3 tipo de estudio; §4 formulación + Tabla de notación + subsección de baselines y comparación justa; §5 novedad vs. reutilizado + Algoritmo 1 + complejidad; §7 semilla/hardware, ausencia de media ± desviación estándar y subsección de diseño de ablación; 6 figuras regeneradas (en inglés, sin título interno). Se corrigió además contenido de figuras que mencionaba **v3** y «modo confirmatorio».

## Pendiente (tu trabajo)
1. **Marca roja `\revisar{}` en §4.5**: versión de `xgboost` (no figura en `requirements-lock.txt`). Resolver y borrar la macro (definida en `main.tex`).
2. **14 figuras siguen con el estilo antiguo** (español, título interno, ancho excesivo). Los datos viven en carpetas ignoradas por git que solo existen en la máquina de Enma (`base_generacion_clima/base_planta_dia.csv`, `resultados/evaluacion_ashr_oof/`, `resultados/inferencia_revision_independiente_v2/`):
   - **Prioridad (texto principal):** `eda_distribucion_fc`, `eda_rendimiento_especifico`, `eda_dependencia`, `fig_res_oof_planta_y_grupos`, `fig_res_oof_ablaciones_y_conformal`, `fig_res_oof_real_vs_pred_{d1,rec,dir}`.
   - Suplemento: `eda_flujo_cohorte`, `eda_mapa_plantas`, `eda_cobertura_temporal`, `eda_horas_y_anomalos`, `eda_estacionalidad`, `eda_clima`.
   - `scripts/generate_oof_figures.py` ya está reestilizado (probado solo con datos sintéticos de layout): ejecutarlo con los datos reales y revisar a ojo.
   - Para EDA y `real_vs_pred`: usar `scripts/figstyle.py` (`apply_style()`, `MAIN_W` = 5,15 in para el texto principal, `SUPP_W` = 6,3 in para el suplemento).
3. **Validar con los autores** (lista completa en `CAMBIOS.md` §3): que la «rejilla de 4 configuraciones» aplique a todas las referencias con hiperparámetros; el tono de la comparación justa; las afirmaciones de originalidad (vacíos y novedad) contra `INFORME_AUDITORIA_BIBLIOGRAFICA_ORIGINALIDAD.md`.
4. **Decisiones de los autores:** el paper pasó de 26 a 30 páginas; la guía del profesor se contradice en la extensión de la metodología (3 500 palabras en la p. 1, 2 500 en su lista de verificación) y §3–§7 suman ≈ 2 900; la §7 (≈ 1 000 palabras) y la §6 (demostraciones) podrían recortarse o ir al apéndice.
5. **Notebooks:** no se editaron (son artefactos ejecutados, hay un SHA-256 fijado en `MANIFIESTO_PREFLIGHT.json` y generador y notebook deben seguir sincronizados). Las correcciones opcionales de redacción están en `CAMBIOS.md` §6; si se aplican, hacerlo en `generar_notebook_ashr.py` y regenerar con el entorno de Enma.

## Cómo compilar
`./compilar.sh main` y `./compilar.sh suplemento` están escritos para la máquina Linux de quien hizo el cambio (TinyTeX local sin `latexmk`). **En tu entorno usa tu propio LaTeX u Overleaf**: `pdflatex → bibtex → pdflatex ×2` sobre `main.tex` y `suplemento.tex`. Clase `sn-jnl` (incluida), paquetes `babel-spanish` y `ncctools` (`manyfoot.sty`). Después de compilar verifica: 0 errores, 0 `??`, 0 citas indefinidas, y mira el PDF (figuras que no pisen el número de página; alto útil de página ≈ 7,65 in).
Las figuras: `cd scripts && python generate_conceptual_figures.py` y `python generate_oof_figures.py` (requiere matplotlib, numpy, pandas; `--snapshot` usa solo los dos CSV de `scripts/data_snapshot/`).

## Reglas de trabajo
- No hagas commit ni push sin que te lo pidan; no subas notas personales (`contexto/` está ignorado) ni el material del profesor (`Presentación.pdf`, `PaperMethodologyExample.pdf`).
- No toques `docs/paper_sm_cfhr/` hasta que los autores aprueben la integración.
- Cualquier cambio de texto científico, mostrarlo antes como diff para revisión de ambos autores.
