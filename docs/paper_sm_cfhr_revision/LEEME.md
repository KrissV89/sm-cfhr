# Léeme primero: revisión del paper según la guía del profesor

**Para Enma y para su agente de IA.** Esta carpeta es una **copia de trabajo** de `docs/paper_sm_cfhr/` con cambios para cumplir el formato que dio el profesor (resumen, introducción, metodología y figuras). **El paper oficial no se modificó.** Nada se integra hasta que ambos autores lo aprueben.

Hecho por Jesús con Claude Code. Ramas en GitHub: `docs/revision-estilo` (10 correcciones de estilo, base) y `docs/revision-guia-profesor` (esta carpeta, sale de la anterior). No hay PR abierto.

## Qué abrir y en qué orden (≈ 15 minutos)
1. **`main.pdf`**: el paper con los cambios (30 páginas; el original tiene 26). Lo que está en **rojo** es un pendiente. Hay una marca.
2. **`CAMBIOS.md`**: qué se cambió, por qué, qué falta y qué hay que validar contigo (secciones 1 a 3 y 6).
3. **`cambios.diff`**: el diff completo contra el paper original, solo texto y scripts.
4. **`CLAUDE.md`**: lo mismo, escrito para tu agente. Si abres Claude Code en esta carpeta, lo lee solo.

## Qué cambió, en cinco líneas
- **Resumen** reescrito en lenguaje llano, con el vacío de la literatura y el aporte (≈ 260 palabras, antes 317).
- **Introducción** con problema explícito, estado del arte y vacíos, novedad y hoja de ruta.
- **Metodología**: tipo de estudio, formulación con tabla de notación, baselines y comparación justa, Algoritmo 1 con complejidad, diseño de ablación.
- **6 de 20 figuras** regeneradas según la guía (inglés, sin título interno, tamaño final). Se quitaron además menciones a **v3** y a «modo confirmatorio» que tenían dos figuras.
- **Dashboard definitivo:** <https://dashboard-sm-cfhr.vercel.app/> (enlazado en el README raíz y en la sección de disponibilidad del paper).
- **Revisión de AI slop** hecha: el paper estaba muy limpio y se corrigieron los pocos casos. Los notebooks se revisaron **sin tocarlos** (ver `CAMBIOS.md` §6).

## Lo que necesitamos de ti (por prioridad)
1. **Figuras de EDA del texto principal** (`eda_distribucion_fc`, `eda_rendimiento_especifico`, `eda_dependencia`): hoy salen en español, con título dentro y a 4–6 pt efectivos. Los datos (`base_generacion_clima/base_planta_dia.csv`) solo están en tu máquina. Usa `scripts/figstyle.py`.
2. **Figuras de resultados** `fig_res_oof_planta_y_grupos` y `fig_res_oof_ablaciones_y_conformal`: el script ya está reestilizado; falta ejecutarlo con tu carpeta `resultados/` y mirar el resultado. Y las tres `fig_res_oof_real_vs_pred_*`, que se generan fuera de estos scripts.
3. **Versión de `xgboost`** (marca roja en §4.5): no está en `requirements-lock.txt`.
4. **Confirmar que la «rejilla de 4 configuraciones»** aplica a todas las referencias con hiperparámetros (`GRIDS` en `scripts/evaluacion/produccion_intraplanta.py`).
5. **Validar las afirmaciones de originalidad** (vacíos y novedad de la introducción) contra `INFORME_AUDITORIA_BIBLIOGRAFICA_ORIGINALIDAD.md`.
6. **Decidir** si hay límite de páginas (el paper creció 4) y qué hacer con la contradicción de la guía (3 500 palabras en la p. 1 y 2 500 en su lista de verificación). Candidatos a recortar en `CAMBIOS.md`.

## Trabajar con tu agente de IA
```bash
cd docs/paper_sm_cfhr_revision
claude
```
Primer mensaje sugerido:
> Lee `CLAUDE.md`, `LEEME.md` y `CAMBIOS.md` de esta carpeta. Ayúdame a (1) regenerar con `scripts/figstyle.py` las tres figuras de EDA del texto principal usando mis datos, (2) resolver la marca `\revisar` de xgboost, (3) recompilar `main.tex` y `suplemento.tex` y verificar que no queden `??`, citas rotas ni figuras que pisen el número de página. No hagas commit ni push.

## Compilar
Con tu LaTeX o con Overleaf (subir la carpeta completa): `pdflatex → bibtex → pdflatex → pdflatex` sobre `main.tex` y sobre `suplemento.tex`. Clase `sn-jnl` incluida; necesita `babel-spanish` y `ncctools`. `compilar.sh` y `latexmk` son del Linux de Jesús; no los uses. Comprobación esperada: 0 errores, 0 `??`, 0 citas indefinidas.

## Integrar al paper oficial (solo cuando ambos aprueben)
Desde la raíz del repo, en una rama nueva a partir de `docs/revision-guia-profesor`:
```bash
git switch docs/revision-guia-profesor && git switch -c docs/integrar-revision
R=docs/paper_sm_cfhr_revision; O=docs/paper_sm_cfhr
cp $R/main.tex $R/suplemento.tex $O/
cp -r $R/sections $R/appendices $O/
cp $R/figures/{fig_sm_cfhr_arquitectura,fig_res_oof_rankings_y_fixed_hpo,fig_huber_estructura,fig_validacion_anidada,fig_despliegue_multihorizonte,fig_pipeline_reproduccion}.pdf $O/figures/
cp $R/scripts/{figstyle.py,generate_conceptual_figures.py,generate_oof_figures.py} $O/scripts/
cp -r $R/scripts/data_snapshot $O/scripts/
```
Después: recompilar los PDF en `docs/paper_sm_cfhr/`, borrar la macro `\revisar`, actualizar el número de páginas en `docs/paper_sm_cfhr/README.md` y abrir el PR. No copies `CLAUDE.md`, `CAMBIOS.md`, `cambios.diff` ni `compilar.sh`.

## Límites de esta revisión
- Los PDF de esta carpeta se compilaron en Linux con TeX Live 2026; las fuentes pueden verse distintas a las de tu entorno.
- 14 figuras siguen con el estilo antiguo, porque sus datos no estaban disponibles.
- No se ejecutó ni se recompiló ningún notebook, ni se tocó el generador `generar_notebook_ashr.py`.
- El material del profesor (`Presentación.pdf`, `PaperMethodologyExample.pdf`) no está en el repositorio. Pídelo a Jesús.
