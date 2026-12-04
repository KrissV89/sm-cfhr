# SM-CFHR — Regresor Huber Estructurado y Monótono en Factor de Capacidad

Pronóstico de generación fotovoltaica diaria ($D+1$) y a $7$–$28$ días para varias plantas, con validación cruzada causal anidada y propiedades del estimador verificadas en Lean 4.

**Jupyter Book SM-CFHR (GitHub Pages):** <https://krissv89.github.io/sm-cfhr/> (fuente en [`sitio/`](sitio/); [`book/`](book/) conserva el libro histórico de K1/W1).  
**Dashboard (resultados interactivos y presentación):** <https://dashboard-sm-cfhr.vercel.app/>

---

## 1. Qué hace

**SM-CFHR** (*Structured Monotone Capacity-Factor Huber Regressor*, implementado en `AdaptiveStructuredHuberRegressor` y expuesto mediante `SMCFHRRegressor` compatible con `scikit-learn`) pronostica la generación diaria de una cohorte real de **17 centrales solares en Colombia** ($G = 7$ zonas espaciales, enero de 2024 – octubre de 2026; capacidades netas entre $9{,}8$ y $388{,}0\text{ MW}$, cociente de escala $39{,}6\times$).

Se evalúan dos regímenes: **transferencia espaciotemporal (`ET`)**, con *leave-one-group-out*, y **pronóstico intraplanta (`IP`)**. Cada uno se prueba con y sin variables meteorológicas (`Open-Meteo` / `NOAA GEFSv12`) y con estrategias $D+1$, recursiva y directa acumulada. En total son $28$ escenarios, comparados con $22$ modelos de referencia entrenados en energía bruta.

### Resultados (predicciones OOF congeladas)
- **Frente a las referencias en energía bruta:** `SM-CFHR-Fixed` ($B=0$) alcanza rango medio $2{,}93/23$ en $\mathrm{MAE}_{\mathrm{macro}}$ ($\text{kWh}$, $18/28$ victorias descriptivas frente a `Mejor_Bib`) y rango medio $4{,}00/23$ en factor de capacidad adimensional ($\mathrm{MAE}_{\mathrm{CF,macro}}$, $16/28$ victorias).
- **Inferencia retrospectiva (`v2.0.0`):** el estimando es $\mathrm{MAE}_{\mathrm{macro}}$ con bloques disjuntos ($h_{\mathrm{serie}}=1$). Tras la corrección de Holm, la diferencia es significativa en los $5/5$ escenarios espaciotemporales con clima frente a `Mejor_Bib`, elegido *ex post* ($p_{\mathrm{Holm}} \le 5{,}21\times 10^{-6}$; $G=7$ conglomerados; $T_{\mathrm{eff,macro}}$ cercano a $30$ en $21$ d y $28$ d: $31{,}35$ y $30{,}82$). También lo es en las $45/45$ comparaciones pareadas frente a las $9$ bibliotecas ($p_{\mathrm{Holm,252}} \le 0{,}0417$). En intraplanta y sin clima no hay ninguna diferencia significativa, y la peor derrota llega a $+24{,}24\%$ en `DirectoSinClima_IP`.
- **Reproducibilidad en dos niveles:** **Nivel A**, auditoría y reanálisis desde las predicciones OOF congeladas; **Nivel B**, reproducción desde las fuentes primarias (XM, Open-Meteo y NOAA GEFSv12) según sus licencias.
- **Configuración fija frente a HPO:** `SM-CFHR-Fixed` ($B=0$) supera a `SM-CFHR-HPO` ($B=25$ ensayos Optuna TPE) en **$19/28$ escenarios** ($14/14$ en `ET`) y cuesta **$59\times$ menos** en cómputo ($499{,}75\text{ s}$ frente a $29\,550{,}3\text{ s}$).

---

## 2. Formulación resumida

$$\min_{b \in \mathbb{R},\; \mathbf{w} \in \mathcal{C}} \; \frac{1}{n}\sum_{k=1}^{n} \rho_\delta\!\left(\tilde{y}_k - b - \mathbf{z}_k^\top \mathbf{w}\right) + \frac{1}{2}\mathbf{w}^\top D_\alpha \mathbf{w}, \qquad \mathcal{C} = \{\mathbf{w} \in \mathbb{R}^p : w_j \ge 0 \;\forall j \in \mathcal{M}_+\}$$

donde $\tilde{y}_k = (y_k - m_y)/\sigma_y$ emplea mediana y MAD en entrenamiento, $D_\alpha = \diag(d_1,\dots,d_p)$ separa penalizaciones $\alpha_{\mathrm{lin}} = 0{,}01$ y $\alpha_{\mathrm{meteo}} = 0{,}10$, y $\mathcal{M}_+$ obliga a coeficientes no negativos en la persistencia reciente (`cf30`) y la irradiación pronosticada (`rad_pron`). Se resuelve con L-BFGS-B y gradiente analítico.

---

## 3. Organización del repositorio

La documentación está en tres niveles (detalle en [`docs/README.md`](docs/README.md)):
- **Nivel A (Publicación científica):** [`docs/paper_sm_cfhr/`](docs/paper_sm_cfhr/) (`main.pdf`, `suplemento.pdf`, fuentes LaTeX y figuras vectoriales) y los cuadernos principales en [`notebooks/actuales/`](notebooks/actuales/) (`01_analisis_exploratorio_datos.ipynb`, `02_entrenamiento_y_protocolo_oof.ipynb`, `evaluacion_cientifica_ashr_oof.ipynb`, `auditoria_inferencia_estadistica.ipynb`).
- **Nivel B (Documentación técnica y reproducibilidad):** `README.md`, [`PROVENANCE.md`](PROVENANCE.md), [`notebooks/README.md`](notebooks/README.md), [`src/sm_cfhr/README.md`](src/sm_cfhr/README.md), [`notebooks/actuales/README_REPRODUCCION_ASHR.md`](notebooks/actuales/README_REPRODUCCION_ASHR.md), [`data/README.md`](data/README.md) y [`docs/reproducibilidad/`](docs/reproducibilidad/).
- **Nivel C (Historial interno y auditorías):** [`notebooks/experimentos/`](notebooks/experimentos/) (cuadernos originales ejecutados del benchmark $D+1$ `37`–`42`), [`notebooks/historicos/`](notebooks/historicos/), [`docs/revisiones/`](docs/revisiones/) (incluye [`INVENTARIO_NOTEBOOKS_SM_CFHR.md`](docs/revisiones/INVENTARIO_NOTEBOOKS_SM_CFHR.md)), [`docs/auditoria_entregable3/`](docs/auditoria_entregable3/), [`docs/auditoria_preflight_final/`](docs/auditoria_preflight_final/), [`docs/investigacion/`](docs/investigacion/), [`book/`](book/), [`dashboard/`](dashboard/) y [`archive/experimentos_no_autorizados_cf_benchmarks/`](archive/experimentos_no_autorizados_cf_benchmarks/) (aislado y excluido del estudio oficial).

Código y verificación:
- `src/adaptive_structured_huber.py` y `src/sm_cfhr/`: estimador `SMCFHRRegressor`, inferencia (`inference.py`, `inference_v2.py`), métricas auditadas (`metrics_audit.py`) y coordinador paralelo (`parallel/`).
- `src/ashr_oof_pipeline/`: particiones causales anidadas, despliegue recursivo sin fuga y evaluación OOF de $28$ escenarios.
- `scripts/` y `scripts/evaluacion/`: reproducción de OOF, inferencia `v2` y generadores de cuadernos.
- `formal/sm_cfhr_lean/`: formalización en Lean~4 (`v4.36.0` / Mathlib) de $26$ declaraciones sobre $\mathbb{R}$.
- `tests/`: pruebas unitarias, anti-fuga, inferencia estadística e integridad de cuadernos.

---

## 4. Instalación y obtención de datos

```bash
git clone https://github.com/KrissV89/sm-cfhr.git
cd sm-cfhr
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:       source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-build-isolation --no-deps
```

Los datos solares reales y los $28$ CSV de referencia (`654.35 MB`) no están en GitHub, por las condiciones de redistribución de XM y por tamaño (véanse [`data/README.md`](data/README.md) y [`data/manifests/data_manifest.json`](data/manifests/data_manifest.json)). Con los archivos autorizados en local:

```bash
python scripts/setup/import_local_data.py --source-root /ruta/a/datos_autorizados
python -m sm_cfhr.cli doctor
```

---

## 5. Reproducción y pruebas

### Pruebas automatizadas
```bash
python -m pytest tests/test_adaptive_structured_huber.py tests/test_auditoria_inferencia_v2.py tests/test_notebook_editorial_integrity.py tests/test_notebook_audit_fixes.py -v
```

### Reportes desde OOF congelado (sin reentrenar)
```bash
python -m sm_cfhr.cli report
```

### Cuadernos y manuscrito LaTeX
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/actuales/evaluacion_cientifica_ashr_oof.ipynb
cd docs/paper_sm_cfhr && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## 6. Limitaciones conocidas
- Las $22$ referencias se entrenaron en energía bruta (`kWh`). Por eso no se puede separar el efecto de la normalización por capacidad del efecto del algoritmo; queda como trabajo futuro.
- Cohorte única de $17$ centrales fotovoltaicas colombianas ($G = 7$ conglomerados espaciales), sin conjuntos de datos externos no solares.
- El panel enero 2024 – octubre 2026 se reutilizó a lo largo del desarrollo; hace falta una validación prospectiva independiente.
- En transferencia espaciotemporal (`ET`) la central evaluada aporta su historial anterior al origen (`cf30`, `cf7`, `cf1`), así que no es predicción *zero-shot*.
- La pérdida de Huber acota la influencia de anomalías en el objetivo, pero no protege frente a puntos de apalancamiento en covariables.
- Los intervalos conformes temporales muestran subcobertura bajo deriva entre bloques ($83{,}24\%$ para $90\%$ nominal; $69{,}25\%$ para $80\%$).

---

## 7. Licencia y citación
Software bajo **PolyForm Noncommercial 1.0.0** ([LICENSE](LICENSE)); para uso comercial contactar a **edmolinares@soulspacers.com**. Los datos externos (XM, Open-Meteo, Global Energy Monitor) y dependencias de terceros conservan sus propias licencias. Ver [`CITATION.cff`](CITATION.cff) y [`PROVENANCE.md`](PROVENANCE.md).
