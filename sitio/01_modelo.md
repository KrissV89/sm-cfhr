# Modelo propuesto: SM-CFHR

## Factor de capacidad y variables de entrada

Para evitar que las centrales de mayor potencia (`388,0 MW`) dominen el ajuste frente a las más pequeñas (`9,8 MW`), la generación diaria se normaliza causalmente por la capacidad neta vigente en el origen del pronóstico:

$$
y_k = \frac{E_k}{24\,000 \cdot \mathrm{cap}_{i,t}} \in [0, 1],
$$

donde $E_k$ es la energía en $\text{kWh}$ y $24\,000 \cdot \mathrm{cap}_{i,t}$ es el máximo teórico diario en $\text{kWh}$ (o $H \cdot 24\,000 \cdot \mathrm{cap}_{i,t}$ en la estrategia directa acumulada a $H$ días). Las variables de entrada $\mathbf{z}_k$ se dividen en dos grupos: dinámica reciente y calendario ($\mathcal{G}_{\mathrm{lin}}$: rezagos de factor de capacidad como `cf30`, `cf7`, `cf1`, y variables estacionales) y pronósticos meteorológicos NWP ($\mathcal{G}_{\mathrm{meteo}}$: irradiación pronosticada `rad_pron` y variables climáticas asociadas).

## Formulación y función objetivo

Con $\tilde{y}_k=(y_k-m_y)/\sigma_y$ (mediana $m_y$ y desviación robusta $\sigma_y$ basada en MAD calculadas solo en entrenamiento), el modelo resuelve:

$$
\min_{b\in\mathbb{R},\;\mathbf{w}\in\mathcal{C}}\;\frac1n\sum_{k=1}^{n}\rho_\delta\!\left(\tilde{y}_k-b-\mathbf{z}_k^\top\mathbf{w}\right)+\frac12\,\mathbf{w}^\top D_\alpha\,\mathbf{w},
\qquad
\mathcal{C}=\{\mathbf{w}\in\mathbb{R}^p:\;w_j\ge 0\;\;\forall j\in\mathcal{M}_+\}.
$$

- $\rho_\delta$ es la pérdida de Huber, que acota la influencia de anomalías en la respuesta.
- $D_\alpha=\operatorname{diag}(d_1,\dots,d_p)$ aplica regularización $L_2$ diferenciada: $\alpha_{\mathrm{lin}}=0{,}01$ para dinámica/calendario y $\alpha_{\mathrm{meteo}}=0{,}10$ para meteorología.
- $\mathcal{M}_+$ impone coeficientes no negativos a la persistencia reciente (`cf30`) y a la irradiación pronosticada (`rad_pron`).
- El problema convexo se resuelve con L-BFGS-B y gradiente analítico exacto mediante `AdaptiveStructuredHuberRegressor` (expuesto como `SMCFHRRegressor` compatible con `scikit-learn`).

## Predicciones y estrategias de horizonte

La predicción en escala estandarizada se destransforma a factor de capacidad, se proyecta a $[0, 1]$ y se convierte a unidades físicas multiplicando por $24\,000 \cdot \mathrm{cap}_{i,t}$ (o por $H \cdot 24\,000 \cdot \mathrm{cap}_{i,t}$ en acumulado directo). Se evalúan tres estrategias: pronóstico a un día ($D+1$), despliegue recursivo paso a paso hasta $H \in \{7, 14, 21, 28\}$ días actualizando rezagos con predicciones previas, y predicción directa acumulada sobre la ventana de $H$ días.

## Qué se compara y variantes del modelo

Se evalúan 28 configuraciones (régimen `ET`/`IP`, presencia de meteorología, estrategia y horizonte) frente a 22 modelos de referencia entrenados en energía bruta ($\text{kWh}$) bajo validación cruzada causal y anidada:

- `SM-CFHR-Fixed` ($B=0$): hiperparámetros fijados de antemano.
- `SM-CFHR-HPO` ($B=25$): hiperparámetros elegidos con 25 ensayos de Optuna TPE.

Limitaciones estructurales: el modelo es lineal en las variables transformadas y la pérdida de Huber no protege frente a puntos de apalancamiento en las covariables (véase [Limitaciones y reproducibilidad](05_limitaciones_reproducibilidad.md)).
