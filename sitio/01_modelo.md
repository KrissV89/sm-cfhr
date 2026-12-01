---
title: Modelo propuesto
short_title: Modelo propuesto
---

# Modelo propuesto: SM-CFHR

## Formulación

Con $\tilde{y}_k=(y_k-m_y)/\sigma_y$ (mediana y MAD calculadas solo en entrenamiento), el modelo resuelve

$$
\min_{b\in\mathbb{R},\;\mathbf{w}\in\mathcal{C}}\;\frac1n\sum_{k=1}^{n}\rho_\delta\!\left(\tilde{y}_k-b-\mathbf{z}_k^\top\mathbf{w}\right)+\frac12\,\mathbf{w}^\top D_\alpha\,\mathbf{w},
\qquad
\mathcal{C}=\{\mathbf{w}\in\mathbb{R}^p:\;w_j\ge 0\;\;\forall j\in\mathcal{M}_+\}.
$$

- $\rho_\delta$ es la pérdida de Huber, que acota la influencia de anomalías en el objetivo.
- $D_\alpha=\operatorname{diag}(d_1,\dots,d_p)$ separa dos penalizaciones: $\alpha_{\mathrm{lin}}=0{,}01$ y $\alpha_{\mathrm{meteo}}=0{,}10$.
- $\mathcal{M}_+$ impone coeficientes no negativos a la persistencia reciente (`cf30`) y a la irradiación pronosticada (`rad_pron`).
- Se resuelve con L-BFGS-B y gradiente analítico exacto. El estimador es `AdaptiveStructuredHuberRegressor`, expuesto como `SMCFHRRegressor` compatible con `scikit-learn`.

## Qué se compara

Se evalúan 28 configuraciones (régimen × meteorología × estrategia × horizonte) frente a **22 modelos de referencia** en energía bruta (kWh). La validación es cruzada, causal y anidada, sin fuga de información del futuro.

## Dos versiones del propio modelo

- `SM-CFHR-Fixed` ($B=0$): hiperparámetros fijados de antemano.
- `SM-CFHR-HPO` ($B=25$ ensayos de Optuna TPE).

Los capítulos siguientes muestran los datos, la evaluación completa y la auditoría estadística.
