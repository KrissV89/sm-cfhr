---
title: Limitaciones y reproducibilidad
short_title: Limitaciones
---

# Limitaciones y reproducibilidad

## Limitaciones

- Las 22 referencias operaron en energía bruta (kWh), así que no se separa el efecto de la normalización por capacidad del efecto del algoritmo.
- Cohorte única de 17 centrales fotovoltaicas colombianas ($G=7$ conglomerados espaciales).
- Se reutilizó el panel histórico de enero de 2024 a octubre de 2026; falta validación prospectiva independiente.
- En `ET`, la central evaluada aporta su historial causal previo (`cf30`, `cf7`, `cf1`), por lo que no equivale a predicción *zero-shot*.
- La pérdida de Huber no protege frente a puntos de apalancamiento en las covariables.
- Los intervalos conformes temporales subcubren bajo deriva entre bloques (83,24 % para un nominal de 90 %).

## Reproducibilidad

- **Nivel A:** reanálisis desde las predicciones fuera de muestra congeladas, sin reentrenar.
- **Nivel B:** reproducción desde las fuentes primarias (XM, Open-Meteo, NOAA GEFSv12), sujeta a sus licencias. Los datos brutos no se publican en GitHub por términos de redistribución.

```bash
git clone https://github.com/KrissV89/sm-cfhr.git
python -m pip install -r requirements-lock.txt
python -m sm_cfhr.cli report
```

Licencia del software: PolyForm Noncommercial 1.0.0. Los datos externos conservan sus licencias.
