# Sitio del proyecto (GitHub Pages)

Libro de Jupyter Book 2 que contiene solo SM-CFHR: presentación, EDA, evaluación de los modelos probados y la propuesta, y auditoría estadística.

```bash
pip install "jupyter-book>=2,<3"
cd sitio && bash preparar.sh && jupyter-book build --html
```

`preparar.sh` copia los cuadernos de `notebooks/actuales/` (ya ejecutados) a esta carpeta; no se versionan aquí. Se publica con `.github/workflows/deploy-sitio.yml` al hacer push a `main`. Requiere activar Pages con Source: GitHub Actions.
