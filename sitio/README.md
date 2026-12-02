# Sitio del proyecto (GitHub Pages)

Libro de Jupyter Book 1 (`sphinx_book_theme`) dedicado exclusivamente a SM-CFHR: presentación, modelo propuesto, EDA, evaluación de los modelos, auditoría estadística y limitaciones.

```bash
pip install "jupyter-book>=0.15,<2"
cd sitio && bash preparar.sh && jupyter-book build .
```

`preparar.sh` copia los cuadernos de `notebooks/actuales/` (ya ejecutados) a esta carpeta; no se versionan aquí. Se publica con `.github/workflows/deploy-sitio.yml` al hacer push a `main`. Requiere activar Pages con Source: GitHub Actions.
