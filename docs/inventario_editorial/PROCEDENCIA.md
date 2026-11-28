# Procedencia de Archivos Consolidados — SM-CFHR

Esta consolidación parte de la inspección exclusiva de las cinco carpetas autorizadas y toma como repositorio canónico `sm-cfhr/` (rama base `fix/auditoria-final-f01-f22`, commit `b8f121c`, que incluye la versión `v3.0.0` y el cierre integral `F01-F22`).

## Resumen por carpeta de origen

| Carpeta inspeccionada | Estado / Rama | Relación con `sm-cfhr/` | Acción realizada |
|---|---|---|---|
| `sm-cfhr/` | `fix/auditoria-final-f01-f22` (`b8f121c`) | Repositorio canónico más reciente (2026-11-27) | Base de la rama `chore/sm-cfhr-consolidacion-final`; se conserva íntegro su historial Git y sus artefactos congelados. |
| `sm-cfhr-lean4-worktree/` | `formal/sm-cfhr-lean4` (`dfc4fb2`, 2026-11-23) | Los 17 archivos de `formal/sm_cfhr_lean/` ya estaban integrados en `sm-cfhr/`. `0` archivos exclusivos faltantes. | Sin copia de archivos (ya integrados); `formal/sm_cfhr_lean/README.md` en `sm-cfhr/` es la versión actualizada. |
| `sm-cfhr-paper-worktree/` | `paper/sm-cfhr-methodology` (`615a5af`, 2026-11-23) + `docs/paper_sm_cfhr/` sin trackear | Versión previa a la compactación editorial (`862da0c`, 38→27 pp.) y al cierre `F01-F22` (`b8f121c`). | Sin sobrescritura; se conserva la versión vigente de `sm-cfhr/` y se documentan las diferencias en `CONFLICTOS.md`. |
| `bibliografia_sm_cfhr/` | Sin `.git` (169 archivos, 810.08 MB) | Ninguno de sus archivos de auditoría estaba en `sm-cfhr/`. | Se integraron los 6 archivos de auditoría/trazabilidad en `docs/bibliografia/`. Los 162 PDFs privados en `papers/` permanecen fuera del repositorio público por copyright (regla R1 en `AUDITORIA_BIBLIOGRAFICA.md`). |
| `extraccion_metodologia_sm_cfhr/` | Sin `.git` (2 archivos `.md`) | Ninguno estaba en `sm-cfhr/`. | Se integraron `CATALOGO_MODELOS_CUSTOM.md` y `METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md` en `docs/metodologia/`. |

## Archivos incorporados en esta consolidación

### Desde `bibliografia_sm_cfhr/` → `docs/bibliografia/`
- `docs/bibliografia/AUDITORIA_BIBLIOGRAFICA.md`
- `docs/bibliografia/busquedas_academicas.csv`
- `docs/bibliografia/matriz_novedad.csv`
- `docs/bibliografia/originales_localizados.csv`
- `docs/bibliografia/referencias_pendientes.csv`
- `docs/bibliografia/referencias_verificadas.csv`

### Desde `extraccion_metodologia_sm_cfhr/` → `docs/metodologia/`
- `docs/metodologia/CATALOGO_MODELOS_CUSTOM.md`
- `docs/metodologia/METODOLOGIA_INVESTIGACION_TRANSFERIBLE.md`
