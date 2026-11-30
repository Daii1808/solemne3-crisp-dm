# Revisión crítica con IA — Criterio 8 (6 pts)

**Responsable:** Integrante 4 (con aportes de todo el equipo)
**Ubicación en el informe:** Anexo 8.1 (no resta del límite de 5 páginas). Los párrafos 8.2 y la tabla 8.3 van en el cuerpo del informe.

---

## 8.1 Registro de consultas a la IA

> Copia la consulta y la respuesta **completas**, sin resumir. Agrega un bloque por cada consulta relevante.

### Consulta 1

| Campo | Detalle |
|---|---|
| Herramienta y versión | |
| Fecha | |
| Bloque revisado | Cuaderno 1 / 2 / 3 · Dashboard |
| Responsable del bloque | |

**Consulta completa**

```text

```

**Respuesta completa**

```text

```

---

## 8.2 Evaluación crítica del proyecto (3 párrafos)

**1) Coherencia.** ¿La pregunta, el criterio de éxito, la técnica, las métricas y el hallazgo se sostienen entre sí de principio a fin? Citar cuaderno y celda.



**2) Utilidad.** ¿El resultado sirve realmente al usuario definido para tomar la decisión planteada? ¿Qué aportó la IA que el grupo no había visto?



**3) Errores.** ¿Qué errores, sesgos o fugas de información detectó la IA? ¿En qué se equivocó la propia IA y cómo lo verificó el grupo?



---

## 8.3 Tabla de seguimiento de observaciones (mínimo 3)

| ID | Bloque / Responsable | Observación detectada | Decisión del grupo (Aceptada / Corregida / Rechazada) | Evidencia en los datos | Cambio realizado |
|---|---|---|---|---|---|
| O1 | | | | Cuaderno _, celda _ | |
| O2 | | | | Cuaderno _, celda _ | |
| O3 | | | | Cuaderno _, celda _ | |

---

## Pauta de auditoría usada (referencia interna)

Al revisar cada cuaderno se verifica:

- **Cuaderno 1:** dataset dentro de los 8 permitidos · criterio de éxito definido antes de modelar · % faltantes, duplicados y atípicos (IQR) · ≥ 3 gráficos interpretados · ≥ 3 limitaciones · declaración de datos sintéticos · split 80/20 estratificado con `random_state = SEMILLA`.
- **Cuaderno 2:** imputación, escalado, selección y PCA ajustados **solo con train** · PCA ≥ 80 % de varianza · aporte de las 3 variables con IA · CV k ≥ 5 · rangos de hiperparámetros · sin duplicados train/test · pipeline único exportado.
- **Cuaderno 3:** evaluación sobre `test.csv` · evidencias según la técnica · criterio de éxito Sí / No / Parcialmente · ≥ 3 limitaciones · aplicación con decisión, rol y piloto · `metricas.json` coherente con las salidas del cuaderno.
