# Revisión crítica con IA — Criterio 8 (6 pts)

**Proyecto:** Predicción de intención de compra en e-commerce (*Online Shoppers Purchasing Intention*, UCI) — Grupo 1 (`SEED = 1`)  
**Responsable:** Daniel Matus (Integrante 4), en coordinación con Emilia Osorio (Integrante 1), Yulissa Ulloa (Integrante 2) y Carlos Ramos (Integrante 3).

---

## 8.1 Registro de herramienta, fecha, consulta completa y respuesta

| Campo | Detalle |
|---|---|
| **Herramienta** | Claude / Gemini en Google Antigravity (asistente de auditoría de código y metodología CRISP-DM) |
| **Fecha** | 2 de diciembre de 2026 |
| **Material auditado** | `Cuaderno 1` completo (celdas 1 a 18), secciones 1 a 7 del informe grupal y arquitectura de despliegue (`app/app.py`, `app/utils.py`). |

### Consulta completa enviada a la IA

```text
Actúa como auditor metodológico senior en Ciencia de Datos bajo CRISP-DM. Revisa de principio a fin nuestro proyecto del Grupo 1 sobre el dataset UCI "Online Shoppers Purchasing Intention" (12.330 registros, SEED = 1), compuesto por el Cuaderno 1 (celdas 1 a 18) y las secciones 1 a 7 del informe:
- Negocio y datos (Celdas 2–6): predicción de compra (Revenue = True, 15,47 %) para que el Gerente de E-Commerce active un incentivo en tiempo real; meta previa Recall >= 0,65 y F1 >= 0,62; muestra estratificada del 80 % (9.864 filas).
- Preparación y modelado (Celdas 7–14): eliminación de 81 duplicados (9.783 filas), pd.get_dummies(drop_first=True) a 68 variables, split 70/30 estratificado (Train 6.848 / Test 2.935), StandardScaler solo en Train para las 10 continuas, PCA exploratorio (10 componentes = 80,33 % varianza, descartado), 3 variables nuevas (Avg_Product_Duration, Product_Page_Ratio, Exit_Minus_Bounce -> 71 vars), CV estratificada k=5 para LogisticRegression (C=0,01, u=0,58), RandomForest (n_estimators=150, min_samples_leaf=5, u=0,48) y HistGradientBoosting (u=0,55).
- Evaluación y despliegue (Celdas 15–18): elección de RandomForest (en Test: F1=0,6809, Recall=0,7664, Precision=0,6126, PR-AUC=0,7335, TN=2.255, FP=222, FN=107, TP=351), sensibilidad a PageValues, segmentación en 4 tramos de probabilidad y exportación de modelo_rf_grupo1.joblib para el dashboard en Streamlit.

Evalúa críticamente: (1) coherencia entre problema, métrica, validación y decisión comercial; (2) posibles fugas de información, riesgos técnicos al llevar el modelo al dashboard o sesgos de interpretación; y (3) recomendaciones concretas indicando qué cambiar o verificar en los datos.
```

### Respuesta completa de la IA

```text
1. Evaluación de coherencia metodológica:
El flujo CRISP-DM mantiene trazabilidad consistente con SEED = 1 desde el muestreo estratificado del 80 % (9.864 filas) hasta la partición 70/30 (6.848 entrenamiento / 2.935 prueba). La elección de Recall >= 0,65 y F1 >= 0,62 está bien justificada frente al desbalance de clases (15,60 % compras), evitando optimizar exactitud global. La selección de umbrales mediante probabilidades out-of-fold exclusivamente en entrenamiento (u = 0,48 en Random Forest) respeta la reserva del conjunto de prueba.

2. Riesgos técnicos, metodológicos y de despliegue detectados:
- Observación 1 (Serialización incompleta para producción en Celda 18): El archivo modelo_rf_grupo1.joblib guarda el estimador best_rf entrenado sobre las 71 columnas ya codificadas, dejando fuera del objeto Pipeline la codificación One-Hot y la función agregar_3_features_ia. Si el dashboard recibe un registro individual crudo (17 variables) y aplica get_dummies(drop_first=True) sobre una sola fila, colapsará las categorías o desalineará las 71 columnas esperadas. Debe encapsularse todo el preprocesamiento determinista + las 3 variables derivadas + best_rf en un único Pipeline de scikit-learn.
- Observación 2 (Orden de get_dummies y escala en PCA en Celdas 7 y 8): pd.get_dummies se ejecutó sobre las 9.783 filas antes de train_test_split, lo que en datasets con categorías raras puede filtrar niveles presentes solo en test. Además, en Celda 8 el PCA se ajustó estandarizando las 10 variables continuas pero dejando las 58 binarias en {0, 1} (menor varianza); si se usara PCA para modelar, convendría estandarizar toda la matriz o aplicar MCA/FAMD.
- Observación 3 (Brecha offline vs. tiempo real por PageValues y canibalización promocional en Celdas 16 y 17): PageValues concentra 41,75 % de la importancia Gini y utiliza valores históricos asociados a transacciones previas, mientras las duraciones reflejan sesiones cerradas. Al mismo tiempo, entregar un cupón de descuento a todas las sesiones con p >= 0,48 subsidiaría innecesariamente al segmento de probabilidad muy alta (>= 0,75), que ya presenta conversión orgánica superior al 80 %. Se recomienda cuantificar la caída de Recall cuando PageValues = 0 y separar la acción comercial entre el tramo 0,48–0,75 y el tramo >= 0,75.
- Observación 4 (Aporte de las 3 variables derivadas y retención de PageValues en Celda 9): Dado que en la validación cruzada preliminar con Random Forest sin regularizar las 3 nuevas variables redujeron ligeramente el F1 de 0,6087 a 0,5810, podría evaluarse descartarlas para simplificar el modelo, así como entrenar una variante eliminando PageValues por completo.
```

---

## 8.2 Evaluación crítica en tres párrafos (Coherencia, Utilidad y Errores)

**Coherencia.** El diagnóstico de la IA confirma la consistencia interna del proyecto entre la pregunta analítica (1.4), el criterio de éxito fijado antes de modelar (`Recall ≥ 0,65` y `F1 ≥ 0,62`, 1.5), el ajuste de hiperparámetros y umbral por validación cruzada estratificada solo en entrenamiento (`u = 0,48`, `Cuaderno 1, celdas 10–14`) y la evaluación única sobre `X_test_fe` (`n = 2.935`, `F1 = 0,6809`, `Recall = 0,7664`, `Cuaderno 1, celda 15`). Además, guarda coherencia directa con la decisión del Gerente de E-Commerce al conectar las probabilidades del modelo con una regla operativa diferenciada por tramos (`Cuaderno 1, celda 17`).

**Utilidad.** La revisión resultó altamente útil en dos frentes prácticos que el grupo incorporó: primero, detectó que serializar `best_rf` aislado sobre 71 columnas (`Cuaderno 1, celda 18`) impediría evaluar sesiones crudas de 17 atributos en Streamlit sin romper `drop_first`, lo que llevó a construir un `Pipeline` integral (`PreprocesadorShoppers` + `crear_variables_ia` + `best_rf` en `models/pipeline_final.joblib`); segundo, reforzó separar el incentivo entre el tramo *Alta* (`0,48–0,75`, conversión `49,00 %`, con cupón) y *Muy Alta* (`≥ 0,75`, conversión `80,63 %`, solo recordatorio sin descuento) para no erosionar margen, cuantificando también el límite operativo cuando `PageValues = 0` (`Recall = 0,0761`, `Cuaderno 1, celda 16`).

**Errores y limitaciones de la IA.** La IA incurrió en dos simplificaciones que el grupo verificó contra los datos y descartó o matizó: primero, sugirió eliminar las 3 variables creadas en 3.4 basándose solo en el ensayo preliminar sin poda (`F1 CV: 0,6087 → 0,5810`, `Cuaderno 1, celda 9`), omitiendo que al regularizar con `min_samples_leaf = 5` el modelo subió a `F1 CV = 0,6761` (`Cuaderno 1, celda 12`) y que dichas variables aportan `13,20 %` de la importancia Gini en el Top 8 (`#5`, `#6` y `#8`, `Cuaderno 1, celda 16`); segundo, sobredimensionó el efecto de `get_dummies` previo al split y de la escala en PCA (`Cuaderno 1, celdas 7–8`), pues se comprobó que las 6 variables nominales tienen exactamente las mismas categorías en train y test (`0` columnas exclusivas) y que PCA no se utilizó en los clasificadores finales.

---

## 8.3 Tabla de seguimiento de observaciones

| ID | Bloque / Responsable | Observación detectada por la IA | Decisión del grupo | Evidencia en los datos y cuaderno | Cambio realizado |
|---|---|---|---|---|---|
| **O1** | Despliegue y Preparación (Integrantes 2 y 4) | `modelo_rf_grupo1.joblib` guardaba solo `best_rf` sobre 71 columnas ya codificadas, exponiendo a fallos de `drop_first` al ingresar 1 registro crudo de 17 variables en la app. | **Aceptada** | `X` original tiene `17` predictores (`9.783×17`) vs. `71` en `X_train_fe` (`6.848×71`; `Cuaderno 1, celdas 7, 9 y 18`). | Se encapsuló `PreprocesadorShoppers` + `crear_variables_ia` + `best_rf` en `models/pipeline_final.joblib`, verificando igualdad exacta en `test.csv` (`TP=351, FP=222, FN=107, TN=2.255`; `F1=0,6809`). |
| **O2** | Preparación y PCA (Integrante 2) | `pd.get_dummies` se aplicó antes de particionar y PCA mezcló 10 continuas escaladas con 58 binarias `{0,1}`, sugiriendo rehacer el modelado con PCA estandarizado. | **Corregida** | Train (`6.848`) y Test (`2.935`) comparten el 100 % de niveles nominales (`0` columnas fantasma) y PCA fue descartado en 3.3 (`Cuaderno 1, celdas 7 y 8`). | No se reentrenó con PCA; en el `Pipeline` productivo las categorías se fijaron solo desde `train.csv` y se precisó en 3.3 el rol exploratorio de PCA. |
| **O3** | Evaluación y Aplicación (Integrante 3) | Dependencia de `PageValues` en tiempo real y canibalización de margen si se otorga descuento a todo `p ≥ 0,48` incluyendo `p ≥ 0,75`. | **Aceptada** | Con `PageValues=0` (`n=2.291`) el Recall cae a `0,0761` vs. `0,9399` con `>0`; el tramo `≥0,75` (`n=222`) convierte `80,63 %` vs. `49,00 %` en `0,48–0,75` (`Cuaderno 1, celdas 16 y 17`). | Se documentó la sensibilidad `PageValues=0` vs. `>0` (6.2), la política escalonada sin descuento en `≥0,75` (7.2) y los tramos/umbral interactivo en `app/app.py`. |
| **O4** | Ingeniería de variables (Integrante 2) | Descartar `Avg_Product_Duration`, `Product_Page_Ratio` y `Exit_Minus_Bounce` por la leve baja de F1 CV (`0,6087 → 0,5810`) en el RF sin regularizar. | **Rechazada** | En `best_rf` regularizado (`min_samples_leaf=5`) el F1 CV sube a `0,6761` y las 3 variables suman `13,20 %` de importancia Gini en el Top 8 (`Cuaderno 1, celdas 9, 12 y 16`). | Se mantuvieron las 3 variables conductuales tanto en el modelo elegido como en el pipeline del dashboard. |
