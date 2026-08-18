# Mini sistema de inferencia con Regresión Logística

## 1. Descripción del proyecto

Este proyecto implementa un sistema básico de inferencia utilizando un modelo de **Regresión Logística** para estimar la probabilidad de que un cliente de una institución bancaria contrate un depósito a plazo.

El objetivo principal del proyecto es implementar el flujo completo de una solución de Machine Learning:

**Datos → Preprocesamiento → Entrenamiento → Persistencia → API → Inferencia → Frontend**

El modelo fue entrenado utilizando el dataset **Bank Marketing**, disponible en el UCI Machine Learning Repository.

La aplicación permite que un usuario capture información básica de un cliente desde una interfaz web. Los datos son enviados a una API desarrollada con FastAPI, la cual valida la información, ejecuta el pipeline previamente entrenado y devuelve una predicción y una probabilidad estimada.

---

## 2. Variables utilizadas

Para mantener el ejercicio manejable se utilizaron las siguientes variables predictoras:

* `age`: edad del cliente.
* `job`: ocupación.
* `marital`: estado civil.
* `education`: nivel educativo.
* `balance`: balance anual promedio.
* `housing`: indica si el cliente tiene crédito hipotecario.
* `loan`: indica si el cliente tiene préstamo personal.
* `campaign`: número de contactos realizados durante la campaña.

La variable objetivo es:

* `y`

  * `yes`: el cliente contrató el depósito.
  * `no`: el cliente no contrató el depósito.

La variable `duration` no fue utilizada, debido a que la duración de la llamada solamente se conoce después de contactar al cliente y el objetivo del sistema es hacer una estimación antes del contacto.

---

## 3. Estructura del proyecto

```text
Tarea_mini_sistema_de_inferencia/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── schemas.py
│   ├── inference.py
│   │
│   └── static/
│       ├── index.html
│       ├── app.js
│       └── styles.css
│
├── data/
│   └── bank.csv
│
├── models/
│   └── bank_marketing_pipeline.joblib
│
├── training/
│   └── train.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

La estructura separa claramente las etapas de datos, entrenamiento, modelo persistido, API, inferencia y frontend.

---

## 4. Dataset

Se utilizó el archivo:

```text
data/bank.csv
```

El dataset contiene **4,521 registros y 17 variables**.

Para este proyecto únicamente se seleccionaron las ocho variables predictoras especificadas anteriormente y la variable objetivo `y`.

La distribución de la variable objetivo fue:

```text
no     4000    88.48%
yes     521    11.52%
```

Esto muestra que existe un desbalance importante entre las dos clases.

---

## 5. Entrenamiento del modelo

El entrenamiento se realiza mediante:

```text
training/train.py
```

Los datos fueron divididos en:

* 80% para entrenamiento.
* 20% para prueba.

Se utilizó `stratify=y` para conservar aproximadamente la misma proporción de clientes `yes` y `no` en ambos conjuntos.

El resultado fue:

```text
Datos de entrenamiento:
3616 registros

Datos de prueba:
905 registros
```

---

## 6. Preprocesamiento

Se utilizaron dos tipos de variables.

### Variables numéricas

* `age`
* `balance`
* `campaign`

Estas variables son procesadas mediante:

```text
StandardScaler
```

### Variables categóricas

* `job`
* `marital`
* `education`
* `housing`
* `loan`

Estas variables son transformadas mediante:

```text
OneHotEncoder
```

Se utilizó un `ColumnTransformer` para aplicar el procesamiento correspondiente a cada tipo de variable.

Posteriormente, el preprocesamiento y el modelo de Regresión Logística fueron integrados dentro de un `Pipeline` de Scikit-Learn.

De esta forma, el mismo procesamiento utilizado durante entrenamiento también es utilizado durante inferencia.

---

## 7. Regresión Logística

Inicialmente se entrenó una Regresión Logística sin ajustar el desbalance de las clases.

El modelo obtenía aproximadamente 88.5% de accuracy, pero clasificaba todos los registros de prueba como `no`.

Esto provocaba:

```text
Precision: 0
Recall:    0
F1-score:  0
```

Aunque la accuracy parecía alta, el modelo no lograba identificar a ningún cliente que realmente contratara el depósito.

Debido al desbalance del dataset, se utilizó:

```python
class_weight="balanced"
```

Esto permite que la Regresión Logística dé mayor importancia durante el entrenamiento a la clase minoritaria `yes`.

---

## 8. Resultados del modelo

Con el modelo balanceado se obtuvieron las siguientes métricas:

```text
Accuracy:  0.6099
Precision: 0.1608
Recall:    0.5673
F1-score:  0.2505
```

La matriz de confusión obtenida fue:

```text
[[493 308]
 [ 45  59]]
```

Su interpretación es:

* 493 clientes fueron correctamente identificados como `no`.
* 59 clientes fueron correctamente identificados como `yes`.
* 308 clientes fueron clasificados como `yes`, aunque realmente eran `no`.
* 45 clientes que realmente eran `yes` fueron clasificados como `no`.

### Interpretación de las métricas

**Accuracy = 60.99%**

Aproximadamente el 61% de todos los clientes del conjunto de prueba fueron clasificados correctamente.

**Precision = 16.08%**

De todos los clientes que el modelo identificó como potencialmente interesados, aproximadamente el 16% realmente contrataron el depósito.

**Recall = 56.73%**

De todos los clientes que realmente contrataron el depósito, el modelo logró identificar aproximadamente el 57%.

**F1-score = 25.05%**

Representa un balance entre Precision y Recall. Su valor relativamente bajo está relacionado principalmente con la cantidad de falsos positivos generados por el modelo.

El propósito del proyecto no es obtener el modelo con las mejores métricas posibles, sino comprender y desarrollar correctamente el flujo completo de una solución de inferencia.

---

## 9. Persistencia del modelo

El pipeline completo fue almacenado utilizando `joblib`.

El archivo generado es:

```text
models/bank_marketing_pipeline.joblib
```

Este archivo contiene:

```text
StandardScaler
+
OneHotEncoder
+
Regresión Logística
```

El modelo se entrena una sola vez mediante `training/train.py`.

La API posteriormente carga este archivo para realizar nuevas inferencias sin volver a entrenar el modelo.

---

## 10. API

La API fue desarrollada utilizando **FastAPI**.

El endpoint principal de inferencia es:

```text
POST /predict
```

Ejemplo de solicitud:

```json
{
  "age": 41,
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "balance": 3200,
  "housing": "yes",
  "loan": "no",
  "campaign": 2
}
```

Ejemplo de respuesta:

```json
{
  "prediction": "no",
  "probability": 0.4009142316215771,
  "classification": "Baja propensión"
}
```

La probabilidad corresponde a la estimación realizada por `predict_proba()` para la clase `yes`.

---

## 11. Validación de datos

Los datos recibidos por la API son validados utilizando Pydantic.

Por ejemplo, la edad debe encontrarse dentro de un rango razonable.

Una solicitud con:

```text
age = -10
```

es rechazada antes de llegar al modelo.

También se rechazan valores con tipos de datos incorrectos, por ejemplo:

```text
age = "hola"
```

Esto evita que el modelo reciba datos que no cumplen con la estructura esperada.

---

## 12. Frontend

Se desarrolló una interfaz sencilla utilizando:

* HTML.
* CSS.
* JavaScript.

La interfaz permite capturar las ocho variables utilizadas por el modelo.

Cuando el usuario presiona:

**Estimar propensión**

JavaScript realiza una solicitud:

```text
POST /predict
```

a la API.

El flujo real es:

```text
Frontend
   ↓
POST /predict
   ↓
FastAPI
   ↓
Validación
   ↓
Pipeline
   ↓
Regresión Logística
   ↓
Predicción + probabilidad
   ↓
JSON
   ↓
Frontend
```

El frontend no realiza ningún cálculo de Machine Learning. Su responsabilidad únicamente es capturar los datos, enviarlos a la API y mostrar la respuesta obtenida.

---

# Evidencia de funcionamiento

## Caso A — Inferencia válida

Se realizó una solicitud válida mediante el endpoint `/predict`.

Ejemplo:

```json
{
  "age": 41,
  "job": "technician",
  "marital": "married",
  "education": "secondary",
  "balance": 3200,
  "housing": "yes",
  "loan": "no",
  "campaign": 2
}
```

Respuesta obtenida:

```json
{
  "prediction": "no",
  "probability": 0.4009142316215771,
  "classification": "Baja propensión"
}
```

![Inferencia válida](evidencias/inferencia_valida.png)

---

## Caso B — Inferencia con error

Se realizó una solicitud utilizando:

```text
age = -10
```

La API rechazó la solicitud debido a que el valor se encuentra fuera del rango permitido.

FastAPI respondió con un error de validación `422`.

![Inferencia con error](evidencias/inferencia_error.png)

---

## Caso C — Frontend

Se comprobó que el frontend envía los datos mediante una solicitud `POST /predict` y presenta el resultado recibido desde la API.

Para el cliente de prueba se obtuvo aproximadamente:

```text
Probabilidad estimada de contratación: 45.40%

Predicción: no

Clasificación: Baja propensión
```

![Frontend funcionando](evidencias/frontend.png)

---

# Preguntas

## 1. ¿Por qué el modelo se entrena fuera de la API y no dentro de `/predict`?

El entrenamiento y la inferencia son procesos diferentes. El entrenamiento normalmente requiere procesar todo el dataset y calcular los parámetros del modelo, por lo que puede consumir más tiempo y recursos.

Una vez entrenado, el pipeline se guarda en un archivo `.joblib`.

El endpoint `/predict` solamente necesita cargar el modelo ya entrenado y utilizarlo para realizar nuevas predicciones.

Si el modelo se entrenara cada vez que un usuario realiza una solicitud, la API sería mucho más lenta e innecesariamente consumiría recursos. Además, diferentes solicitudes podrían utilizar modelos entrenados de manera diferente.

---

## 2. ¿Por qué es importante utilizar durante inferencia exactamente el mismo preprocesamiento utilizado durante entrenamiento?

El modelo aprende utilizando los datos después de que fueron transformados durante el entrenamiento.

Por ejemplo, las variables numéricas fueron escaladas y las variables categóricas fueron convertidas mediante `OneHotEncoder`.

Si durante inferencia se aplicara un procesamiento diferente, los datos que recibe el modelo ya no tendrían la misma representación con la que fue entrenado y las predicciones podrían ser incorrectas o incluso generar errores.

Por esta razón, el preprocesamiento y el modelo se almacenan juntos dentro de un `Pipeline`.

---

## 3. ¿Qué diferencia existe entre `predict()` y `predict_proba()` en este problema?

`predict()` devuelve directamente la clase seleccionada por el modelo.

Por ejemplo:

```text
yes
```

o:

```text
no
```

En cambio, `predict_proba()` devuelve las probabilidades estimadas para cada clase.

Por ejemplo, el sistema puede estimar una probabilidad de:

```text
0.40
```

para la clase `yes`.

La aplicación utiliza `predict()` para mostrar la clasificación y `predict_proba()` para mostrar la probabilidad estimada de contratación.

---

## 4. Si el modelo devuelve una probabilidad de 0.72, ¿qué significa ese valor y qué NO significa?

Una probabilidad de `0.72` significa que, de acuerdo con los patrones aprendidos por el modelo y las variables proporcionadas, el modelo estima una probabilidad de aproximadamente **72% de pertenecer a la clase `yes`**.

No significa que exista una certeza de 72% de que esa persona contratará el depósito.

La predicción es una estimación estadística basada en los datos históricos utilizados durante el entrenamiento.

El comportamiento real del cliente puede depender de otros factores que el modelo no conoce.

---

## 5. ¿Por qué `duration` no debería utilizarse en este sistema si queremos hacer la predicción antes de contactar al cliente?

La variable `duration` representa la duración de una llamada.

Ese dato solamente se conoce después de que la llamada ya ocurrió.

Si el objetivo de la aplicación es estimar la propensión de un cliente antes de realizar el contacto, entonces `duration` todavía no existe en ese momento.

Utilizarla durante el entrenamiento produciría una situación de fuga de información, porque el modelo tendría acceso a información que no estará disponible cuando se realicen predicciones reales.

---

## 6. ¿Qué ocurriría si mañana cambia la estructura de los datos enviados por el frontend?

La API espera una estructura específica de datos.

Actualmente requiere:

```text
age
job
marital
education
balance
housing
loan
campaign
```

Si el frontend cambia los nombres, tipos o elimina campos obligatorios, Pydantic podría rechazar la solicitud debido a que ya no coincide con el esquema esperado.

Si se desea modificar las variables utilizadas por el modelo, sería necesario revisar el esquema de entrada, el preprocesamiento, el entrenamiento del modelo y posiblemente generar una nueva versión del pipeline.

Esto demuestra la importancia de mantener un contrato claro entre el frontend y la API.

---

# Instalación y ejecución

## 1. Crear un entorno virtual

```bash
python -m venv .venv
```

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

---

## 2. Instalar las dependencias

```bash
pip install -r requirements.txt
```

---

## 3. Entrenar nuevamente el modelo

```bash
python training/train.py
```

Esto genera:

```text
models/bank_marketing_pipeline.joblib
```

---

## 4. Ejecutar la aplicación

```bash
python -m uvicorn app.main:app --reload
```

Posteriormente abrir:

```text
http://127.0.0.1:8000/
```

Para acceder a la documentación interactiva de FastAPI:

```text
http://127.0.0.1:8000/docs
```

---

## Tecnologías utilizadas

* Python
* Pandas
* Scikit-Learn
* Joblib
* FastAPI
* Pydantic
* Uvicorn
* HTML
* CSS
* JavaScript
