# Talleres de Inteligencia Computacional: clasificadores lineales y LMS

![Python](https://img.shields.io/badge/Python-3.11-blue) ![NumPy](https://img.shields.io/badge/NumPy-from%20scratch-informational) ![License](https://img.shields.io/badge/License-MIT-green)

> *Pattern-recognition workshops implemented from scratch with NumPy: quadratic Bayes classifier, least-squares (pseudo-inverse), Pocket perceptron and LMS with a quadratic feature map.*

Talleres de **Inteligencia Computacional** (Ingeniería Electrónica, Universidad Distrital Francisco José de Caldas). Todos los algoritmos están implementados con NumPy, sin librerías de aprendizaje automático, para entender qué hace cada uno.

## Taller 1: tres clasificadores sobre el mismo conjunto 2D

Conjunto `set1`: 1000 muestras en 2 dimensiones (600 de la clase 1 y 400 de la clase 2).

| Notebook | Método | Qué hace |
|---|---|---|
| [`01_bayes_cuadratico`](taller1_clasificadores_lineales/01_bayes_cuadratico.ipynb) | Clasificador de Bayes cuadrático | Estima media y covarianza por clase y deriva la frontera `A·x₁² + B·x₁x₂ + C·x₂² + D·x₁ + E·x₂ + F = 0` |
| [`02_pseudoinversa`](taller1_clasificadores_lineales/02_pseudoinversa.ipynb) | Mínimos cuadrados | Pesos por pseudoinversa sobre datos aumentados con sesgo |
| [`03_perceptron_pocket`](taller1_clasificadores_lineales/03_perceptron_pocket.ipynb) | Perceptrón Pocket | Perceptrón que conserva los mejores pesos vistos (apto para clases no separables) |
| [`04_comparacion_bayes_ls_pocket`](taller1_clasificadores_lineales/04_comparacion_bayes_ls_pocket.ipynb) | Comparación | Las tres fronteras sobre los mismos datos |

**Error de clasificación (sobre las 1000 muestras):**

| Método | Error | Exactitud |
|---|---:|---:|
| Bayes cuadrático | 8,2 % | 91,8 % |
| Mínimos cuadrados | 8,6 % | 91,4 % |
| **Perceptrón Pocket** | **7,6 %** | **92,4 %** |

Con clases que se solapan, la frontera curva de Bayes no supera a un clasificador lineal bien elegido en estos datos. Pocket gana por poco, y se evalúa sobre los mismos datos con los que se entrena, así que es una comparación de ajuste y no de generalización.

## Taller 2: LMS con transformación no lineal

[`lms_punto2.py`](taller2_lms/lms_punto2.py) implementa **LMS (Least Mean Squares)** en línea: actualización `w ← w + η·e·x` por muestra, partición 70/30 entrenamiento/validación y criterio de paro por error (MSE) o por gradiente (‖Δw‖).

[`lms_transformado.py`](taller2_lms/lms_transformado.py) repite el experimento con la transformación `φ(x) = (x₁², x₂², 2·x₁·x₂)` para que un clasificador lineal en el espacio transformado separe clases con frontera cuadrática.

## Datos

Los conjuntos (`set1.mat`, `set2.mat`) los entrega la materia y **no se incluyen aquí**. Los notebooks esperan `set1.mat` con las variables `clase1` y `clase2` en la misma carpeta.

## Cómo ejecutarlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

## Autor

**Hosman Javier Nieto Cruz**. Universidad Distrital Francisco José de Caldas, Bogotá.

## Licencia y atribución

[MIT](LICENSE). **Si usas o te basas en este trabajo, menciona al autor** ([`CITATION.cff`](CITATION.cff)).
