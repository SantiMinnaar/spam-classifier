# Clasificador Spam / No-Spam

Proyecto personal de Machine Learning aplicado a clasificación de texto.

## Descripción
Desarrollo de un sistema de detección de spam utilizando NLP y Machine Learning clásico.  
El modelo clasifica mensajes como **SPAM** o **HAM** y devuelve probabilidades asociadas.

El objetivo principal fue **minimizar falsos positivos**, priorizando no bloquear mensajes legítimos.

## Tecnologías
- Python
- Pandas / NumPy
- Scikit-learn
- TF-IDF
- Naive Bayes
- Jupyter Notebook

## Pipeline
1. Análisis exploratorio del dataset
2. Preprocesamiento de texto
3. Vectorización TF-IDF
4. Entrenamiento y evaluación del modelo
5. Script de predicción con probabilidades

## Uso

### Entrenar el modelo
```bash
python src/train.py
