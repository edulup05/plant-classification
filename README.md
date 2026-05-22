# Clasificación de Especies de Plantas Domésticas con CNNs

Este proyecto aborda la clasificación automática de **47 especies de plantas domésticas** utilizando técnicas de Aprendizaje Profundo (*Deep Learning*). Se evalúa el rendimiento de tres arquitecturas preentrenadas mediante *Transfer Learning* y *Fine-Tuning*, comparándolas con un modelo híbrido personalizado entrenado desde cero.

Proyecto desarrollado para la asignatura de **Inteligencia Artificial** (Curso 2025/2026).

## 📊 Resumen de Resultados

Los modelos fueron evaluados de forma unificada sobre un conjunto de test estratificado (30% del dataset original). **EfficientNet-B0** demostró ser el modelo más eficiente y preciso del conjunto.

| Modelo | Loss | Accuracy | F1 Score (Weighted) | Estrategia |
| :--- | :---: | :---: | :---: | :--- |
| **EfficientNet-B0** | **0.1368** | **97.22%** | **97.22%** | Preentrenado (ImageNet) + Fine-tuning |
| **InceptionV3** | 0.1423 | 96.77% | 96.75% | Preentrenado (ImageNet) + Fine-tuning |
| **ResNet50** | 0.1745 | 95.56% | 95.56% | Preentrenado (ImageNet) + Fine-tuning |
| **SimpleHybridNet** | 1.5373 | 57.80% | 56.46% | Custom (Desde cero, dataset reducido) |

### Conclusiones Clave
1. **El poder de Transfer Learning:** Los modelos preentrenados superan con creces al modelo desde cero, validando su uso en escenarios con conjuntos de datos moderados.
2. **Eficiencia vs. Complejidad:** EfficientNet-B0, siendo la arquitectura más ligera de las tres preentrenadas, logró los mejores resultados gracias a su escalado compuesto.
3. **SimpleHybridNet:** Aunque el modelo propio alcanzó un ~58% de accuracy, cabe destacar que se entrenó únicamente con un subconjunto balanceado de 100 imágenes por clase debido a limitaciones de cómputo locales.

---

## 📂 Estructura del Repositorio

*   `CNNs.ipynb`: Descarga del dataset, pipelines de FastAI para `InceptionV3`, `ResNet50` y `EfficientNet-B0`, y análisis de explicabilidad visual con **Grad-CAM**.
*   `CustomModel.ipynb`: Diseño desde cero de la arquitectura híbrida `SimpleHybridNet` (bloques residuales + ramas Inception-like) y su entrenamiento con política *One-Cycle*.
*   `Comparativa.ipynb`: Evaluación unificada en el conjunto de test y generación de gráficas comparativas.

---

## 🛠️ Tecnologías y Herramientas

*   **Framework Principal:** FastAI v2 & PyTorch
*   **Entorno:** Google Colab (GPU NVIDIA T4)
*   **Dataset:** [House Plant Species en Kaggle](https://www.kaggle.com/datasets/kacpergregorowicz/house-plant-species) (~15,000 imágenes, 47 clases)
*   **Librerías auxiliares:** Scikit-learn, OpenCV (Grad-CAM), Pandas, Matplotlib, Seaborn.

---
