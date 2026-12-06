
# MNIST & FashionMNIST Classification — PyTorch

## Лабораторная работа № 2

**Дисциплина:** Современные методы разработки ИИ-решений

**Тема:** Реализация нейросети на PyTorch

**Автор:** Фуштей Богдан Сергеевич

---

## 1. Цель работы

Разработка, обучение и исследование полносвязной
нейронной сети для классификации изображений
с использованием фреймворка PyTorch.

## 2. Реализованные возможности

- Загрузка и нормализация MNIST и FashionMNIST.
- Разделение данных на Train, Validation и Test.
- Разработка полносвязной нейронной сети.
- Использование Adam и SGD.
- Исследование Learning Rate и Batch Size.
- Grid Search из 18 комбинаций гиперпараметров.
- Сравнение шести архитектур нейронной сети.
- Использование ReLU, GELU и Tanh.
- Применение Dropout и Batch Normalization.
- Реализация Early Stopping.
- Реализация Learning Rate Scheduler.
- Сохранение лучших весов модели.
- Визуализация Loss и Accuracy.
- Мониторинг обучения через TensorBoard.
- Построение Confusion Matrix.
- Расчёт Precision, Recall и F1-score.
- Автоматизированное тестирование через pytest.

## 3. Используемые технологии

| Технология | Назначение |
|---|---|
| Python | Язык программирования |
| PyTorch | Разработка нейронных сетей |
| Torchvision | Работа с изображениями |
| NumPy | Численные вычисления |
| Pandas | Обработка результатов |
| Matplotlib | Построение графиков |
| Seaborn | Визуализация матриц ошибок |
| Scikit-learn | Метрики классификации |
| TensorBoard | Мониторинг обучения |
| Pytest | Автоматизированное тестирование |
| Git / GitHub | Контроль версий |
| Visual Studio Code | Среда разработки |

## 4. Характеристики датасетов

| Параметр | MNIST | FashionMNIST |
|---|---:|---:|
| Изображений | 70000 | 70000 |
| Размер изображения | 28 x 28 | 28 x 28 |
| Количество классов | 10 | 10 |
| Train | 50000 | 50000 |
| Validation | 10000 | 10000 |
| Test | 10000 | 10000 |

## 5. Архитектура итоговой модели MNIST

```mermaid
flowchart TD
    A["Input: 1 x 28 x 28"] --> B["Flatten: 784"]
    B --> C["Linear: 784 → 256"]
    C --> D["BatchNorm1d: 256"]
    D --> E["ReLU"]
    E --> F["Linear: 256 → 128"]
    F --> G["BatchNorm1d: 128"]
    G --> H["ReLU"]
    H --> I["Linear: 128 → 10"]
    I --> J["Output logits: 10 classes"]
```

Количество обучаемых параметров: **235914**.

## 6. Исследование гиперпараметров

Исследованы следующие значения:

- Optimizer: Adam, SGD.
- Learning Rate: 0.001, 0.01, 0.1.
- Batch Size: 32, 64, 128.
- Epochs: 10.
- Seed: 42.

Всего выполнено 18 экспериментов.

Лучшая комбинация Grid Search:

| Параметр | Значение |
|---|---|
| Optimizer | SGD |
| Learning Rate | 0.1 |
| Batch Size | 32 |
| Best Epoch | 8 |
| Validation Accuracy | 97.86% |

[Полная таблица Grid Search](results/grid_search/grid_search_results.csv)

## 7. Сравнение архитектур

| Architecture | Validation Accuracy | Validation Loss |
|---|---:|---:|
| ReLU + BatchNorm | 98.13% | 0.0641 |
| GELU | 98.00% | 0.0787 |
| ReLU + Dropout + BatchNorm | 97.91% | 0.0684 |
| ReLU | 97.86% | 0.0890 |
| Tanh | 97.82% | 0.0795 |
| ReLU + Dropout | 97.74% | 0.0846 |

[Полные результаты сравнения архитектур](results/architecture_comparison/architecture_results.csv)

## 8. Оптимизация процесса обучения

| Параметр | Значение |
|---|---|
| Architecture | ReLU + BatchNorm |
| Optimizer | SGD |
| Initial Learning Rate | 0.1 |
| Final Learning Rate | 0.00625 |
| Batch Size | 32 |
| Maximum Epochs | 30 |
| Completed Epochs | 30 |
| Best Epoch | 25 |
| Early Stopping Patience | 5 |
| Scheduler | ReduceLROnPlateau |
| Scheduler Factor | 0.5 |
| Scheduler Patience | 2 |
| Validation Accuracy | 98.48% |
| Training Accuracy | 99.93% |
| Training Time | 171.51 seconds |

Scheduler уменьшил Learning Rate четыре раза.

Early Stopping сработал на 30-й эпохе,
совпав с максимальным количеством эпох.

Лучшие веса сохранены на 25-й эпохе.

## 9. Итоговые результаты

| Metric | MNIST | FashionMNIST |
|---|---:|---:|
| Test Accuracy | 98.53% | 88.40% |
| Validation Accuracy | 98.48% | 88.80% |
| Test Loss | 0.0529 | 0.3414 |
| Precision Macro | 98.53% | 88.51% |
| Recall Macro | 98.52% | 88.40% |
| F1-score Macro | 98.52% | 88.39% |
| Test Samples | 10000 | 10000 |
| Correct Predictions | 9853 | 8840 |
| Incorrect Predictions | 147 | 1160 |

## 10. Визуализация результатов

### MNIST — Accuracy

![MNIST Accuracy](results/advanced_relu_bn_controls/accuracy.png)

### MNIST — Loss

![MNIST Loss](results/advanced_relu_bn_controls/loss.png)

### MNIST — Confusion Matrix

![MNIST Confusion Matrix](results/advanced_relu_bn_controls/test/confusion_matrix.png)

### FashionMNIST — Accuracy

![FashionMNIST Accuracy](results/fashion_mnist_baseline/accuracy.png)

### FashionMNIST — Loss

![FashionMNIST Loss](results/fashion_mnist_baseline/loss.png)

### FashionMNIST — Confusion Matrix

![FashionMNIST Confusion Matrix](results/fashion_mnist_baseline/test/confusion_matrix.png)

## 11. Структура проекта

```text
MNIST_Classification/
|
|-- checkpoints/
|   |-- advanced_relu_bn_controls/
|   |   `-- best_model.pt
|   `-- fashion_mnist_baseline/
|       `-- best_model.pt
|
|-- results/
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- data_loader.py
|   |-- model.py
|   |-- train.py
|   |-- evaluate.py
|   |-- visualization.py
|   |-- experiments.py
|   |-- fashion_mnist.py
|   |-- advanced_model.py
|   |-- advanced_train.py
|   |-- advanced_experiments.py
|   |-- final_evaluation.py
|   `-- final_fashion_evaluation.py
|
|-- tests/
|   `-- test_core.py
|
|-- main.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

## 12. Установка и запуск

Рекомендуемая среда: Python 3.13, Windows, CPU.

Создание виртуального окружения:

```powershell
py -3.13 -m venv .venv
```

Активация:

```powershell
.\.venv\Scripts\Activate.ps1
```

Установка зависимостей:

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Запуск базового обучения:

```powershell
python main.py
```

Запуск Grid Search:

```powershell
python -m src.experiments
```

Обучение FashionMNIST:

```powershell
python -c "from src.advanced_experiments import run_fashion_experiment; run_fashion_experiment()"
```

Сравнение архитектур:

```powershell
python -m src.advanced_experiments
```

Обучение с Early Stopping и Scheduler:

```powershell
python -m src.advanced_train
```

Итоговое тестирование MNIST:

```powershell
python -m src.final_evaluation
```

Итоговое тестирование FashionMNIST:

```powershell
python -m src.final_fashion_evaluation
```

Датасеты загружаются автоматически.
Веса двух итоговых моделей включены в репозиторий,
поэтому для итогового тестирования повторное
обучение не требуется.

## 13. TensorBoard

После выполнения обучения запустить:

```powershell
tensorboard --logdir runs --port 6006
```

Открыть в браузере:

http://localhost:6006

Доступные метрики:

- Train Loss
- Validation Loss
- Train Accuracy
- Validation Accuracy
- Learning Rate для расширенного обучения

## 14. Автоматизированное тестирование

Запуск тестов:

```powershell
python -m pytest -v
```

Результат:

```text
10 passed in 2.09s
```

Все десять тестовых случаев успешно пройдены.

## 15. Выводы

В ходе лабораторной работы разработана
полносвязная нейронная сеть на PyTorch.

Проведено исследование гиперпараметров,
функций активации, регуляризации,
нормализации и механизмов управления обучением.

Валидационная точность MNIST увеличилась
с 97.72% до 98.48%.

Итоговая точность на независимых тестовых
выборках составила:

- MNIST — 98.53%.
- FashionMNIST — 88.40%.

Batch Normalization показала наилучший
результат среди шести исследованных архитектур.

Дополнительное обучение с Learning Rate Scheduler
позволило повысить валидационную точность.

Полученные результаты относятся к исследованным
конфигурациям и фиксированному Seed 42.
Вклад отдельных механизмов расширенного обучения
независимо не оценивался.

Программная реализация проверена
автоматизированными тестами.

---

Лабораторная работа № 2 | PyTorch | 2026
