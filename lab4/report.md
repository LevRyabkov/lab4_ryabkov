**Рябков Лев**  
**ИСУ: 467302**

# Лабораторная работа №4

## Цель работы

В этой лабораторной работе я реализовал две модели для бинарной классификации без использования нейросетевых фреймворков. Также я реализовал мини-батчевый градиентный спуск с Momentum и Nesterov, а затем Adam-подобную модификацию оптимизатора.

## Данные

Я использовал два набора данных из условия работы.

```python
X, y = make_moons(n_samples=400, noise=0.15, random_state=467302)
```

```python
X, y = make_classification(n_samples=200, n_features=5, n_redundant=2,
                           random_state=467302, n_informative=2,
                           n_clusters_per_class=2, n_classes=2)
```

Данные были разделены на тренировочную, валидационную и тестовую части в пропорции `60% / 20% / 20%`. Масштабирование признаков я выполнял через `StandardScaler`. Скалер обучался только на тренировочной части, чтобы не было утечки данных из валидационной и тестовой выборок.

## Реализованные модели

Первая модель имеет вид: линейный слой, BReLU, линейный слой, Sigmoid. BReLU ограничивает значения скрытого слоя снизу нулём и сверху единицей.

$$
\operatorname{BReLU}(z)=\min(\max(z,0),1)
$$

Выходной слой использует сигмоиду.

$$
\sigma(z)=rac{1}{1+e^{-z}}
$$

Вторая модель — это перцептрон с одним скрытым слоем. В скрытом слое я использовал ReLU, а на выходе также использовал Sigmoid.

$$
\operatorname{ReLU}(z)=\max(0,z)
$$

Для обучения использовалась бинарная cross-entropy.

$$
L(y,\hat y)=-rac{1}{m}\sum_{i=1}^m\left(y_i\log(\hat y_i)+(1-y_i)\log(1-\hat y_i)ight)
$$

## Оптимизация

В работе реализованы два оптимизатора.

1. `MiniBatchSGD` — стохастический градиентный спуск с настраиваемым размером батча, Momentum и Nesterov.
2. `AdamModified` — Adam-подобный метод, в котором первый момент реализует Momentum/Nesterov, а второй момент реализует RMSProp.

Гиперпараметры я подбирал по валидационной выборке. Лучшей считалась модель с минимальным значением `validation loss`. Тестовая выборка использовалась только для финальной проверки качества.

## Результаты

| Датасет | Модель | Оптимизатор | Скрытых нейронов | lr | batch | Лучшая эпоха | Train loss | Val loss | Test loss | Train acc | Val acc | Test acc | Матрица ошибок |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| make_moons | BReLU + Sigmoid | SGD + Nesterov | 32 | 0.03 | 32 | 354 | 0.0148 | 0.0148 | 0.0304 | 1.0000 | 1.0000 | 0.9875 | [[40, 0], [1, 39]] |
| make_moons | Perceptron | AdamModified | 16 | 0.01 | 32 | 142 | 0.0109 | 0.0202 | 0.0388 | 1.0000 | 0.9875 | 0.9750 | [[40, 0], [2, 38]] |
| make_classification | BReLU + Sigmoid | SGD + Nesterov | 16 | 0.03 | 32 | 73 | 0.1389 | 0.2687 | 0.2416 | 0.9583 | 0.8750 | 0.9000 | [[17, 3], [1, 19]] |
| make_classification | Perceptron | SGD + Nesterov | 16 | 0.03 | 32 | 74 | 0.1422 | 0.2387 | 0.2114 | 0.9500 | 0.9000 | 0.9250 | [[18, 2], [1, 19]] |

Матрица ошибок записана в формате `[[TN, FP], [FN, TP]]`.

## Графики обучения

### make_moons

![BReLU + Sigmoid, loss](./img/make_moons_BReLU_Sigmoid_loss.png)

![BReLU + Sigmoid, accuracy](./img/make_moons_BReLU_Sigmoid_accuracy.png)

![BReLU + Sigmoid, decision boundary](./img/make_moons_BReLU_Sigmoid_boundary.png)

![Perceptron, loss](./img/make_moons_Perceptron_loss.png)

![Perceptron, accuracy](./img/make_moons_Perceptron_accuracy.png)

![Perceptron, decision boundary](./img/make_moons_Perceptron_boundary.png)

### make_classification

![BReLU + Sigmoid, loss](./img/make_classification_BReLU_Sigmoid_loss.png)

![BReLU + Sigmoid, accuracy](./img/make_classification_BReLU_Sigmoid_accuracy.png)

![Perceptron, loss](./img/make_classification_Perceptron_loss.png)

![Perceptron, accuracy](./img/make_classification_Perceptron_accuracy.png)

## Вывод

Я реализовал обе модели и обучил их на двух датасетах из условия. На `make_moons` модели показали высокое качество, потому что скрытый слой позволяет строить нелинейную границу между классами. На `make_classification` качество получилось немного ниже, так как задача содержит больше признаков и два кластера на класс. Лучшие модели выбирались по валидационной ошибке, после чего итоговое качество считалось на тестовой выборке.
