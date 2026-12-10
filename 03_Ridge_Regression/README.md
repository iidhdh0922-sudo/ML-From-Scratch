# Ridge Regression from Scratch

선형 회귀에 L2 Regularization을 적용한 Ridge Regression을 NumPy만 사용하여 직접 구현합니다.

Linear Regression과의 비교를 통해 정규화의 효과를 확인하고, 다중공선성(Multicollinearity)이 존재하는 데이터에서 모델의 가중치와 일반화 성능이 어떻게 달라지는지 실험합니다.

## 1. Overview

Ridge Regression은 Linear Regression의 손실 함수에 가중치의 제곱합을 추가한 정규화 회귀 모델입니다.

L2 Regularization을 통해 가중치가 지나치게 커지는 것을 억제하여 모델의 복잡도를 조절합니다.

이를 통해 과적합을 완화하고, 특히 다중공선성이 존재하는 데이터에서 가중치 추정의 안정성을 높일 수 있습니다.

## 2. Mathematical Background

### 2.1 Linear Regression

Linear Regression의 예측 함수는 다음과 같습니다.

$$
\hat{y}=Xw+b
$$

Mean Squared Error(MSE)는 다음과 같이 정의됩니다.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
$$

여기서 $m$은 데이터 샘플의 수입니다.

### 2.2 L2 Regularization

Ridge Regression은 기존 MSE 손실 함수에 가중치의 제곱합을 추가합니다.

$$
J(w,b)=
\frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
+\alpha\sum_{j=1}^{n}w_j^2
$$

- $\alpha$: Regularization Strength
- $w_j$: 각 Feature에 대응하는 가중치
- $n$: Feature의 수

$\alpha$가 커질수록 가중치에 대한 페널티가 강해집니다.

Ridge Regression은 가중치를 0에 가깝게 축소하지만, 일반적으로 Lasso Regression과 달리 가중치를 정확히 0으로 만들지는 않습니다.

Bias $b$에는 정규화 항을 적용하지 않습니다.

### 2.3 Gradient Descent

손실 함수를 가중치 $w$에 대해 미분하면 다음과 같습니다.

$$
\frac{\partial J}{\partial w}
=
\frac{2}{m}X^T(Xw+b-y)+2\alpha w
$$

Bias에 대한 편미분은 다음과 같습니다.

$$
\frac{\partial J}{\partial b}
=
\frac{2}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})
$$

따라서 Gradient Descent 업데이트 식은 다음과 같습니다.

$$
w := w-\eta\left(
\frac{2}{m}X^T(\hat{y}-y)+2\alpha w
\right)
$$

$$
b := b-\eta\frac{2}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})
$$

여기서 $\eta$는 Learning Rate입니다.

### 2.4 Feature Scaling

Ridge Regression은 가중치의 크기에 페널티를 부여하기 때문에 Feature의 스케일이 서로 다르면 정규화 효과가 달라질 수 있습니다.

이를 방지하기 위해 Standardization을 적용합니다.

$$
X_{\text{scaled}}=\frac{X-\mu}{\sigma}
$$

- $\mu$: Training Data의 평균
- $\sigma$: Training Data의 표준편차

Test Data에는 Training Data에서 계산한 평균과 표준편차를 그대로 적용합니다.

## 3. Implementation

### 3.1 Linear Regression

Ridge Regression의 성능을 비교하기 위한 기준 모델입니다.

NumPy를 사용하여 Gradient Descent 기반 Linear Regression을 구현했습니다.

### 3.2 Ridge Regression

Linear Regression에 L2 Regularization을 추가하여 구현했습니다.

```python
class RidgeRegression:
  def __init__(self, learning_rate=0.01, n_iterations=1000, alpha=1.0):
    self.learning_rate = learning_rate
    self.n_iterations = n_iterations
    self.alpha = alpha
    self.w = None
    self.b = None
    self.loss_history = []

  def fit(self, X, y):
    m, n = X.shape

    self.w = np.zeros((n, 1))
    self.b = 0

    for _ in range(self.n_iterations):
      y_pred = X @ self.w + self.b
      error = y_pred - y

      loss = np.mean(error**2) + self.alpha * np.sum(self.w**2)
      self.loss_history.append(loss)

      dw = (2/m) * (X.T @ error) + 2 * self.alpha * self.w
      db = (2/m) * np.sum(error)

      self.w -= self.learning_rate * dw
      self.b -= self.learning_rate * db

    return self

  def predict(self, X):
    return X @ self.w + self.b
```

## 4. Experiments

### 4.1 Linear Regression vs Ridge Regression

먼저 다음과 같은 데이터를 생성했습니다.

$$
X \sim U(0,2)
$$

$$
y=4+3X+\epsilon
$$

여기서 $\epsilon$은 정규분포를 따르는 노이즈입니다.

동일한 데이터에 Linear Regression과 Ridge Regression을 적용하여 가중치를 비교했습니다.

| Model | Weight | Bias |
|---|---:|---:|
| Linear Regression | 2.7994 | 4.1819 |
| Ridge Regression ($\alpha=1$) | 0.7190 | 6.1438 |

Ridge Regression은 정규화 항의 영향으로 가중치가 작아졌습니다.

### 4.2 Effect of Alpha

Regularization Strength인 $\alpha$를 변경하면서 가중치와 MSE를 비교했습니다.

| Alpha | Weight | Bias | MSE |
|---:|---:|---:|---:|
| 0 | 2.7994 | 4.1819 | 0.8069 |
| 0.001 | 2.7915 | 4.1893 | 0.8068 |
| 0.01 | 2.7224 | 4.2542 | 0.8074 |
| 0.1 | 2.1761 | 4.7684 | 0.9303 |
| 1 | 0.7190 | 6.1438 | 2.2810 |
| 10 | 0.0938 | 6.7318 | 3.3168 |

$\alpha$가 커질수록 가중치가 작아지는 것을 확인했습니다.

반면 정규화가 지나치게 강해지면 모델이 데이터를 충분히 학습하지 못해 MSE가 증가할 수 있습니다.

### 4.3 Train/Test Evaluation

데이터를 Training Set 80%, Test Set 20%로 분리한 후 $\alpha$에 따른 성능을 비교했습니다.

| Alpha | Train MSE | Test MSE |
|---:|---:|---:|
| 0 | 0.8480 | 0.6595 |
| 0.001 | 0.8479 | 0.6586 |
| 0.01 | 0.8486 | 0.6522 |
| 0.1 | 0.9761 | 0.7441 |
| 1 | 2.3297 | 2.1706 |
| 10 | 3.3346 | 3.2794 |

이 실험에서는 $\alpha=0.01$일 때 가장 낮은 Test MSE를 기록했습니다.

정규화 강도가 너무 커지면 Underfitting이 발생할 수 있다는 점도 확인했습니다.

### 4.4 Multicollinearity

다중공선성은 독립 변수들 사이에 높은 상관관계가 존재하는 현상입니다.

다중공선성이 강하면 각 Feature의 개별적인 영향을 구분하기 어려워져 가중치 추정이 불안정해질 수 있습니다.

이를 확인하기 위해 10개의 Feature가 서로 강한 상관관계를 갖도록 데이터를 생성했습니다.

실험 데이터의 Feature 간 상관계수는 대부분 0.98 이상이었습니다.

Linear Regression과 Ridge Regression을 적용한 결과는 다음과 같습니다.

| Model | Train MSE | Test MSE |
|---|---:|---:|
| Linear Regression | 1.3432 | 1.9013 |
| Ridge Regression ($\alpha=1$) | 1.9490 | 1.6812 |

Linear Regression은 실제 가중치와 추정 가중치 사이에 큰 차이가 발생했습니다.

Ridge Regression은 가중치를 축소하여 Test MSE를 낮췄습니다.

### 4.5 Alpha Tuning with Multicollinearity

다중공선성이 강한 데이터에서 $\alpha$를 변경하며 성능을 비교했습니다.

| Alpha | Train MSE | Test MSE |
|---:|---:|---:|
| 0 | 1.3432 | 1.9013 |
| 0.001 | 1.3571 | 1.8953 |
| 0.01 | 1.4708 | 1.8572 |
| 0.1 | 1.7982 | 1.7619 |
| 0.5 | 1.9015 | 1.7053 |
| 1 | 1.9490 | 1.6812 |
| 2 | 2.0665 | 1.6647 |
| 5 | 2.5364 | 1.7164 |
| 10 | 3.2998 | 1.8806 |
| 20 | 4.3475 | 2.1523 |

이 실험에서는 $\alpha=2$일 때 가장 낮은 Test MSE를 기록했습니다.

$\alpha$가 증가하면서 Train MSE는 커졌지만, Test MSE는 일정 구간에서 감소했습니다.

이는 적절한 정규화가 모델의 일반화 성능을 개선할 수 있음을 보여줍니다.

### 4.6 Feature Scaling

Training Data의 평균과 표준편차를 사용하여 Feature Scaling을 적용했습니다.

```python
X_mean = np.mean(X_train_multi, axis=0)
X_std = np.std(X_train_multi, axis=0)

X_train_scaled = (X_train_multi - X_mean) / X_std
X_test_scaled = (X_test_multi - X_mean) / X_std
```

Scaling 적용 후에도 $\alpha$에 따른 성능 변화는 비슷하게 나타났습니다.

| Alpha | Train MSE | Test MSE |
|---:|---:|---:|
| 0 | 1.3395 | 1.8927 |
| 0.001 | 1.3534 | 1.8872 |
| 0.01 | 1.4671 | 1.8524 |
| 0.1 | 1.7965 | 1.7618 |
| 0.5 | 1.9008 | 1.7058 |
| 1 | 1.9468 | 1.6818 |
| 2 | 2.0594 | 1.6646 |
| 5 | 2.5131 | 1.7119 |
| 10 | 3.2606 | 1.8708 |
| 20 | 4.3014 | 2.1395 |

Scaling 이후에도 $\alpha=2$에서 가장 낮은 Test MSE를 기록했습니다.

### 4.7 Scikit-learn Comparison

직접 구현한 Ridge Regression과 Scikit-learn의 Ridge를 비교했습니다.

동일한 정규화 효과를 비교하기 위해 Scikit-learn의 `alpha`에는 Training Sample 수와 직접 구현 모델의 `alpha`를 곱한 값을 사용했습니다.

```python
from sklearn.linear_model import Ridge

alpha = 2.0

my_model = RidgeRegression(
    learning_rate=0.01,
    n_iterations=5000,
    alpha=alpha
)

my_model.fit(X_train_scaled, y_train_multi)

sk_model = Ridge(
    alpha=len(X_train_scaled) * alpha
)

sk_model.fit(X_train_scaled, y_train_multi.ravel())
```

비교 결과는 다음과 같습니다.

**My Model Weights**
```text
[-0.1784751  -0.18461003 -0.21281686 -0.17763845
 -0.21755698 -0.19162175 -0.20599784 -0.18841033
 -0.18904496 -0.18464302]
```

**Scikit-learn Weights**
```text
[-0.1784751  -0.18461003 -0.21281686 -0.17763845
 -0.21755698 -0.19162175 -0.20599784 -0.18841033
 -0.18904496 -0.18464302]
```

| Model | Bias |
|---|---:|
| My Model | 3.1631217381 |
| Scikit-learn | 3.1631217381 |

두 모델의 가중치와 Bias가 거의 동일하게 나타났습니다.

이를 통해 직접 구현한 Ridge Regression이 Scikit-learn의 구현과 일치하는 결과를 내는 것을 확인했습니다.

## 5. Key Takeaways

- Ridge Regression은 L2 Regularization을 통해 가중치의 크기를 제한합니다.
- $\alpha$가 증가할수록 가중치가 작아지지만, 지나치게 큰 값은 Underfitting을 유발할 수 있습니다.
- 적절한 Regularization Strength는 Test MSE를 개선할 수 있습니다.
- 다중공선성이 강한 데이터에서 Ridge Regression은 가중치 추정의 불안정성을 완화하고 일반화 성능을 개선할 수 있습니다.
- Feature Scaling은 정규화의 영향을 Feature 간에 보다 일관되게 적용하는 데 도움이 됩니다.
- 직접 구현한 모델과 Scikit-learn의 결과를 비교하여 구현의 정확성을 검증했습니다.

## 6. Tech Stack

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## 7. References

- Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow
- Scikit-learn Documentation: [Ridge Regression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)

