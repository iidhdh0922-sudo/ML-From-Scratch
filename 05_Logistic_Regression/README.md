# Logistic Regression from Scratch

NumPy를 사용하여 Logistic Regression을 직접 구현하고, Scikit-learn의 구현과 비교합니다.

## 1. Overview

Logistic Regression은 입력 데이터를 바탕으로 특정 클래스에 속할 확률을 예측하는 지도학습 알고리즘입니다.

선형 회귀와 달리 예측값을 Sigmoid 함수에 통과시켜 0과 1 사이의 확률로 변환합니다.

이번 프로젝트에서는 Binary Classification을 대상으로 다음 내용을 구현합니다.

- Sigmoid Function
- Binary Cross-Entropy Loss
- Gradient Descent
- Numerical Gradient Verification
- Decision Boundary Visualization
- Threshold Experiment
- Scikit-learn Comparison

## 2. Mathematical Background

### 2.1 Linear Combination

입력 데이터와 가중치의 선형 결합을 계산합니다.

$$
z=Xw+b
$$

- $X$: Input Features
- $w$: Weights
- $b$: Bias
- $z$: Linear Combination

### 2.2 Sigmoid Function

선형 결합 결과를 0과 1 사이의 값으로 변환합니다.

$$
\sigma(z)=\frac{1}{1+e^{-z}}
$$

예측 확률은 다음과 같습니다.

$$
\hat{y}=\sigma(Xw+b)
$$

일반적으로 예측 확률이 0.5 이상이면 Class 1, 0.5 미만이면 Class 0으로 분류합니다.

Sigmoid의 미분은 다음과 같습니다.

$$
\frac{d\sigma(z)}{dz} = \sigma(z)(1-\sigma(z))
$$

### 2.3 Binary Cross-Entropy

Binary Classification에서는 Binary Cross-Entropy(BCE)를 손실함수로 사용합니다.

$$
J(w,b)=-\frac{1}{m}\sum_{i=1}^{m}
\left[
y_i\log(\hat{y}_i)
+(1-y_i)\log(1-\hat{y}_i)
\right]
$$

실제 정답이 1인 경우:

$$
L=-\log(\hat{y})
$$

실제 정답이 0인 경우:

$$
L=-\log(1-\hat{y})
$$

모델이 잘못된 예측에 높은 확신을 가질수록 큰 손실이 발생합니다.

### 2.4 Gradient Derivation

Binary Cross-Entropy를 Sigmoid의 출력값으로 미분하면 다음과 같습니다.

$$
\frac{\partial L}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1-y}{1-\hat{y}}
$$

Sigmoid의 미분을 적용하면,

$$
\frac{\partial \hat{y}}{\partial z} = \hat{y}(1-\hat{y})
$$

Chain Rule에 의해 다음과 같이 정리됩니다.

$$
\boxed{
\frac{\partial L}{\partial z} = \hat{y}-y
}
$$

이를 이용하여 가중치에 대한 Gradient를 유도합니다.

$$
z_i=w_1x_{i1}+w_2x_{i2}+\cdots+w_nx_{in}+b
$$

$$
\frac{\partial z_i}{\partial w_j}=x_{ij}
$$

따라서,

$$
\frac{\partial J}{\partial w_j} =
\frac{1}{m}\sum_{i=1}^{m}
(\hat{y}_i-y_i)x_{ij}
$$

행렬 형태로 표현하면 다음과 같습니다.

$$
\boxed{
dw=\frac{1}{m}X^T(\hat{y}-y)
}
$$

편향에 대한 Gradient는 다음과 같습니다.

$$
\boxed{
db=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)
}
$$

### 2.5 Gradient Descent

계산한 Gradient를 이용하여 가중치와 편향을 업데이트합니다.

$$
w:=w-\alpha dw
$$

$$
b:=b-\alpha db
$$

여기서 $\alpha$는 Learning Rate입니다.

## 3. Implementation

### 3.1 Sigmoid Function

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
```

### 3.2 Logistic Regression Class

```python
class LogisticRegression:

    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        self.w = None
        self.b = None
        self.loss_history = []

    def fit(self, X, y):
        m, n = X.shape

        self.w = np.zeros((n, 1))
        self.b = 0

        for _ in range(self.n_iterations):
            z = X @ self.w + self.b
            y_pred = sigmoid(z)

            loss = self.compute_loss(y, y_pred)
            self.loss_history.append(loss)

            error = y_pred - y

            dw = (1 / m) * (X.T @ error)
            db = (1 / m) * np.sum(error)

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

        return self

    def compute_loss(self, y, y_pred):
        epsilon = 1e-15

        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        loss = -np.mean(
            y * np.log(y_pred)
            + (1 - y) * np.log(1 - y_pred)
        )

        return loss

    def predict(self, X, threshold=0.5):
        z = X @ self.w + self.b
        y_pred = sigmoid(z)

        return (y_pred >= threshold).astype(int)
```

## 4. Experiments

### 4.1 Dataset

두 개의 클래스를 갖는 2차원 데이터를 생성했습니다.

```python
np.random.seed(42)

# Class 0
X0 = np.random.randn(50, 2) + np.array([2, 2])

# Class 1
X1 = np.random.randn(50, 2) + np.array([5, 5])

X = np.vstack([X0, X1])

y = np.vstack([
    np.zeros((50, 1)),
    np.ones((50, 1))
])
```

- Total Samples: 100
- Number of Features: 2
- Number of Classes: 2

### 4.2 Training Loss

- Learning Rate: 0.1
- Iterations: 1,000

학습 과정에서 Binary Cross-Entropy Loss를 기록하고 시각화했습니다.

**Result**

초기 손실은 약 0.693이며, 학습이 진행되면서 손실이 감소하고 수렴하는 모습을 확인했습니다.

### 4.3 Gradient Verification

해석적 미분(Analytical Gradient)과 수치 미분(Numerical Gradient)을 비교했습니다.

수치 미분은 Central Difference 방식을 사용했습니다.

$$
\frac{\partial J}{\partial w_j}
\approx
\frac{J(w_j+\epsilon)-J(w_j-\epsilon)}
{2\epsilon}
$$

$$
\frac{\partial J}{\partial b}
\approx
\frac{J(b+\epsilon)-J(b-\epsilon)}
{2\epsilon}
$$

**Result**

| Gradient | Analytical | Numerical |
|---|---:|---:|
| $dw_1$ | 0.01823740 | 0.01823740 |
| $dw_2$ | -0.11890277 | -0.11890277 |
| $db$ | 0.18408344219508135 | 0.18408344219511538 |

두 결과가 거의 동일함을 확인했습니다.

이를 통해 직접 유도한 Gradient가 구현에서도 올바르게 계산되는지 검증했습니다.

### 4.4 Train/Test Evaluation

데이터를 학습용과 테스트용으로 분리했습니다.

- Train: 80%
- Test: 20%
- Random State: 42
- Learning Rate: 0.1
- Iterations: 1,000

**Result**

| Metric | Accuracy |
|---|---:|
| Train Accuracy | 1.0000 |
| Test Accuracy | 1.0000 |

학습에 사용하지 않은 테스트 데이터에서도 모든 샘플을 정확하게 분류했습니다.

### 4.5 Threshold Experiment

기본 Threshold인 0.5를 변경하면서 분류 성능을 비교했습니다.

$$
\hat{y}=
\begin{cases}
1 & \hat{p}\geq t\\
0 & \hat{p}<t
\end{cases}
$$

여기서 $t$는 Classification Threshold입니다.

**Test Accuracy**

| Threshold | Accuracy |
|---:|---:|
| 0.3 | 1.0000 |
| 0.4 | 1.0000 |
| 0.5 | 1.0000 |
| 0.6 | 1.0000 |
| 0.7 | 0.9500 |

Threshold가 0.7일 때 실제 Class 1 데이터 하나를 Class 0으로 잘못 분류했습니다.

### 4.6 Classification Metrics

Threshold 0.7에서 Precision, Recall, F1-score를 계산했습니다.

**Result**

| Metric | Score |
|---|---:|
| Accuracy | 0.9500 |
| Precision | 1.0000 |
| Recall | 0.8750 |
| F1-score | 0.9333 |

평가 지표는 다음과 같이 계산됩니다.

$$
Precision=\frac{TP}{TP+FP}
$$

$$
Recall=\frac{TP}{TP+FN}
$$

$$
F1=2\cdot\frac{Precision\cdot Recall}{Precision+Recall}
$$

### 4.7 Confusion Matrix

Threshold 0.7에서의 Confusion Matrix입니다.

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 12 | 0 |
| Class 1 | 1 | 7 |

- TN: 12
- FP: 0
- FN: 1
- TP: 7

실제 Class 1 데이터 하나를 놓쳤지만, Class 0을 Class 1로 잘못 예측한 경우는 없었습니다.

### 4.8 Scikit-learn Comparison

직접 구현한 모델과 Scikit-learn의 Logistic Regression을 비교했습니다.

```python
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

sk_model = SklearnLogisticRegression(
    penalty=None,
    max_iter=10000
)

sk_model.fit(X_train, y_train.ravel())
```

**Model Parameters**

| Parameter | NumPy | Scikit-learn |
|---|---:|---:|
| $w_1$ | 0.9731 | 8.9100 |
| $w_2$ | 0.8235 | 8.5920 |
| $b$ | -5.8575 | -61.4389 |

**Accuracy Comparison**

| Metric | NumPy | Scikit-learn |
|---|---:|---:|
| Train Accuracy | 1.0000 | 1.0000 |
| Test Accuracy | 1.0000 | 1.0000 |

두 모델 모두 동일한 분류 정확도를 달성했습니다.

다만 가중치와 편향의 크기, 예측 확률에는 차이가 있었습니다.

이번 데이터는 클래스가 명확하게 분리되어 있어 정규화가 없는 Logistic Regression에서 유한한 최적 가중치가 존재하지 않을 수 있습니다.

또한 두 모델은 서로 다른 최적화 알고리즘과 종료 조건을 사용하므로 파라미터가 정확히 일치하지 않을 수 있습니다.

### 4.9 Decision Boundary Comparison

Decision Boundary는 예측 확률이 0.5인 지점입니다.

$$
P(y=1|X)=0.5
$$

Sigmoid의 입력이 0일 때 출력이 0.5이므로,

$$
w_1x_1+w_2x_2+b=0
$$

두 모델의 가중치와 편향은 달랐지만 Decision Boundary는 거의 동일한 위치에 형성됐습니다.

반면 가중치의 크기 차이로 인해 예측 확률의 변화 양상은 달랐습니다.

## 5. Key Takeaways

1. Logistic Regression은 선형 결합 결과에 Sigmoid를 적용하여 이진 분류를 수행합니다.
2. Binary Cross-Entropy는 분류 문제에 적합한 손실함수입니다.
3. Sigmoid와 BCE를 결합하면 Gradient가 $\hat{y}-y$로 간단하게 정리됩니다.
4. Chain Rule을 이용하여 가중치와 편향의 Gradient를 유도할 수 있습니다.
5. Numerical Gradient를 통해 직접 구현한 Gradient를 검증했습니다.
6. Classification Threshold에 따라 Precision과 Recall이 달라질 수 있습니다.
7. Confusion Matrix를 통해 TP, TN, FP, FN을 확인할 수 있습니다.
8. Scikit-learn과 비교하여 직접 구현한 모델의 분류 결과를 검증했습니다.

## 6. Tech Stack

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## 7. References

- Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow
- Scikit-learn Documentation: Logistic Regression

