# Polynomial Regression from Scratch

NumPy를 사용하여 Polynomial Regression을 직접 구현하고, Scikit-learn의 Polynomial Regression과 결과를 비교합니다.

## 1. Overview

Polynomial Regression은 독립 변수와 종속 변수 사이의 비선형 관계를 모델링하기 위한 회귀 알고리즘입니다.

일반적인 Linear Regression은 다음과 같은 선형 관계를 학습합니다.

$$
\hat{y}=w_1x+b
$$

반면 Polynomial Regression은 입력 데이터의 거듭제곱을 새로운 Feature로 추가하여 비선형 관계를 표현합니다.

$$
\hat{y}=w_1x+w_2x^2+\cdots+w_dx^d+b
$$

여기서 $d$는 Polynomial Degree입니다.

Polynomial Feature Transformation을 통해 기존 Linear Regression을 활용하면서도 비선형 패턴을 학습할 수 있습니다.

## 2. Mathematical Background

### 2.1 Polynomial Feature Transformation

기존 입력 데이터 $X$를 다항식 Feature로 변환합니다.

하나의 Feature $x$에 대해 Degree가 $d$인 경우 다음과 같이 변환됩니다.

$$
X_{\text{poly}}=
\begin{bmatrix}
1 & x_1 & x_1^2 & \cdots & x_1^d\\
1 & x_2 & x_2^2 & \cdots & x_2^d\\
\vdots & \vdots & \vdots & \ddots & \vdots\\
1 & x_m & x_m^2 & \cdots & x_m^d
\end{bmatrix}
$$

따라서 변환된 데이터의 Shape은 다음과 같습니다.

$$
X_{\text{poly}}\in\mathbb{R}^{m\times(d+1)}
$$

이번 구현에서는 편향 $b$를 별도로 학습하므로, 변환된 데이터에서 첫 번째 열인 상수항을 제외하고 모델에 전달합니다.

### 2.2 Linear Regression

Polynomial Feature Transformation 이후에는 기존 Linear Regression을 사용합니다.

예측 함수는 다음과 같습니다.

$$
\hat{y}=X_{\text{poly}}w+b
$$

Loss Function은 Mean Squared Error(MSE)를 사용합니다.

$$
MSE=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
$$

가중치와 편향의 Gradient는 다음과 같습니다.

$$
\frac{\partial MSE}{\partial w}
=\frac{2}{m}X^T(\hat{y}-y)
$$

$$
\frac{\partial MSE}{\partial b}
=\frac{2}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)
$$

계산한 Gradient를 이용하여 Gradient Descent로 파라미터를 업데이트합니다.

### 2.3 Feature Scaling

Polynomial Degree가 증가하면 Feature의 값 범위가 크게 달라질 수 있습니다.

예를 들어 $x$의 값이 커질수록 $x^2$, $x^5$, $x^{10}$의 크기도 크게 증가할 수 있습니다.

이를 완화하기 위해 Standardization을 적용했습니다.

$$
X_{\text{scaled}}=\frac{X-\mu}{\sigma}
$$

- $\mu$: Feature의 평균
- $\sigma$: Feature의 표준편차

Train Data에서 계산한 평균과 표준편차를 Test Data에도 동일하게 적용합니다.

## 3. Implementation

NumPy를 사용하여 Polynomial Regression의 핵심 과정을 직접 구현했습니다.

주요 구현 내용은 다음과 같습니다.

- Polynomial Feature Transformation
- Linear Regression from Scratch
- Gradient Descent
- Feature Scaling (Standardization)
- Train/Test Split
- MSE Evaluation

### Polynomial Feature Transformation

`polynomial_features(X, degree)` 함수를 구현하여 입력 데이터를 지정한 차수의 다항식 Feature로 변환했습니다.

예를 들어 Degree가 2인 경우 다음과 같은 형태가 됩니다.

$$
x\rightarrow[1,x,x^2]
$$

실행 결과:

```text
Original X shape: (100, 1)
Transformed X shape: (100, 3)
```

## 4. Experiments

### 4.1 Dataset

다음과 같은 비선형 관계를 갖는 Synthetic Dataset을 생성했습니다.

$$
y=0.5x^2+x+2+\epsilon
$$

여기서 $\epsilon$은 정규분포를 따르는 Noise입니다.

데이터 구성:

- Samples: 100
- Features: 1
- Random Seed: 42
- Train/Test Split: 80/20

### 4.2 Polynomial Regression Visualization

Polynomial Degree를 각각 1, 2, 5, 10으로 설정하여 모델의 예측 곡선을 비교했습니다.

- Degree 1: 선형 모델로 비선형 관계를 충분히 표현하지 못함
- Degree 2: 데이터의 주요한 2차 패턴을 표현함
- Degree 5: 더 높은 차수의 다항식으로 데이터에 적합
- Degree 10: 모델의 복잡도가 더 높아짐

### 4.3 Scikit-learn Comparison

직접 구현한 Polynomial Regression과 Scikit-learn의 `PolynomialFeatures`, `LinearRegression`을 비교했습니다.

Scikit-learn에서는 다음과 같이 Pipeline을 구성했습니다.

```python
sk_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    SklearnLinearRegression()
)
```

비교 결과:

**My Model**

| Parameter | Value |
|---|---:|
| $w_1$ | 0.93366893 |
| $w_2$ | 0.56456263 |
| Bias | 1.78134581 |

**Scikit-learn**

| Parameter | Value |
|---|---:|
| $w_1$ | 0.93366893 |
| $w_2$ | 0.56456263 |
| Bias | 1.78134581 |

두 모델의 예측값 차이는 다음과 같습니다.

$$
\text{Max Prediction Difference}
=1.4877\times10^{-14}
$$

이를 통해 직접 구현한 모델의 예측 결과가 Scikit-learn의 결과와 거의 동일함을 확인했습니다.

### 4.4 Effect of Polynomial Degree

Degree에 따른 모델의 성능을 비교하기 위해 Train/Test Split을 적용하고 각각의 MSE를 측정했습니다.

| Degree | Train MSE | Test MSE |
|---:|---:|---:|
| 1 | 3.1593 | 2.5342 |
| 2 | 0.8147 | 0.6358 |
| 5 | 0.7859 | 0.6859 |
| 10 | 0.7818 | 0.7030 |

**Analysis**

- Degree 1은 비선형 데이터의 패턴을 충분히 학습하지 못했습니다.
- Degree 2는 가장 낮은 Test MSE를 기록했습니다.
- Degree 5와 10은 Train MSE가 더 낮아졌지만 Test MSE는 오히려 증가했습니다.
- 이 실험에서는 Degree 2가 가장 좋은 일반화 성능을 보였습니다.

모델의 차수가 증가한다고 항상 성능이 향상되는 것은 아닙니다. 모델 복잡도와 일반화 성능 사이의 균형이 중요합니다.

## 5. Key Takeaways

이번 구현을 통해 다음 내용을 학습했습니다.

1. Polynomial Feature Transformation의 원리
2. 다항식 Feature를 활용한 비선형 관계 모델링
3. 기존 Linear Regression을 활용한 Polynomial Regression 구현
4. Polynomial Degree에 따른 모델 복잡도 변화
5. Feature Scaling과 Train/Test Data 처리
6. Train MSE와 Test MSE를 이용한 일반화 성능 평가
7. Scikit-learn과 직접 구현한 모델의 예측 결과 비교

특히 Polynomial Regression은 새로운 회귀 알고리즘을 구현하는 것이 아니라, 입력 Feature를 다항식으로 변환한 뒤 기존 Linear Regression을 적용하는 방식이라는 점을 확인했습니다.
