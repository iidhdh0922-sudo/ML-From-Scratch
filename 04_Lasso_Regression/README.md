# Lasso Regression from Scratch

NumPy를 사용하여 Lasso Regression을 직접 구현하고, Scikit-learn의 `Lasso`와 성능을 비교합니다.

## 1. Overview

Lasso Regression은 Linear Regression에 L1 Regularization을 적용한 선형 회귀 모델입니다.

일반적인 Linear Regression은 데이터에 가장 적합한 가중치(weight)와 편향(bias)을 학습합니다. 반면 Lasso Regression은 가중치의 절댓값 합에 페널티를 부여하여 불필요한 특성의 가중치를 0으로 만들 수 있습니다.

이를 통해 **Feature Selection** 효과를 얻을 수 있습니다.

## 2. Mathematical Background

### 2.1 Objective Function

Lasso Regression의 목적 함수는 다음과 같습니다.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2+\alpha\|w\|_1
$$

- $m$: 데이터 샘플 수
- $y_i$: 실제값
- $\hat{y}_i$: 예측값
- $w$: 가중치 벡터
- $b$: 편향
- $\alpha$: Regularization 강도
- $\|w\|_1$: 가중치의 L1 Norm

L1 Regularization은 다음과 같이 정의됩니다.

$$
\|w\|_1=\sum_{j=1}^{n}|w_j|
$$

$\alpha$가 커질수록 가중치에 더 큰 페널티가 적용됩니다. 따라서 일부 가중치가 정확히 0이 될 수 있습니다.

### 2.2 Gradient Descent

MSE Loss에 대한 가중치와 편향의 기울기는 다음과 같습니다.

$$
\frac{\partial MSE}{\partial w}
=\frac{2}{m}X^T(Xw+b-y)
$$

$$
\frac{\partial MSE}{\partial b}
=\frac{2}{m}\sum_{i=1}^{m}(\hat{y}_i-y_i)
$$

일반적인 Gradient Descent 업데이트는 다음과 같습니다.

$$
w_{\text{temp}}=w-\eta\frac{\partial MSE}{\partial w}
$$

$$
b=b-\eta\frac{\partial MSE}{\partial b}
$$

여기서 $\eta$는 Learning Rate입니다.

### 2.3 Proximal Gradient Descent (ISTA)

L1 Regularization은 절댓값 함수의 특성 때문에 0에서 미분할 수 없습니다.

따라서 이 구현에서는 Gradient Descent로 MSE를 최적화한 뒤, Proximal Operator를 적용하는 ISTA(Iterative Shrinkage-Thresholding Algorithm) 방식을 사용합니다.

Soft Thresholding Operator는 다음과 같습니다.

$$
w_{t+1}
=\operatorname{sign}(w_{\text{temp}})
\max(|w_{\text{temp}}|-\eta\alpha,0)
$$

이를 통해 가중치의 절댓값이 $\eta\alpha$보다 작으면 해당 가중치를 정확히 0으로 만듭니다.

편향 $b$에는 Regularization을 적용하지 않습니다.

## 3. Implementation

NumPy만을 사용하여 Lasso Regression을 구현했습니다.

주요 구현 내용은 다음과 같습니다.

- MSE Loss 기반 Gradient 계산
- Gradient Descent를 통한 가중치 및 편향 업데이트
- Proximal Operator를 이용한 Soft Thresholding
- Loss History 저장
- 새로운 데이터에 대한 예측

## 4. Experiments

### 4.1 Dataset

5개의 Feature를 갖는 임의의 데이터를 생성했습니다.

$$
X\in\mathbb{R}^{100\times5}
$$

실제 가중치는 다음과 같이 설정했습니다.

$$
w=
\begin{bmatrix}
3.0\\
0.0\\
1.5\\
0.0\\
5.0
\end{bmatrix}
$$

편향은 다음과 같습니다.

$$
b=2.0
$$

따라서 실제로 중요한 Feature는 $X_1$, $X_3$, $X_5$이며, $X_2$, $X_4$는 불필요한 Feature입니다.

### 4.2 Feature Visualization

각 Feature와 Target Variable $y$의 관계를 산점도로 시각화했습니다.

- $X_1$: 양의 상관관계
- $X_2$: 뚜렷한 선형 관계가 나타나지 않음
- $X_5$: 강한 양의 상관관계

### 4.3 Effect of Alpha

Regularization Parameter $\alpha$를 변경하면서 가중치의 변화를 관찰했습니다.

| Alpha | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $w_5$ | Zero Weights |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 3.027 | 0.068 | 1.489 | 0.080 | 4.996 | 0 |
| 0.1 | 2.943 | 0.013 | 1.450 | 0.021 | 4.949 | 0 |
| 0.5 | 2.669 | 0.000 | 1.264 | 0.000 | 4.753 | 2 |
| 1.0 | 2.332 | 0.000 | 1.028 | 0.000 | 4.507 | 2 |
| 5.0 | 0.000 | 0.000 | 0.000 | 0.000 | 2.545 | 4 |

**Analysis**

- $\alpha$가 증가할수록 가중치의 절댓값이 감소합니다.
- $\alpha=0.5$에서 불필요한 Feature인 $X_2$, $X_4$의 가중치가 0이 되었습니다.
- $\alpha=5.0$에서는 중요한 Feature의 가중치까지 0으로 감소했습니다.
- 따라서 Regularization Parameter를 적절하게 선택하는 것이 중요합니다.

### 4.4 Comparison with Scikit-learn

직접 구현한 Lasso Regression과 Scikit-learn의 `Lasso`를 비교했습니다.

두 구현의 목적 함수는 다음과 같이 정의됩니다.

**My Implementation**

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2+\alpha_{\text{my}}\|w\|_1
$$

**Scikit-learn**

$$
J(w)=\frac{1}{2m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2+\alpha_{\text{sklearn}}\|w\|_1
$$

두 목적 함수의 계수를 일치시키기 위해 다음 관계를 적용했습니다.

$$
\alpha_{\text{sklearn}}=\frac{\alpha_{\text{my}}}{2}
$$

비교 결과는 다음과 같습니다.

**My Lasso**

| Parameter | Value |
|---|---:|
| $w_1$ | 3.01873546 |
| $w_2$ | 0.06228787 |
| $w_3$ | 1.48542177 |
| $w_4$ | 0.07443441 |
| $w_5$ | 4.99164811 |
| Bias | 1.9272228303 |
| MSE | 0.2009732221 |

**Scikit-learn Lasso**

| Parameter | Value |
|---|---:|
| $w_1$ | 3.01873546 |
| $w_2$ | 0.06228787 |
| $w_3$ | 1.48542177 |
| $w_4$ | 0.07443441 |
| $w_5$ | 4.99164811 |
| Bias | 1.9272228303 |
| MSE | 0.2009732221 |

두 모델의 가중치, 편향, MSE가 거의 동일하게 나타났습니다.

이를 통해 직접 구현한 Lasso Regression이 Scikit-learn의 결과와 일치함을 확인했습니다.

## 5. Key Takeaways

이번 구현을 통해 다음 내용을 학습했습니다.

1. L1 Regularization의 수학적 원리와 목적 함수
2. L1 Regularization이 Feature Selection에 미치는 영향
3. Subgradient 방식과 Proximal Gradient Descent의 차이
4. Soft Thresholding Operator를 이용한 Sparse Weight 구현
5. Regularization Parameter $\alpha$에 따른 가중치 변화
6. Scikit-learn과 직접 구현한 모델의 결과 비교

특히 Proximal Gradient Descent를 적용하여 불필요한 Feature의 가중치를 정확히 0으로 만드는 과정을 구현했습니다.

## 6. Tech Stack

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## 7. References

- [Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow](https://github.com/ageron/handson-ml3)
- [Scikit-learn: Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [Proximal Algorithms](https://web.stanford.edu/~boyd/papers/prox_algs.html)
