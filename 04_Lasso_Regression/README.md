# Lasso Regression from Scratch

NumPy를 사용하여 Lasso Regression을 직접 구현하고, L1 Regularization과 Proximal Gradient Descent(ISTA)의 동작 원리를 실험합니다.

## 1. Overview

Lasso Regression은 Linear Regression에 **L1 Regularization**을 적용한 모델입니다.

L1 Regularization은 가중치의 절댓값 합에 페널티를 부여하여 불필요한 특성의 가중치를 0으로 만들 수 있습니다.

이를 통해 모델의 복잡도를 줄이고 Feature Selection 효과를 얻을 수 있습니다.

## 2. Mathematical Background

### 2.1 Objective Function

Lasso Regression의 목적함수는 다음과 같습니다.

\[
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(y_i-\hat y_i)^2
+\alpha\sum_{j=1}^{n}|w_j|
\]

- \(m\): Number of samples
- \(n\): Number of features
- \(w\): Weight vector
- \(b\): Bias
- \(\alpha\): Regularization strength

첫 번째 항은 Mean Squared Error(MSE)이고, 두 번째 항은 L1 Regularization입니다.

\(\alpha\)가 커질수록 가중치에 대한 페널티가 강해집니다.

### 2.2 Subgradient Descent

L1 Regularization은 \(w=0\)에서 미분할 수 없으므로 Subgradient를 사용하여 최적화할 수 있습니다.

가중치에 대한 업데이트 식은 다음과 같습니다.

\[
w \leftarrow w-\eta\left(
\frac{2}{m}X^T(Xw+b-y)+\alpha\operatorname{sign}(w)
\right)
\]

Bias는 Regularization의 영향을 받지 않습니다.

\[
b \leftarrow b-\eta\frac{2}{m}\sum_{i=1}^{m}(\hat y_i-y_i)
\]

이 방식은 L1 Regularization을 직접 Subgradient로 처리하지만, 가중치가 정확히 0이 되지 않을 수 있습니다.

### 2.3 Proximal Gradient Descent (ISTA)

Lasso의 L1 Regularization을 효과적으로 처리하기 위해 Proximal Gradient Descent를 구현합니다.

먼저 MSE에 대한 Gradient Descent를 수행합니다.

\[
w_{\text{temp}}=w-\eta\nabla f(w)
\]

이후 Proximal Operator인 Soft Thresholding을 적용합니다.

\[
w_{t+1}=\operatorname{sign}(w_{\text{temp}})
\max(|w_{\text{temp}}|-\eta\alpha,0)
\]

Soft Thresholding은 가중치의 절댓값이 임계값보다 작으면 정확히 0으로 만듭니다.

이를 통해 Lasso의 핵심 특징인 **Sparsity**를 구현할 수 있습니다.

## 3. Implementation

NumPy를 이용하여 다음 두 가지 최적화 방식을 구현했습니다.

| Method | Description |
|---|---|
| Subgradient Descent | L1 Regularization의 Subgradient를 직접 계산 |
| Proximal Gradient Descent (ISTA) | Gradient Descent 이후 Soft Thresholding 적용 |

최종 구현은 Proximal Gradient Descent 기반으로 구성했습니다.

### Main Components

- Weight and Bias initialization
- MSE Gradient calculation
- Gradient Descent
- Soft Thresholding
- Loss tracking
- Prediction

## 4. Experiments

### 4.1 Dataset

직접 생성한 Synthetic Dataset을 사용했습니다.

- Number of samples: 100
- Number of features: 5
- True weights: `[3.0, 0.0, 1.5, 0.0, 5.0]`
- True bias: `2.0`
- Gaussian noise: Standard deviation = 0.5

실제 데이터 생성 과정에서 X2와 X4의 가중치를 0으로 설정하여 Lasso의 Feature Selection 효과를 확인할 수 있도록 구성했습니다.

### 4.2 Data Visualization

X1, X2, X5와 Target Variable \(y\) 사이의 관계를 산점도로 시각화했습니다.

### 4.3 Effect of Regularization Strength

다양한 \(\alpha\) 값에 따른 가중치 변화를 비교했습니다.

| Alpha | X1 | X2 | X3 | X4 | X5 | Zero Weights |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 3.0271 | 0.0678 | 1.4894 | 0.0804 | 4.9964 | 0 |
| 0.1 | 2.9434 | 0.0131 | 1.4500 | 0.0210 | 4.9490 | 0 |
| 0.5 | 2.6692 | 0 | 1.2636 | 0 | 4.7528 | 2 |
| 1.0 | 2.3323 | 0 | 1.0280 | 0 | 4.5070 | 2 |
| 5.0 | 0 | 0 | 0 | 0 | 2.5450 | 4 |

**Analysis**

- Alpha가 증가할수록 가중치의 절댓값이 감소합니다.
- Alpha = 0.5부터 불필요한 특성 X2와 X4의 가중치가 정확히 0이 됩니다.
- Alpha가 지나치게 커지면 실제로 중요한 특성의 가중치까지 감소합니다.

이를 통해 L1 Regularization이 Feature Selection에 활용될 수 있음을 확인했습니다.

### 4.4 Scikit-learn Comparison

직접 구현한 모델과 Scikit-learn의 Lasso를 비교했습니다.

동일한 목적함수를 사용하기 위해 Regularization parameter를 다음과 같이 변환했습니다.

\[
\alpha_{\text{sklearn}}=\frac{\alpha_{\text{ours}}}{2}
\]

**Experimental Settings**

- Learning rate: 0.01
- Iterations: 5,000
- Alpha (My Lasso): 0.01
- Alpha (Scikit-learn): 0.005

**Results**

| Metric | My Lasso | Scikit-learn |
|---|---:|---:|
| Weight 1 | 3.01873546 | 3.01873546 |
| Weight 2 | 0.06228787 | 0.06228787 |
| Weight 3 | 1.48542177 | 1.48542177 |
| Weight 4 | 0.07443441 | 0.07443441 |
| Weight 5 | 4.99164811 | 4.99164811 |
| Bias | 1.92722283 | 1.92722283 |
| MSE | 0.20097322 | 0.20097322 |

두 구현의 가중치, Bias, MSE가 거의 동일하게 나타났습니다.

이를 통해 직접 구현한 ISTA가 Scikit-learn의 Coordinate Descent 기반 Lasso와 동일한 해에 수렴했음을 확인했습니다.

## 5. Key Takeaways

이번 구현을 통해 다음 내용을 학습했습니다.

- L1 Regularization의 수학적 원리
- Subgradient Descent를 이용한 Lasso 최적화
- Proximal Gradient Descent(ISTA)의 원리
- Soft Thresholding의 수학적 유도와 구현
- Regularization strength에 따른 Sparsity 변화
- Scikit-learn과 직접 구현한 모델의 결과 비교

## 6. Tech Stack

- Python
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## 7. References

- [Scikit-learn: Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)
- [Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow](https://github.com/ageron/handson-ml3)
