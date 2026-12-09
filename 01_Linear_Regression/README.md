# ML-From-Scratch
머신러닝과 딥러닝 알고리즘을 numpy와 pytorch를 이용해 from-scratch로 구현합니다.

# Linear Regression from Scratch
선형 회귀 모델을 sklearn과 같은 머신러닝 라이브러리를 쓰지 않고, 
numpy만을 사용하여 from-scratch로 구현합니다.

## 1. Overview
선형 회귀 모델은 데이터에 가장 적합한 직선을 찾는 알고리즘으로, 
가중치 w와 편향 b를 최적화하는 것을 목표로 합니다.

이 구현에서는 다음 내용들을 다룹니다.
- Simple Linear Regression
- Multiple Linear Regression
- Batch Gradient Descent
- Mean Squared Error (MSE)
- Analytical Gradient Calculation
- Numerical Gradient Checking

구현은 예측값과 파라미터 값을 scikit-learn 모델과 비교해 
검증하였습니다.

## 2. Mathematical Background

### 2.1 Hypothesis Function
선형 회귀는 입력 특성과 파라미터의 선형 결합을 이용해 예측값을 생성합니다.

**Simple Linear Regression**

$$
\hat{y} = wx + b
$$

**Multiple Linear Regression**

$$
\hat{y} = Xw + b
$$

Where:
- ($X$): Input features
- ($w$): Model weights
- ($b$): Bias
- ($$hat{y}$$): Predicted value


### 2.2 Loss Function — Mean Squared Error (MSE)

MSE는 모델의 예측값과 해당 데이터의 실제 레이블 값의 차이를
제곱한 뒤, 모든 학습 데이터에 대해 평균을 계산한 값입니다. 여기서 사용하는 선형 회귀는 이 MSE를 사용합니다.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
$$

Where:
- $m$: Number of training samples
- $\hat{y}^{(i)}$: Predicted value of the i-th sample
- $y^{(i)}$: Actual value of the i-th sample
- $J(w,b)$: Mean Squared Error

손실함수의 목적은 MSE를 최소화하는 최적의 파라미터 $w$와 $b$를 찾는 것입니다.



### 2.3 Gradient Descent

경사하강법은 최적화 알고리즘으로, 파라미터를 반복적으로 업데이트하여 손실함수를 최소화합니다.
파라미터는 gradient의 반대 방향으로 업데이트되며, gradient는 가장 가파르게 증가하는 방향을 나타냅니다.

**Parameter Update**

$$
w := w - \alpha \frac{\partial J}{\partial w}
$$

$$
b := b - \alpha \frac{\partial J}{\partial b}
$$

Where:
- $\alpha$: Learning rate
- $\frac{\partial J}{\partial w}$: Gradient of the loss with respect to weights
- $\frac{\partial J}{\partial b}$: Gradient of the loss with respect to bias



### 2.4 Analytical Gradient Calculation

MSE의 기울기는 각 파라미터에 대해 편미분을 하여 수학적으로 유도됩니다.

**Weight Gradient**

$$
\frac{\partial J}{\partial w}
=\frac{2}{m}X^T(\hat{y}-y)
$$

**Bias Gradient**

$$
\frac{\partial J}{\partial b}
=\frac{2}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})
$$

두 기울기는 경사하강법을 통해 모델의 파라미터를 업데이트할 때 사용됩니다.


### 2.5 Numerical Gradient Checking

수치적 기울기 확인은 해석적으로 계산된 기울기를 수치적 근사를 사용해 검증하는 방법입니다.
이 방법은 유한 차분법(finite difference method)를 이용해 기울기를 근사적으로 계산합니다.

$$
\frac{\partial J}{\partial w_j}
\approx
\frac{J(w_j+\epsilon)-J(w_j-\epsilon)}{2\epsilon}
$$

$$
\frac{\partial J}{\partial b}
\approx
\frac{J(b+\epsilon)-J(b-\epsilon)}{2\epsilon}
$$

Where:
- $\epsilon$: Small perturbation value

수치적 근사를 통해 얻은 수치적 기울기와 해석적 기울기의 값을 비교해 기울기 계산의 
정확성을 검증합니다.

## 3. Implementation

NumPy를 사용하여 머신러닝 라이브러리에 의존하지 않고
선형 회귀 모델을 직접 구현하였습니다.

### 3.1 Model Structure

모델은 다음과 같은 메서드로 구성된 Python 클래스로 구현하였습니다.

- `__init__()`: 학습률과 반복 횟수를 초기화합니다.
- `fit()`: 배치 경사하강법을 사용하여 모델을 학습합니다.
- `predict()`: 학습된 파라미터를 사용하여 예측값을 생성합니다.

### 3.2 Learning Process

모델의 학습은 다음 순서로 진행됩니다.

1. 가중치와 편향을 0으로 초기화합니다.
2. 가설 함수를 사용하여 예측값을 계산합니다.
3. 예측값과 실제값의 오차를 계산합니다.
4. 가중치와 편향의 기울기를 계산합니다.
5. 경사하강법을 사용하여 파라미터를 업데이트합니다.
6. 지정된 반복 횟수만큼 위 과정을 반복합니다.

### 3.3 Implementation Details

- NumPy의 행렬 연산(`@`, `.T`)을 활용하여 효율적으로 계산합니다.
- 매 반복마다 학습 손실을 기록합니다.
- 단순 선형 회귀와 다중 선형 회귀를 모두 지원합니다.



## 4. Experiments

### 4.1 Simple Linear Regression

다음 관계식을 기반으로 합성 데이터를 생성하였습니다.

$$
y = 4 + 3x + \epsilon
$$

여기서 $\epsilon$은 가우시안 분포를 따르는 무작위 잡음입니다.

배치 경사하강법을 사용하여 모델을 학습하고,
학습된 파라미터와 회귀 직선을 확인하였습니다.

### 4.2 Multiple Linear Regression

세 개의 입력 특성을 가진 데이터를 생성하여
다중 선형 회귀의 구현이 올바르게 작동하는지 확인하였습니다.

### 4.3 Learning Rate Analysis

서로 다른 학습률을 적용하여
경사하강법의 수렴 과정에 미치는 영향을 확인하였습니다.

학습 과정에서 손실 변화를 기록하고 시각화하여
학습률에 따른 수렴 특성을 비교하였습니다.



## 5. Validation

### 5.1 Analytical vs. Numerical Gradient

유한 차분법을 사용하여 계산한 수치적 기울기와
해석적으로 계산한 기울기를 비교하였습니다.

두 결과가 거의 동일하게 나타났으며,
이를 통해 기울기 계산의 정확성을 확인하였습니다.

### 5.2 Scikit-learn Comparison

직접 구현한 모델을
`sklearn.linear_model.LinearRegression`과 비교하였습니다.

다음 항목을 비교하였습니다.

- 학습된 가중치
- 학습된 편향
- 예측값
- 평균 제곱 오차(MSE)

비교 결과 두 모델의 학습 파라미터와 예측값이
거의 동일하게 나타났습니다.


## 6. Results and Analysis

### 6.1 Simple Linear Regression

- 학습된 가중치: 3.3579
- 학습된 편향: 3.6131
- 최종 MSE: 1.1183
- Scikit-learn과의 최대 예측값 차이: 약 $8.88 \times 10^{-15}$

### 6.2 Multiple Linear Regression

- 학습된 가중치: [3.0904, 4.9642, 1.9892]
- 학습된 편향: 3.8901
- 최종 MSE: 1.1087
- Scikit-learn과의 최대 예측값 차이: 약 $5.33 \times 10^{-14}$

### 6.3 Analysis

- 단순 선형 회귀와 다중 선형 회귀가 모두 정상적으로 작동하는 것을 확인하였습니다.
- 수치적 기울기 검증을 통해 해석적 기울기 계산의 정확성을 확인하였습니다.
- 직접 구현한 모델이 Scikit-learn 모델과 거의 동일한 결과를 생성하였습니다.
- 학습률에 따라 경사하강법의 수렴 양상이 달라지는 것을 확인하였습니다.
