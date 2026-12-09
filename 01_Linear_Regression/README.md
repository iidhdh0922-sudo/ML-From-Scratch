# ML-From-Scratch
Implementing Machine Learning and Deep Learning algorithms from scratch using NumPy and PyTorch.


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
제곱한 뒤, 모든 학습 데이터에 대해 평균을 계산한 값이다. 여기서 사용하는 선형 회귀는 이 MSE를 사용한다.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
$$

Where:
- $m$: Number of training samples
- $\hat{y}^{(i)}$: Predicted value of the i-th sample
- $y^{(i)}$: Actual value of the i-th sample
- $J(w,b)$: Mean Squared Error

손실함수의 목적은 MSE를 최소화 하는 최적의 파라미터 $w$와 $b$를 찾는 것이다.



### 2.3 Gradient Descent

Gradient Descent is an optimization algorithm that minimizes
the loss function by iteratively updating model parameters.

The parameters are updated in the opposite direction of the
gradient, which indicates the direction of the steepest increase.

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







