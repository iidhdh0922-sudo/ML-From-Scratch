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
- \(X\): Input features
- \(w\): Model weights
- \(b\): Bias
- \(\hat{y}\): Predicted value


### 2.2 Loss Function — Mean Squared Error (MSE)

The model minimizes the difference between predicted values
and actual values using Mean Squared Error.

$$
J(w,b)=\frac{1}{m}\sum_{i=1}^{m}(\hat{y}^{(i)}-y^{(i)})^2
$$

Where:
- $m$: Number of training samples
- $\hat{y}^{(i)}$: Predicted value of the i-th sample
- $y^{(i)}$: Actual value of the i-th sample
- $J(w,b)$: Mean Squared Error

The objective is to find the optimal parameters $w$ and $b$
that minimize the loss function.
