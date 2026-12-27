# Decision Tree Classifier

NumPy를 이용해 Decision Tree Classifier를 직접 구현하고, scikit-learn과 비교하며 알고리즘의 동작 원리와 가지치기(Pruning)를 학습한 프로젝트입니다.

## 1. Overview

Decision Tree는 데이터를 여러 조건에 따라 반복적으로 분할하여 예측을 수행하는 지도학습 알고리즘입니다.

본 프로젝트에서는 **CART(Classification and Regression Trees)** 방식의 분류 트리를 구현했습니다.

주요 구현 내용:

- Gini Impurity를 이용한 최적 분할 탐색
- Recursive Tree Construction
- Prediction 및 Accuracy Evaluation
- Pre-pruning을 통한 트리 복잡도 제한
- Cost Complexity Pruning (CCP)
- Weakest Link Pruning
- scikit-learn과 구현 결과 비교

## 2. Algorithm

### 2.1 Gini Impurity

Gini Impurity는 특정 노드에 포함된 데이터의 클래스가 얼마나 혼합되어 있는지를 측정하는 지표입니다.

\[
Gini(S)=1-\sum_{k=1}^{K}p_k^2
\]

- \(K\): 클래스의 개수
- \(p_k\): 노드 내 클래스 \(k\)의 비율

Gini Impurity가 0이면 해당 노드의 모든 데이터가 동일한 클래스에 속합니다.

### 2.2 Best Split

각 Feature의 고유한 값들을 정렬한 뒤, 인접한 값 사이의 중간점을 후보 Threshold로 사용합니다.

\[
t_i=\frac{v_i+v_{i+1}}{2}
\]

각 후보 분할에 대해 다음과 같은 Weighted Gini Impurity를 계산합니다.

\[
Gini_{split}=
\frac{N_L}{N}Gini(L)
+
\frac{N_R}{N}Gini(R)
\]

가중 평균 Gini Impurity가 가장 낮아지는 Feature와 Threshold를 선택합니다.

### 2.3 Recursive Tree Construction

선택된 분할 조건을 기준으로 데이터를 Left와 Right 노드로 나누고, 동일한 과정을 재귀적으로 반복합니다.

다음 조건 중 하나를 만족하면 분할을 종료합니다.

- 모든 데이터가 동일한 클래스에 속하는 경우
- 최대 깊이(`max_depth`)에 도달한 경우
- 최소 분할 샘플 수(`min_samples_split`)를 만족하지 못하는 경우
- 더 이상 유효한 분할을 찾지 못하는 경우

### 2.4 Cost Complexity Pruning

Decision Tree는 깊이가 깊어질수록 훈련 데이터에 과적합될 가능성이 높아집니다.

이를 방지하기 위해 Cost Complexity Pruning을 구현했습니다.

\[
R_\alpha(T)=R(T)+\alpha |T|
\]

- \(R(T)\): 트리의 Leaf 노드들이 가지는 전체 Risk
- \(|T|\): Leaf 노드의 개수
- \(\alpha\): 모델 복잡도에 대한 패널티

본 구현에서는 Gini Impurity를 기반으로 노드의 Risk를 계산합니다.

\[
R(t)=\frac{N_t}{N}Gini(t)
\]

특정 노드를 하나의 Leaf로 대체했을 때의 유효 복잡도 파라미터는 다음과 같습니다.

\[
\alpha_{eff}(t)=
\frac{R(t)-R(T_t)}
{|T_t|-1}
\]

- \(R(t)\): 해당 노드를 Leaf로 대체했을 때의 Risk
- \(R(T_t)\): 해당 노드 아래 Subtree의 전체 Risk
- \(|T_t|\): Subtree의 Leaf 개수

이 값을 기준으로 가장 작은 유효 복잡도 파라미터를 가진 Subtree부터 제거하는 Weakest Link Pruning을 구현했습니다.

## 3. Dataset & Experimental Setup

**Dataset:** Iris Dataset

| Parameter | Value |
|---|---|
| Dataset | Iris |
| Samples | 150 |
| Features | 4 |
| Classes | 3 |
| Train / Test Split | 80% / 20% |
| Random State | 42 |
| Stratify | True |
| Criterion | Gini |
| Max Depth | 5 |

## 4. Experimental Results

### 4.1 Initial Decision Tree

| Metric | Score |
|---|---:|
| Train Accuracy | 1.0000 |
| Test Accuracy | 0.9333 |
| Number of Leaves | 8 |
| Tree Depth | 5 |

초기 트리는 훈련 데이터를 완벽하게 분류했지만, 테스트 정확도는 93.33%였습니다.

### 4.2 Cost Complexity Pruning

서로 다른 CCP Alpha 값에 따른 트리 복잡도와 성능을 비교했습니다.

| CCP Alpha | Leaves | Train Accuracy | Test Accuracy |
|---:|---:|---:|---:|
| 0.000000 | 8 | 1.0000 | 0.9333 |
| 0.006250 | 6 | 0.9917 | **0.9667** |
| 0.008114 | 4 | 0.9833 | **0.9667** |
| 0.033929 | 3 | 0.9667 | 0.9333 |
| 0.270677 | 2 | 0.6667 | 0.6667 |
| 0.333333 | 1 | 0.3333 | 0.3333 |

가지치기를 통해 Leaf 개수를 8개에서 6개로 줄였을 때 테스트 정확도가 93.33%에서 96.67%로 상승했습니다.

이는 초기 트리가 일부 훈련 데이터에 과적합되어 있었으며, 적절한 가지치기가 일반화 성능을 개선할 수 있음을 보여줍니다.

### 4.3 CCP Alpha Path Comparison

직접 구현한 CCP Alpha Path와 scikit-learn의 결과를 비교했습니다.

**NumPy Implementation**
```python
[0.         0.00625    0.00811404
 0.03392857 0.27067669 0.33333333]
```

**Scikit-learn**
```python
[0.         0.00625    0.00811404
 0.03392857 0.27067669 0.33333333]
```

이번 Iris 데이터셋과 실험 설정에서는 두 구현의 CCP Alpha Path가 일치했습니다.

## 5. Visualization

실험 결과를 네 가지 관점에서 시각화했습니다.

1. **Decision Boundary:** Petal Length와 Petal Width를 이용한 결정 영역 시각화. 나머지 두 Feature는 평균값으로 고정했습니다.
2. **Decision Tree Structure:** 노드별 분할 조건, Gini Impurity, 샘플 수 및 클래스 분포 확인.
3. **Complexity vs Accuracy:** CCP Alpha에 따른 Train/Test Accuracy와 Leaf 개수 변화.
4. **Cost Complexity Pruning Path:** 가지치기에 따른 전체 Leaf Impurity와 Leaf 개수 변화.

## 6. Key Takeaways

이번 구현을 통해 다음 내용을 학습했습니다.

- Decision Tree는 Feature와 Threshold를 선택하여 데이터를 재귀적으로 분할합니다.
- Gini Impurity는 노드의 클래스 불순도를 측정하며, Weighted Gini를 최소화하는 방향으로 분할이 이루어집니다.
- 트리의 깊이가 깊어지면 훈련 데이터에 과적합될 수 있습니다.
- Pre-pruning은 트리 생성 과정에서 복잡도를 제한하고, Post-pruning은 생성된 트리의 불필요한 가지를 제거합니다.
- Cost Complexity Pruning은 모델의 예측 Risk와 복잡도 사이의 Trade-off를 조절합니다.
- 적절한 가지치기는 모델의 복잡도를 낮추면서 일반화 성능을 향상시킬 수 있습니다.

## 7. Limitations

현재 구현은 학습 목적으로 단순화되어 있습니다.

- 클래스 레이블은 0부터 시작하는 연속적인 정수라고 가정합니다.
- 연속형 Feature를 대상으로 구현했습니다.
- `min_samples_leaf`, 결측치 처리, 범주형 Feature 처리는 구현하지 않았습니다.
- Weakest Link Pruning에서 동일한 유효 Alpha를 갖는 여러 Subtree의 동시 제거는 별도로 처리하지 않았습니다.

---

**Implementation:** NumPy  
**Reference:** Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow  
**Validation:** Scikit-learn
