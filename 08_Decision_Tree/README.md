# Decision Tree Classifier from Scratch

NumPy를 사용하여 Decision Tree Classifier를 직접 구현하고, Scikit-learn의 구현과 비교합니다.

## 1. Overview

Decision Tree는 입력 데이터를 여러 조건에 따라 반복적으로 분할하여 예측을 수행하는 지도학습 알고리즘입니다.

각 노드에서 최적의 Feature와 Threshold를 선택하고, 데이터를 재귀적으로 분할하면서 트리를 구성합니다.

이번 프로젝트에서는 CART(Classification and Regression Trees) 방식의 Binary Classification Tree를 구현합니다.

주요 구현 내용:

- Gini Impurity
- Weighted Gini Impurity
- Best Split Search
- Recursive Tree Construction
- Prediction and Accuracy Evaluation
- Pre-pruning
- Cost Complexity Pruning (CCP)
- Weakest Link Pruning
- CCP Alpha Path Calculation
- Scikit-learn Comparison
- Decision Boundary Visualization

## 2. Mathematical Background

### 2.1 Gini Impurity

Gini Impurity는 특정 노드에 포함된 데이터의 클래스가 얼마나 혼합되어 있는지를 측정하는 지표입니다.

$$
Gini(S)=1-\sum_{k=1}^{K}p_k^2
$$

- $K$: Number of Classes
- $p_k$: Proportion of Class $k$

Gini Impurity가 0이면 해당 노드의 모든 데이터가 동일한 클래스에 속합니다.

반대로 여러 클래스가 균등하게 섞여 있을수록 Gini Impurity가 커집니다.

### 2.2 Weighted Gini Impurity

Decision Tree는 각 노드에서 데이터를 두 그룹으로 분할합니다.

분할 이후의 전체 불순도를 계산하기 위해 각 자식 노드의 Gini Impurity에 데이터 비율을 반영합니다.

$$
Gini_{split}=
\frac{N_L}{N}Gini(L)
+
\frac{N_R}{N}Gini(R)
$$

- $N$: Number of Samples
- $N_L$: Number of Samples in Left Node
- $N_R$: Number of Samples in Right Node

각 Feature와 Threshold 조합에 대해 Weighted Gini Impurity를 계산하고, 가장 작은 값을 갖는 분할 조건을 선택합니다.

### 2.3 Best Split Search

연속형 Feature의 고유한 값들을 정렬한 뒤, 인접한 값 사이의 중간점을 후보 Threshold로 사용합니다.

$$
t_i=\frac{v_i+v_{i+1}}{2}
$$

- $v_i$: Sorted Feature Value
- $t_i$: Candidate Threshold

각 후보 Threshold에 대해 데이터를 분할하고 Weighted Gini Impurity를 계산합니다.

$$
t^*=\underset{t}{\arg\min}\ Gini_{split}(t)
$$

모든 Feature에 대해 이 과정을 반복하여 최적의 Feature와 Threshold를 결정합니다.

### 2.4 Recursive Tree Construction

최적의 분할 조건을 찾으면 데이터를 Left와 Right 노드로 나누고, 동일한 과정을 재귀적으로 반복합니다.

각 노드는 다음과 같은 구조를 가집니다.

- Feature Index
- Threshold
- Left Child
- Right Child
- Predicted Class
- Class Counts
- Number of Samples

다음 조건 중 하나를 만족하면 추가 분할을 종료합니다.

- 모든 데이터가 동일한 클래스에 속하는 경우
- 최대 깊이(`max_depth`)에 도달한 경우
- 최소 분할 샘플 수(`min_samples_split`)를 만족하지 못하는 경우
- 더 이상 유효한 분할을 찾지 못하는 경우

Leaf Node에서는 가장 많은 샘플을 가진 클래스를 최종 예측값으로 사용합니다.

### 2.5 Pre-pruning

Pre-pruning은 트리를 생성하는 과정에서 모델의 복잡도를 제한하는 방법입니다.

이번 구현에서는 다음 파라미터를 사용했습니다.

- `max_depth`: Maximum Tree Depth
- `min_samples_split`: Minimum Samples Required to Split a Node

이를 통해 트리가 지나치게 깊어지는 것을 방지할 수 있습니다.

### 2.6 Cost Complexity Pruning

Decision Tree는 깊이가 깊어질수록 훈련 데이터에 과적합될 가능성이 높아집니다.

Cost Complexity Pruning은 트리의 예측 Risk와 복잡도를 함께 고려하여 불필요한 가지를 제거하는 방법입니다.

$$
R_\alpha(T)=R(T)+\alpha |T|
$$

- $R(T)$: Total Risk of Leaf Nodes
- $|T|$: Number of Leaf Nodes
- $\alpha$: Complexity Penalty

본 구현에서는 각 노드의 Risk를 다음과 같이 정의했습니다.

$$
R(t)=\frac{N_t}{N}Gini(t)
$$

- $N_t$: Number of Samples in Node $t$
- $N$: Total Number of Training Samples

Subtree를 하나의 Leaf로 대체했을 때의 유효 복잡도 파라미터는 다음과 같습니다.

$$
\boxed{
\alpha_{eff}(t)=
\frac{R(t)-R(T_t)}
{|T_t|-1}
}
$$

- $R(t)$: Risk when Node $t$ Becomes a Leaf
- $R(T_t)$: Total Risk of the Subtree
- $|T_t|$: Number of Leaves in the Subtree

가장 작은 유효 Alpha를 갖는 Subtree를 제거하는 Weakest Link Pruning을 반복하여 CCP Alpha Path를 계산합니다.

## 3. Implementation

### 3.1 Node Class

각 노드의 분할 조건과 자식 노드, 클래스 정보를 저장하는 Node 클래스를 구현했습니다.

```python
class Node:
    def __init__(
        self,
        feature_index=None,
        threshold=None,
        left=None,
        right=None,
        value=None,
        class_counts=None,
        n_samples=0
    ):
        self.feature_index = feature_index
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.class_counts = class_counts
        self.n_samples = n_samples

    @property
    def is_leaf(self):
        return self.value is not None
```

### 3.2 Gini Impurity

```python
@staticmethod
def gini(y):
    _, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)

    return 1.0 - np.sum(probabilities ** 2)
```

### 3.3 Best Split

```python
def best_split(self, X, y):
    best_gini = float("inf")
    best_feature = None
    best_threshold = None

    n_samples, n_features = X.shape

    for feature_index in range(n_features):
        values = np.unique(X[:, feature_index])
        thresholds = (values[:-1] + values[1:]) / 2

        for threshold in thresholds:
            X_left, y_left, X_right, y_right = Node.split_data(
                X, y, feature_index, threshold
            )

            if len(y_left) == 0 or len(y_right) == 0:
                continue

            weighted_gini = (
                len(y_left) * Node.gini(y_left)
                + len(y_right) * Node.gini(y_right)
            ) / n_samples

            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = feature_index
                best_threshold = threshold

    if best_feature is None:
        return None

    return best_feature, best_threshold, best_gini
```

### 3.4 Recursive Tree Construction

최적의 분할 조건을 이용하여 트리를 재귀적으로 생성합니다.

각 노드는 종료 조건을 만족하면 Leaf Node가 되고, 그렇지 않으면 Left와 Right 자식 노드를 생성합니다.

### 3.5 Prediction

학습된 트리를 따라 입력 데이터가 도달하는 Leaf Node의 클래스를 예측값으로 반환합니다.

```python
def predict_one(self, x, node):
    if node.is_leaf:
        return node.value

    if x[node.feature_index] <= node.threshold:
        return self.predict_one(x, node.left)

    return self.predict_one(x, node.right)
```

### 3.6 Weakest Link Pruning

각 Subtree의 유효 Alpha를 계산하고, 가장 작은 Alpha를 갖는 Subtree를 Leaf Node로 대체합니다.

이를 반복하여 트리의 복잡도가 점차 감소하는 Pruning Path를 생성합니다.

## 4. Experiments

### 4.1 Dataset

Scikit-learn에서 제공하는 Iris Dataset을 사용했습니다.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

iris = load_iris()

X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,
    random_state=42,
    stratify=iris.target
)
```

- Total Samples: 150
- Number of Features: 4
- Number of Classes: 3
- Train Samples: 120
- Test Samples: 30

### 4.2 Initial Decision Tree

다음 설정으로 초기 Decision Tree를 학습했습니다.

| Parameter | Value |
|---|---:|
| Criterion | Gini |
| Max Depth | 5 |
| Min Samples Split | 2 |
| Train / Test Split | 80% / 20% |
| Random State | 42 |

**Result**

| Metric | Score |
|---|---:|
| Train Accuracy | 1.0000 |
| Test Accuracy | 0.9333 |
| Number of Leaves | 8 |
| Tree Depth | 5 |

훈련 데이터는 완벽하게 분류했지만 테스트 정확도는 93.33%였습니다.

### 4.3 Cost Complexity Pruning Path

초기 트리에서 Weakest Link Pruning을 반복하여 CCP Alpha Path를 계산했습니다.

**Result**

| CCP Alpha | Total Leaf Impurity | Number of Leaves |
|---:|---:|---:|
| 0.000000 | 0.000000 | 8 |
| 0.006250 | 0.012500 | 6 |
| 0.008114 | 0.028728 | 4 |
| 0.033929 | 0.062657 | 3 |
| 0.270677 | 0.333333 | 2 |
| 0.333333 | 0.666667 | 1 |

Alpha가 증가할수록 트리의 Leaf 개수는 감소하고 전체 Leaf Impurity는 증가합니다.

이는 모델의 복잡도를 줄이는 대신 훈련 데이터에 대한 적합도를 일부 포기하는 과정입니다.

### 4.4 Pruning Performance

각 CCP Alpha에 대해 새로운 트리를 학습한 뒤 해당 Alpha까지 가지치기를 적용하여 성능을 비교했습니다.

**Result**

| CCP Alpha | Leaves | Train Accuracy | Test Accuracy |
|---:|---:|---:|---:|
| 0.000000 | 8 | 1.0000 | 0.9333 |
| 0.006250 | 6 | 0.9917 | **0.9667** |
| 0.008114 | 4 | 0.9833 | **0.9667** |
| 0.033929 | 3 | 0.9667 | 0.9333 |
| 0.270677 | 2 | 0.6667 | 0.6667 |
| 0.333333 | 1 | 0.3333 | 0.3333 |

Leaf 개수를 8개에서 6개로 줄였을 때 테스트 정확도가 93.33%에서 96.67%로 상승했습니다.

이는 초기 트리가 일부 훈련 데이터에 과적합되어 있었으며, 적절한 가지치기가 일반화 성능을 개선할 수 있음을 보여줍니다.

반면 지나치게 큰 Alpha를 적용하면 모델이 단순해지면서 Underfitting이 발생합니다.

### 4.5 Scikit-learn Comparison

직접 구현한 CCP Alpha Path와 Scikit-learn의 결과를 비교했습니다.

```python
from sklearn.tree import DecisionTreeClassifier as SklearnTree

sk_tree = SklearnTree(
    criterion="gini",
    max_depth=5,
    random_state=42
)

sk_tree.fit(X_train, y_train)

sk_path = sk_tree.cost_complexity_pruning_path(
    X_train, y_train
)
```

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

두 구현의 CCP Alpha Path가 이번 Iris Dataset과 동일한 학습 설정에서 일치했습니다.

이를 통해 직접 구현한 Gini 기반 Risk 계산과 Weakest Link Pruning의 동작을 검증했습니다.

## 5. Visualization

실험 결과를 네 가지 관점에서 시각화했습니다.

1. **Decision Boundary:** Petal Length와 Petal Width를 기준으로 결정 영역을 시각화했습니다. 나머지 두 Feature는 평균값으로 고정했습니다.
2. **Decision Tree Structure:** 노드별 분할 조건, Gini Impurity, 샘플 수 및 클래스 분포를 확인했습니다.
3. **Complexity vs Accuracy:** CCP Alpha에 따른 Train/Test Accuracy와 Leaf 개수의 변화를 비교했습니다.
4. **Cost Complexity Pruning Path:** 가지치기 과정에서 전체 Leaf Impurity와 Leaf 개수가 어떻게 변화하는지 확인했습니다.

## 6. Key Takeaways

1. Decision Tree는 Feature와 Threshold를 선택하여 데이터를 재귀적으로 분할합니다.
2. Gini Impurity는 노드의 클래스 불순도를 측정하며, Weighted Gini를 최소화하는 방향으로 분할이 이루어집니다.
3. 트리의 깊이가 깊어지면 훈련 데이터에 과적합될 수 있습니다.
4. Pre-pruning은 트리 생성 과정에서 복잡도를 제한하고, Post-pruning은 생성된 트리에서 불필요한 가지를 제거합니다.
5. Cost Complexity Pruning은 예측 Risk와 모델 복잡도 사이의 Trade-off를 조절합니다.
6. 적절한 가지치기는 모델의 복잡도를 낮추면서 일반화 성능을 향상시킬 수 있습니다.
7. CCP Alpha Path를 통해 트리의 복잡도와 불순도가 변화하는 과정을 정량적으로 분석할 수 있습니다.

## 7. Limitations

현재 구현은 학습 목적으로 단순화되어 있습니다.

- 클래스 레이블은 0부터 시작하는 연속적인 정수라고 가정합니다.
- 연속형 Feature를 대상으로 구현했습니다.
- `min_samples_leaf`는 구현하지 않았습니다.
- 결측치 및 범주형 Feature 처리는 지원하지 않습니다.
- 동일한 유효 Alpha를 갖는 여러 Subtree의 동시 제거는 별도로 처리하지 않았습니다.

---

**Implementation:** NumPy  
**Dataset:** Iris Dataset  
**Reference:** Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow  
**Validation:** Scikit-learn
