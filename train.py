from datetime import datetime
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. 產生模擬資料（之後可以換成你自己的特徵或調這個亂數/特徵參數）
X, y = make_classification(
    n_samples=1000, n_features=10, n_informative=5, random_state=42
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. 訓練模型（每次改這裡的超參數，push 上去就能看分數變化！）
model = RandomForestClassifier(n_estimators=150, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# 3. 評估準確率
acc = accuracy_score(y_test, model.predict(X_test))
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
print(f"Accuracy: {acc:.4f}")

# 4. 自動把最新戰績寫進 README.md
with open("README.md", "w", encoding="utf-8") as f:
  f.write("# 🤖 自動煉丹戰績榜\n\n")
  f.write(f"- **最新準確率 (Accuracy)**: `{acc:.4f}`\n")
  f.write(
      f"- **模型設定**: `n_estimators={model.n_estimators},"
      f" max_depth={model.max_depth}`\n"
  )
  f.write(f"- **最後更新時間 (UTC)**: {now}\n")