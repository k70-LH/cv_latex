# 导入需要的工具包
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 1. 读取数据文件
data = pd.read_csv('training_data.csv')

# 2. 准备训练用的数据（不用懂，照抄就行）
X = data.iloc[:, 0].values.reshape(-1, 1)
y = data.iloc[:, 1].values

# 3. 训练线性模型
model = LinearRegression()
model.fit(X, y)

# 4. 保存训练好的模型
joblib.dump(model, 'linear_model.txt')

# 打印训练结果（方便看是否成功）
print("模型训练好啦！")
print(f"模型斜率: {model.coef_[0]}")
print(f"模型截距: {model.intercept_}")