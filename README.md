# 机器学习与神经网络导论：期末实验代码

## 第四题：回归预测

比较随机森林、ReLU 多层感知机和 RBF 核岭回归，并提供均值预测与线性岭回归基线。

- 训练集五折交叉验证选择超参数，折划分种子为 42。
- 标准化与类别编码在训练折内部拟合。
- 测试模型使用种子 42、2026、3407，报告全部训练结果。
- 消融实验比较药物特征、标准化和网络结构。
- 保存误差均值、方差、MSE、RMSE、MAE、R² 与平方和相对误差。

## 运行

使用 Python 3.12：

```bash
python -m pip install -r requirements.txt
python experiment.py --data "回归预测.xlsx" --out results
python gradient_check.py
```

数据使用课程附件中的原始工作簿。第一张表为 550 行训练样本，第二张表为 137 行测试样本，两表均无标题行；第 1–30 列为数值特征，第 31 列为药物类别，第 32 列为回归目标。运行时通过 `--data` 指定本地路径。

## 结果

种子 42 的测试 MSE：随机森林 273.487，MLP 300.360，核岭回归 292.651，Ridge 288.390，均值基线 286.687。

`results/metrics.csv` 为全部种子的指标，`cv_results.csv` 为交叉验证记录，`ablation.csv` 为消融结果，`locked_selection.json` 为所选参数。

主相对误差为 `sum((prediction-y)**2)/sum(y**2)`，同时保存 SSE/SST。逐样本误差方差分母为 n（ddof=0）。

## 第二题：数值梯度检查

`gradient_check.py` 以 NumPy 实现双头 Post-LN Transformer，包括注意力、Layer Normalization、ReLU 前馈、残差和分类交叉熵。中心差分检查 172 个标量，最大绝对误差约 3.0e-10。
