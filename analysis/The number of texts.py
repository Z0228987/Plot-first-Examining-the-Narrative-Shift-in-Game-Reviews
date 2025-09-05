import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 加载数据集
df = pd.read_csv(r"C:\Users\23518\Desktop\论文2\meta_filename_year.csv")

# 统计每年的杂志数量
yearly_counts = df['year'].value_counts().sort_index()

# 创建条形图
plt.figure(figsize=(12, 6))
sns.barplot(x=yearly_counts.index, y=yearly_counts.values, palette='viridis')
plt.xlabel('Year')
plt.ylabel('Number of Magazines')
plt.title('Number of Magazines per Year')
plt.xticks(rotation=45)
plt.tight_layout()

# 保存图表
plt.savefig('magazines_per_year.png')

print(yearly_counts)