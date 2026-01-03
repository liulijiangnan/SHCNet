import matplotlib.pyplot as plt
import numpy as np

# 设置绘图风格
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用于显示中文
plt.rcParams['axes.unicode_minus'] = False

# 准备数据
datasets = ['Pascal VOC->BraTS-2020', 'Pascal VOC->BraTS-2021', 'Pascal VOC->BraTS-Africa']
methods = ['Baseline', 'CutMix', 'CutMix+FST']

# FID 数据 (柱状图)
fid_data = {
    'Baseline': [327.67, 275.28, 316.56],
    'CutMix': [321.15, 269.27, 312.89],
    'CutMix+FST': [315.41, 260.69, 306.45]
}

# DisFB 数据 (折线图)
disfb_data = {
    'Baseline': [0.201, 0.187, 0.126],
    'CutMix': [0.187, 0.162, 0.112],
    'CutMix+FST': [0.152, 0.133, 0.107]
}

x = np.arange(len(datasets))  # 标签位置
width = 0.25  # 柱状图宽度

fig, ax1 = plt.subplots(figsize=(10, 7))

# --- 绘制左轴 (FID - 柱状图) ---
rects1 = ax1.bar(x - width, fid_data['Baseline'], width, label='Baseline (FID)', color='#8ecfc9')
rects2 = ax1.bar(x, fid_data['CutMix'], width, label='CutMix (FID)', color='#ffbe7a')
rects3 = ax1.bar(x + width, fid_data['CutMix+FST'], width, label='CutMix+FST (FID)', color='#fa7f6f')

ax1.set_xlabel('')
ax1.set_ylim(250,360)
ax1.set_ylabel('FID (Lower is better)', fontsize=14)
ax1.set_xticks(x)
ax1.set_xticklabels(datasets)
ax1.legend(loc='upper left')
ax1.set_title('Evaluation Metrics across Datasets', fontsize=14, pad=20)

# --- 绘制右轴 (DisFB - 折线图) ---
# ax1.set_xlim(-0.5,2.5)
ax2 = ax1.twinx()  # 共享x轴
ax2.plot(x - width, disfb_data['Baseline'], marker='o', linestyle='--', color='#2878b5', label='Baseline (DisFB)')
ax2.plot(x, disfb_data['CutMix'], marker='s', linestyle='--', color='#9acf30', label='CutMix (DisFB)')
ax2.plot(x + width, disfb_data['CutMix+FST'], marker='^', linestyle='--', color='#d83027', label='CutMix+FST (DisFB)')

ax2.set_ylabel('DisFB (Lower is better)', fontsize=14)
ax2.legend(loc='upper right')

# 添加数值标注 (可选，若图表太拥挤可以删掉)
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax1.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3点垂直偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=14)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

fig.tight_layout()
plt.show()