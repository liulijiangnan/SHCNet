import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns

# ====== 参数设置 ======
num_classes = 2                # 两类点
samples_per_class = 200        # 每类样本数
feature_dim = 256              # 高维特征维度

# intra_class_variance = 4     # 每类内部方差
# manual_class_distance = 7.0    # 控制两个类之间的距离

# intra_class_variance = 2     # 每类内部方差
# manual_class_distance = 10.0    # 控制两个类之间的距离

intra_class_variance = 1     # 每类内部方差
manual_class_distance = 13.0    # 控制两个类之间的距离

# ====== 手动生成两类特征 ======
features, labels = [], []

for i in range(num_classes):
    # 手动设置中心点
    if i == 0:
        center = np.zeros(feature_dim)
        center[0] = -manual_class_distance
    else:
        center = np.zeros(feature_dim)
        center[0] = manual_class_distance

    # 高斯采样 + 中心偏移
    class_feats = np.random.randn(samples_per_class, feature_dim) * intra_class_variance + center
    features.append(class_feats)
    labels += [i] * samples_per_class

features = np.vstack(features)
labels = np.array(labels)

# ====== t-SNE 降维 ======
tsne = TSNE(n_components=3, perplexity=30, learning_rate=200, n_iter=1000, init='pca', random_state=42)
features_3d = tsne.fit_transform(features)

# ====== 投影到单位球面（模拟地球） ======
features_3d_unit = features_3d / np.linalg.norm(features_3d, axis=1, keepdims=True)

# ====== 绘图（3D 散点 + 经纬网格）======
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

palette = sns.color_palette("Set2", num_classes)
colors = [palette[l] for l in labels]

# 数据点
ax.scatter(
    features_3d_unit[:, 0],
    features_3d_unit[:, 1],
    features_3d_unit[:, 2],
    c=colors,
    s=45,
    edgecolor='k',
    alpha=0.85,marker='d'
)

# 经纬线（黑色线框）
u = np.linspace(0, 2 * np.pi, 50)
v = np.linspace(0, np.pi, 50)
x = np.outer(np.cos(u), np.sin(v))
y = np.outer(np.sin(u), np.sin(v))
z = np.outer(np.ones(np.size(u)), np.cos(v))

ax.plot_wireframe(x, y, z, color='black', linewidth=1, alpha=0.3)

# 轴与视角设置
ax.set_title("3D t-SNE with Sphere Grid & Manual Class Distance", fontsize=14)
ax.set_xlabel("X (t-SNE)")
ax.set_ylabel("Y (t-SNE)")
ax.set_zlabel("Z (t-SNE)")
ax.view_init(elev=30, azim=45)
plt.tight_layout()
plt.show()
