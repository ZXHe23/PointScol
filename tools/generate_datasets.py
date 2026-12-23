import os
import numpy as np
import re
import pickle


# 配置路径
DATA_DIR = './5class'
OUTPUT_DIR = './5class_test'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 类别映射
# CATEGORY_MAP = {'0-10': 0, '10+': 1}
CATEGORY_MAP = {'0-10': 0, '11-20': 1, '21-30': 2, '31-40': 3, '40+': 4}


def save_dat_file(filename, samples, labels, names):
    """保存数据和标签为.dat文件"""
    with open(filename, 'wb') as f:
        pickle.dump((samples, labels, names), f)

def load_point_cloud(file_path, target_points=10000):
    """从文件加载点云数据并采样到目标点数"""
    points = []
    
    with open(file_path, 'r') as f:
        for line in f:
            if line.strip():  # 跳过空行
                values = list(map(float, re.split(r'[ ,]+', line.strip())))
                points.append(values[:3])  # 只取前3个坐标值
    
    points_array = np.array(points)
    
    # 采样或填充到目标点数
    if len(points_array) > target_points:
        sampled_indices = np.random.choice(len(points_array), target_points, replace=False)
        return points_array[sampled_indices]
    else:
        return np.pad(points_array, ((0, target_points - len(points_array)), (0, 0)), 'constant')

def process_dataset():
    """处理数据集主函数"""
    # 收集测试文件
    test_files, test_labels = [], []
    
    for category_name, category_label in CATEGORY_MAP.items():
        category_path = os.path.join(DATA_DIR, category_name)
        
        if os.path.exists(category_path):
            for file in os.listdir(category_path):
                file_path = os.path.join(category_path, file)
                test_files.append(file_path)
                test_labels.append(category_label)
    
    # 保存文件列表
    with open(os.path.join(OUTPUT_DIR, f'modelnet40_test.txt'), 'w') as f:
        for file in test_files:
            f.write(file + '\n')

    with open(os.path.join(OUTPUT_DIR, f'modelnet40_train.txt'), 'w') as f:
        for file in test_files:
            f.write(file + '\n')

    with open(os.path.join(OUTPUT_DIR, f'modelnet40_shape_names.txt'), 'w') as f:
            f.write('\n'.join(CATEGORY_MAP.keys()))
    
    # 处理点云数据
    test_samples = []
    for file in test_files:
        print(f'Processing: {file}')
        sampled_points = load_point_cloud(file)
        test_samples.append(sampled_points)
    
    # 保存数据文件
    save_dat_file(
        os.path.join(OUTPUT_DIR, f'modelnet{len(CATEGORY_MAP)}_test_10000pts_fps.dat'),
        test_samples, test_labels, test_files
    )
    
    print(f"数据处理完成，共处理 {len(test_samples)} 个样本")
    print(f"输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_dataset()