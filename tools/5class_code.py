import os
import pickle
import numpy as np
from sklearn.metrics import (
    roc_auc_score, confusion_matrix,
    matthews_corrcoef, f1_score, average_precision_score
)
from scipy.stats import norm
from scipy.special import softmax
from collections import defaultdict
import warnings
import pandas as pd  # 用于美化控制台输出的混淆矩阵

# 配置为五分类映射
class_name_mapping = {0: '0-10', 1: '11-20', 2: '21-30', 3: '31-40', 4: '40+'}
num_classes = len(class_name_mapping)

# ----------------- 辅助函数 -----------------
def calculate_confidence_interval_(data, confidence=0.95):
    data = np.array(data, dtype=float)
    data = data[~np.isnan(data)]
    if len(data) == 0:
        return np.nan, np.nan, np.nan
    mean = np.mean(data)
    std_error = np.std(data, ddof=1) / np.sqrt(len(data)) if len(data) > 1 else 0.0
    margin = norm.ppf((1 + confidence) / 2) * std_error
    return mean, max(0, mean - margin), min(1.0, mean + margin)

# ----------------- 指标计算（多 run, 含 CI） -----------------
def calculate_metrics_with_ci(preds_list, targets_list, logits_list=None):
    """
    针对多个预测结果文件计算整体指标及CI
    """
    global num_classes

    n_runs = len(preds_list)
    metrics = defaultdict(list)
    per_class_metrics = {i: defaultdict(list) for i in range(num_classes)}

    for idx in range(n_runs):
        preds = np.array(preds_list[idx], dtype=int)
        targets = np.array(targets_list[idx], dtype=int)

        cm = confusion_matrix(targets, preds, labels=list(range(num_classes)))
        TP = np.diag(cm).astype(float)
        FP = cm.sum(axis=0).astype(float) - TP
        FN = cm.sum(axis=1).astype(float) - TP
        TN = cm.sum().astype(float) - (TP + FP + FN)
        total = cm.sum().astype(float)

        sensitivity = np.divide(TP, (TP + FN), out=np.zeros_like(TP), where=(TP + FN) != 0)
        specificity = np.divide(TN, (TN + FP), out=np.zeros_like(TN), where=(TN + FP) != 0)
        ppv = np.divide(TP, (TP + FP), out=np.zeros_like(TP), where=(TP + FP) != 0)
        npv = np.divide(TN, (TN + FN), out=np.zeros_like(TN), where=(TN + FN) != 0)

        overall_accuracy = (TP.sum()) / total if total > 0 else np.nan
        f1_w = f1_score(targets, preds, average='weighted', zero_division=0)
        mcc = matthews_corrcoef(targets, preds) if len(np.unique(preds)) > 1 and len(np.unique(targets)) > 1 else np.nan

        # AUC/AP 计算 (基于单个run的logits)
        auc_scores = [np.nan] * num_classes
        ap_scores = [np.nan] * num_classes
        if logits_list is not None and idx < len(logits_list) and logits_list[idx] is not None:
            logits = np.array(logits_list[idx])
            if logits.ndim == 1: logits = logits.reshape(-1, 1)
            try:
                probs = softmax(logits, axis=1)
            except Exception:
                probs = None

            if probs is not None and probs.shape[0] == targets.shape[0]:
                for i in range(num_classes):
                    y_true = (targets == i).astype(int)
                    y_score = probs[:, i]
                    if np.unique(y_true).size == 2:
                        try:
                            auc_scores[i] = roc_auc_score(y_true, y_score)
                        except: pass
                        try:
                            ap_scores[i] = average_precision_score(y_true, y_score)
                        except: pass

        # 记录 Overall
        metrics['auc'].append(np.nanmean(auc_scores))
        metrics['ap'].append(np.nanmean(ap_scores))
        metrics['accuracy'].append(overall_accuracy)
        metrics['sensitivity'].append(np.nanmean(sensitivity))
        metrics['specificity'].append(np.nanmean(specificity))
        metrics['ppv'].append(np.nanmean(ppv))
        metrics['npv'].append(np.nanmean(npv))
        metrics['f1_score'].append(f1_w)
        metrics['mcc'].append(mcc)

        # 记录 Per-class
        for i in range(num_classes):
            class_accuracy = (TP[i] + TN[i]) / total if total > 0 else np.nan
            class_f1 = 2 * (ppv[i] * sensitivity[i]) / (ppv[i] + sensitivity[i]) if (ppv[i] + sensitivity[i]) > 0 else 0.0
            
            per_class_metrics[i]['accuracy'].append(class_accuracy)
            per_class_metrics[i]['sensitivity'].append(sensitivity[i])
            per_class_metrics[i]['specificity'].append(specificity[i])
            per_class_metrics[i]['ppv'].append(ppv[i])
            per_class_metrics[i]['npv'].append(npv[i])
            per_class_metrics[i]['f1_score'].append(class_f1)
            per_class_metrics[i]['auc'].append(auc_scores[i])
            per_class_metrics[i]['ap'].append(ap_scores[i])

    # 计算 CI
    ci_metrics = {'overall': {}, 'per_class': {i: {} for i in range(num_classes)}}
    for metric_name, values in metrics.items():
        mean, lower, upper = calculate_confidence_interval_(values)
        ci_metrics['overall'][metric_name] = {'mean': mean, 'ci_lower': lower, 'ci_upper': upper}

    for class_id, class_values in per_class_metrics.items():
        for metric_name, values in class_values.items():
            mean, lower, upper = calculate_confidence_interval_(values)
            ci_metrics['per_class'][class_id][metric_name] = {'mean': mean, 'ci_lower': lower, 'ci_upper': upper}

    return ci_metrics

# ----------------- 载入与聚合 -----------------
def load_test_data(folder_path):
    test_data_list = []
    if not os.path.exists(folder_path):
        return []
    for file_name in os.listdir(folder_path):
        if file_name.endswith('.pkl'):
            with open(os.path.join(folder_path, file_name), 'rb') as f:
                test_data_list.append(pickle.load(f))
    return test_data_list

def aggregate_results(test_data_list):
    """
    聚合函数：
    修改了置信度计算方式：不再计算平均Logits，而是计算投票占比。
    """
    global num_classes
    if len(test_data_list) == 0:
        raise ValueError("没有找到测试数据。")

    all_preds, all_targets, all_logits = [], [], []

    for data in test_data_list:
        preds = data.get('all_pred')
        targets = data.get('all_targets')
        logits = data.get('all_logits')

        # Tensor 转 numpy
        if hasattr(preds, 'numpy'): preds = preds.numpy()
        if hasattr(targets, 'numpy'): targets = targets.numpy()
        if hasattr(logits, 'numpy'): logits = logits.numpy()

        preds = np.asarray(preds, dtype=int)
        targets = np.asarray(targets, dtype=int)
        if logits is not None: logits = np.asarray(logits, dtype=float)

        all_preds.append(preds)
        all_targets.append(targets)
        all_logits.append(logits)

    # 堆叠所有 run 的预测 (n_runs, n_samples)
    preds_stack = np.vstack(all_preds)
    
    # 1. 投票策略得到最终类别 (Final Predicted Class)
    final_preds = np.apply_along_axis(lambda col: np.bincount(col, minlength=num_classes).argmax(), axis=0, arr=preds_stack)
    
    # 2. 计算基于投票的置信度 (Vote-based Confidence)
    # 逻辑：如果有 N 个模型，k 个投给了类别 c，则置信度为 k/N
    # 比如 7 个模型，1 个投了类0，则类0置信度为 1/7
    
    # 转为 One-hot: shape (n_runs, n_samples, num_classes)
    votes_one_hot = np.eye(num_classes)[preds_stack]
    
    # 对 run 维度求平均，得到每个样本在每一类的投票比例
    # shape: (n_samples, num_classes)
    vote_probs = np.mean(votes_one_hot, axis=0)

    return final_preds, all_targets[0], vote_probs, all_preds, all_targets, all_logits

# ----------------- 主流程 -----------------
def main():
    global class_name_mapping, num_classes

    paths = [
        './result/5class_test'
    ]

    for i in paths:
        print(f"\n{'='*20} Processing: {i} {'='*20}")
        test_data_list = load_test_data(i)
        if len(test_data_list) == 0:
            print(f"Skipping {i} (no .pkl files)")
            continue

        # 1. 聚合结果
        # 注意：这里返回的 vote_probs 已经是基于投票比例的概率 (例如 1/7, 6/7)
        final_preds, targets, vote_probs, pred_list, targets_list, logits_list = aggregate_results(test_data_list)
        
        # 2. 输出详细样本信息 (Sample-level details)
        print("\n[Detail Output] Each Sample Analysis (Based on aggregated results):")
        
        print(f"{'Index':<8} | {'True Label':<12} | {'Pred Label':<12} | {'Confidence (Vote Ratio)':<50}")
        print("-" * 90)
        
        # 直接使用 aggregate_results 返回的 vote_probs，不需要 softmax
        probs = vote_probs

        for idx, (t, p, prob) in enumerate(zip(targets, final_preds, probs)):
            t_name = class_name_mapping.get(t, str(t))
            p_name = class_name_mapping.get(p, str(p))
            # 格式化概率字符串
            prob_str = ", ".join([f"{v:.4f}" for v in prob])
            print(f"{idx:<8} | {t_name:<12} | {p_name:<12} | [{prob_str}]")

        # 3. 输出计算好的各类指标 (Metrics)
        # CI 计算依然基于单次 run 的结果，保持统计学意义
        metrics_with_ci = calculate_metrics_with_ci(pred_list, targets_list, logits_list)
        
        print("\n\n[Metrics Output] Overall Metrics (Mean & 95% CI):")
        print("-" * 60)
        for metric, values in metrics_with_ci['overall'].items():
            if np.isnan(values['mean']):
                print(f"{metric:<15}: nan")
            else:
                print(f"{metric:<15}: {values['mean']*100:.2f}% (95% CI: {values['ci_lower']*100:.2f}% - {values['ci_upper']*100:.2f}%)")

        # print("\n[Metrics Output] Per-Class Metrics:")
        # print("-" * 60)
        # for class_id in range(num_classes):
        #     print(f"Class {class_id} ({class_name_mapping[class_id]}):")
        #     for metric, values in metrics_with_ci['per_class'][class_id].items():
        #         if not np.isnan(values['mean']):
        #              print(f"  {metric:<15}: {values['mean']*100:.2f}% ({values['ci_lower']*100:.2f}% - {values['ci_upper']*100:.2f}%)")
        
        # 4. 输出混淆矩阵 (Confusion Matrix)
        cm = confusion_matrix(targets, final_preds, labels=list(range(num_classes)))
        
        print("\n[Confusion Matrix] Final Voted Matrix:")
        # 使用 pandas DataFrame 打印会更整齐
        cm_df = pd.DataFrame(
            cm, 
            index=[f"True_{class_name_mapping[j]}" for j in range(num_classes)],
            columns=[f"Pred_{class_name_mapping[j]}" for j in range(num_classes)]
        )
        print(cm_df)
        print("\n")

if __name__ == "__main__":
    main()