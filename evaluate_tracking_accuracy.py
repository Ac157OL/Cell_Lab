#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评估细胞追踪算法的准确率

该脚本用于评估细胞追踪算法的准确率，评估指标为：
前后两张TIF的对应的label（基于JSON文件替换后）为同一个标签的个数，
除以总的追踪对数（包括成功匹配和未成功匹配的）。

对于细胞分裂的情况，如果前一张图片中标记为"2"，后一张图片中出现了"2-1"和"2-2"，
则认为"2-1"和"2-2"与前一张图像的"2"是同一个标签（即同一个细胞）。

使用方法:
python evaluate_tracking_accuracy.py --npy_file mapped_tracking_labels/mapped_all_tracks_stack_00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy

python evaluate_tracking_accuracy.py --npy_file mapped_tracking_labels/mapped_all_tracks_stack_00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy
python evaluate_tracking_accuracy.py --npy_file mapped_tracking_labels/mapped_all_tracks_stack_00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy --division_file mapped_tracking_labels/mapped_all_divisions_stack_00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy
python evaluate_tracking_accuracy.py --npy_file mapped_tracking_labels/mapped_all_tracks_stack_00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy --output_report results/tracking_accuracy_report.txt
"""
import numpy as np
import os
import argparse
from collections import defaultdict

def evaluate_tracking_accuracy(npy_file, division_file=None):
    """
    评估细胞追踪算法的准确率

    参数:
    - npy_file: 映射后的追踪结果文件路径
    - division_file: 映射后的分裂结果文件路径（可选）

    返回:
    - 追踪准确率
    - 详细的评估统计信息
    """
    try:
        # 加载映射后的追踪结果
        tracks = np.load(npy_file, allow_pickle=True)
        print(f"成功加载追踪结果，形状: {tracks.shape}")
    except Exception as e:
        print(f"错误: 无法加载追踪结果文件 {npy_file}. 错误: {e}")
        return 0, {}

    # 加载分裂结果（如果提供）
    divisions = None
    if division_file and os.path.exists(division_file):
        try:
            divisions = np.load(division_file, allow_pickle=True)
            print(f"成功加载分裂结果，形状: {divisions.shape}")
        except Exception as e:
            print(f"警告: 无法加载分裂结果文件 {division_file}. 错误: {e}")

    # 构建从t0标签到t1标签的映射（处理分裂情况）
    t0_to_t1_mapping = {}
    
    # 如果有分裂结果，首先处理分裂情况
    if divisions is not None and len(divisions) > 0:
        for i in range(len(divisions)):
            mother_cell = divisions[i, 0]
            daughter1 = divisions[i, 1]
            daughter2 = divisions[i, 2]
            
            # 检查是否是有效的分裂（母细胞和子细胞都有手动标注）
            is_manual_mother = not (isinstance(mother_cell, str) and mother_cell.startswith("00"))
            is_manual_daughter1 = not (isinstance(daughter1, str) and daughter1.startswith("00"))
            is_manual_daughter2 = not (isinstance(daughter2, str) and daughter2.startswith("00"))
            
            if is_manual_mother and is_manual_daughter1 and is_manual_daughter2:
                if mother_cell not in t0_to_t1_mapping:
                    t0_to_t1_mapping[mother_cell] = []
                # 添加两个子细胞
                t0_to_t1_mapping[mother_cell].extend([daughter1, daughter2])

    # 统计变量
    total_tracks = len(tracks)
    correct_tracks = 0
    unmatched_t0 = 0
    unmatched_t1 = 0
    both_unmatched = 0
    
    # 统计每个t0标签对应的追踪数量
    t0_tracking_counts = defaultdict(int)
    
    # 遍历所有追踪对
    for i in range(total_tracks):
        t0_label = tracks[i, 0]
        t1_label = tracks[i, 1]
        confidence = float(tracks[i, 2])
        
        # 检查是否是手动标注的标签
        is_manual_t0 = not (isinstance(t0_label, str) and t0_label.startswith("00"))
        is_manual_t1 = not (isinstance(t1_label, str) and t1_label.startswith("00"))
        
        # 如果两个标签都是手动标注的，检查是否正确
        if is_manual_t0 and is_manual_t1:
            # 检查直接匹配：t0标签与t1标签相同
            if t0_label == t1_label:
                correct_tracks += 1
            else:
                # 检查分裂情况：t1标签是否为t0标签的子细胞形式（如"2-1"或"2-2"）
                if isinstance(t1_label, str) and '-' in t1_label:
                    parent_id = t1_label.split('-')[0]
                    if parent_id == t0_label:
                        correct_tracks += 1
                    else:
                        # 如果不是直接的分裂格式，检查是否在分裂映射中
                        if t0_label in t0_to_t1_mapping and t1_label in t0_to_t1_mapping[t0_label]:
                            correct_tracks += 1
        elif not is_manual_t0 and is_manual_t1:
            unmatched_t0 += 1
        elif is_manual_t0 and not is_manual_t1:
            unmatched_t1 += 1
        else:  # both not manual
            both_unmatched += 1
        
        # 统计每个t0标签的追踪数量
        if is_manual_t0:
            t0_tracking_counts[t0_label] += 1
    
    # 计算准确率
    manual_tracks = total_tracks - both_unmatched
    if manual_tracks > 0:
        accuracy = correct_tracks / manual_tracks
    else:
        accuracy = 0
    
    # 计算精确率（precision）：正确追踪的数量除以所有追踪的数量
    precision = correct_tracks / total_tracks if total_tracks > 0 else 0
    
    # 创建详细的统计信息
    stats = {
        "total_tracks": total_tracks,
        "correct_tracks": correct_tracks,
        "manual_tracks": manual_tracks,
        "unmatched_t0": unmatched_t0,
        "unmatched_t1": unmatched_t1,
        "both_unmatched": both_unmatched,
        "accuracy": accuracy,
        "precision": precision,
        "t0_tracking_counts": dict(t0_tracking_counts)
    }
    
    return accuracy, stats

def generate_detailed_report(stats, output_file=None):
    """
    生成详细的评估报告

    参数:
    - stats: 评估统计信息
    - output_file: 输出文件路径（可选）

    返回:
    - 详细报告的字符串
    """
    report = [
        "细胞追踪算法评估报告",
        "="*50,
        f"总追踪对数: {stats['total_tracks']}",
        f"正确追踪对数: {stats['correct_tracks']}",
        f"至少一个手动标注的追踪对数: {stats['manual_tracks']}",
        f"追踪准确率 (正确/手动标注): {stats['accuracy']:.4f} ({stats['correct_tracks']}/{stats['manual_tracks']})",
        f"追踪精确率 (正确/总数): {stats['precision']:.4f} ({stats['correct_tracks']}/{stats['total_tracks']})",
        "-"*50,
        "未匹配情况:",
        f"  前一张图片未匹配 (有00前缀): {stats['unmatched_t0']}",
        f"  后一张图片未匹配 (有00前缀): {stats['unmatched_t1']}",
        f"  两张图片都未匹配: {stats['both_unmatched']}",
        "-"*50,
        "每个t0标签的追踪数量:",
    ]
    
    # 添加每个t0标签的追踪数量
    sorted_t0_labels = sorted(stats['t0_tracking_counts'].items(), key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
    for label, count in sorted_t0_labels:
        report.append(f"  标签 {label}: {count} 个追踪")
    
    report_str = "\n".join(report)
    
    # 如果提供了输出文件路径，将报告保存到文件
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_str)
        print(f"详细报告已保存到: {output_file}")
    
    return report_str

def main():
    parser = argparse.ArgumentParser(description='评估细胞追踪算法的准确率')
    parser.add_argument('--npy_file', type=str, required=True, help='映射后的追踪结果文件路径')
    parser.add_argument('--division_file', type=str, help='映射后的分裂结果文件路径（可选）')
    parser.add_argument('--output_report', type=str, help='输出报告文件路径（可选）')
    
    args = parser.parse_args()
    
    # 如果没有指定division_file，尝试自动构建路径
    if args.division_file is None:
        base_path = args.npy_file.replace('mapped_all_tracks_', 'mapped_all_divisions_')
        if os.path.exists(base_path):
            args.division_file = base_path
            print(f"自动识别分裂结果文件: {base_path}")
    
    # 评估追踪准确率
    accuracy, stats = evaluate_tracking_accuracy(args.npy_file, args.division_file)
    
    # 如果没有指定输出报告文件，使用默认名称
    if args.output_report is None:
        base_dir = os.path.dirname(args.npy_file)
        base_name = os.path.basename(args.npy_file).replace('.npy', '_report.txt')
        args.output_report = os.path.join(base_dir, base_name)
    
    # 生成并打印详细报告
    report = generate_detailed_report(stats, args.output_report)
    print(report)
    
    print(f"\n评估完成! 追踪准确率: {accuracy:.4f}")

if __name__ == "__main__":
    main()
