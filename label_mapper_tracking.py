#python label_mapper_tracking.py --json_t0 "data/plant_1/cellpose/stack_info/A2_0808_filtered.json" --json_t1 "data/plant_1/cellpose/stack_info/A2_0809_filtered.json" --stack_info_dir "data/plant_1/cellpose/stack_info" --tracking_result_dir "results/label/cellpose_plant_1" --files_prefix "00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif" --image_t0 "data/plant_1/microscopic_images/00hrs_plant1_trim-acylYFP.tif" --image_t1 "data/plant_1/microscopic_images/24hrs_plant1_trim-acylYFP.tif" --output_dir "mapped_tracking_labels" --auto_threshold
import numpy as np
import json
import os
import argparse
from collections import defaultdict
import cv2

def load_json_labels(json_path):
    """
    加载labelme标注的JSON文件，解析细胞标签信息
    
    参数:
    - json_path: labelme标注的JSON文件路径
    
    返回:
    - 细胞ID到中心点坐标的映射
    - 父细胞ID到子细胞ID的映射（用于处理细胞分裂）
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            label_data = json.load(f)
    except Exception as e:
        print(f"错误: 无法读取JSON文件 {json_path}. 错误: {e}")
        return None, None
    
    # 映射: 细胞ID -> 中心点坐标
    cell_centers = {}
    # 映射: 父细胞ID -> 子细胞ID列表（处理分裂情况）
    parent_to_children = defaultdict(list)
    division_cells_count = 0
    
    for shape in label_data['shapes']:
        if shape['shape_type'] != 'polygon':
            continue
            
        label_id = shape['label']
        points = np.array(shape['points'])
        
        # 检测是否为分裂细胞标签
        if isinstance(label_id, str) and '-' in label_id:
            division_cells_count += 1
            parent_id, child_id = label_id.split('-')
            # 添加到父细胞映射
            parent_to_children[parent_id].append(label_id)
        
        # 计算细胞中心点
        center_x = int(np.mean(points[:, 0]))
        center_y = int(np.mean(points[:, 1]))
        
        cell_centers[label_id] = (center_x, center_y)
    
    # 如果检测到分裂细胞标签，打印信息
    if division_cells_count > 0:
        print(f"在文件 {os.path.basename(json_path)} 中检测到 {division_cells_count} 个分裂细胞标签")
    
    return cell_centers, parent_to_children

def find_nearest_cell(center, all_centers, threshold=None):
    """
    查找最近的细胞
    
    参数:
    - center: 中心点坐标 (x, y)
    - all_centers: 所有细胞中心点坐标数组
    - threshold: 距离阈值，超过此阈值则认为没有匹配
                 如果为None，将自动计算阈值
    
    返回:
    - 最近细胞的索引，如果没有找到合适的匹配则返回None
    """
    center = np.array(center)
    distances = np.sqrt(np.sum((all_centers - center)**2, axis=1))
    min_dist_idx = np.argmin(distances)
    min_distance = distances[min_dist_idx]
    
    # 如果没有提供阈值，则根据距离分布自动计算阈值
    if threshold is None:
        # 计算所有距离的统计信息
        mean_dist = np.mean(distances)
        std_dist = np.std(distances)
        
        # 使用均值+1.5倍标准差作为自适应阈值
        # 这个倍数可以根据具体情况调整
        auto_threshold = mean_dist * 0.5  # 使用均值的一半作为基准
        
        # 确保阈值至少为最小距离的3倍，以排除离群值
        min_threshold = min_distance * 3
        
        # 取较小的值作为阈值
        threshold = min(auto_threshold, min_threshold)
        
        # 确保阈值至少为20像素，避免太小的阈值
        threshold = max(threshold, 20)
    
    # 如果最小距离超过阈值，则认为没有匹配
    if min_distance > threshold:
        return None
    
    return min_dist_idx

def auto_calculate_threshold(json_centers, npy_centers):
    """
    自动计算最优的距离阈值
    
    参数:
    - json_centers: JSON文件中的细胞ID到中心点的映射
    - npy_centers: NPY文件中的细胞中心点数组
    
    返回:
    - 计算得到的最优阈值
    """
    # 计算所有JSON中心点与其最近的NPY中心点之间的距离
    all_min_distances = []
    for json_label, json_center in json_centers.items():
        json_center_array = np.array(json_center)
        distances = np.sqrt(np.sum((npy_centers - json_center_array)**2, axis=1))
        min_distance = np.min(distances)
        all_min_distances.append(min_distance)
    
    # 将所有最小距离排序
    all_min_distances = np.sort(all_min_distances)
    
    # 如果没有距离数据，返回默认值
    if len(all_min_distances) == 0:
        return 50  # 默认阈值
    
    # 计算距离的统计指标
    median_dist = np.median(all_min_distances)
    q3_dist = np.percentile(all_min_distances, 75)  # 上四分位数
    
    # 计算最优阈值
    # 使用上四分位数作为阈值基准
    optimal_threshold = q3_dist * 1.5  # 1.5倍的上四分位数是常用的离群值检测方法
    
    # 确保阈值至少为中位数的2倍，但不超过100像素
    optimal_threshold = min(max(optimal_threshold, median_dist * 2), 100)
    
    # 四舍五入到整数
    optimal_threshold = round(optimal_threshold)
    
    print(f"自动计算的最优距离阈值: {optimal_threshold} 像素")
    print(f"最小距离: {all_min_distances[0]:.2f}, 中位数距离: {median_dist:.2f}, 上四分位数距离: {q3_dist:.2f}")
    
    return optimal_threshold

def process_mapping(mapping, new_labels, parent_to_children):
    """
    处理映射，特别处理分裂细胞的标签
    
    参数:
    - mapping: 原始映射字典
    - new_labels: 新标签数组
    - parent_to_children: 父细胞ID到子细胞ID的映射
    
    返回:
    - 处理后的映射字典
    - 处理后的新标签数组
    """
    # 映射字典和标签数组的副本
    processed_mapping = mapping.copy()
    processed_labels = new_labels.copy()
    
    # 统计处理的分裂细胞标签数量
    processed_division_cells = 0
    
    # 检查分裂细胞的标签（格式如"37-1"）
    for i, label in enumerate(processed_labels):
        if isinstance(label, str) and '-' in label:
            processed_division_cells += 1
            
            # 这是一个分裂细胞标签
            parent_id, daughter_id = label.split('-')
            
            # 确保此标签在映射中正确处理
            str_npy_label = str(label)
            if str_npy_label not in processed_mapping:
                # 如果映射中没有此标签，添加它
                processed_mapping[str_npy_label] = label
    
    # 处理父细胞到子细胞的关系
    for parent_id, children_ids in parent_to_children.items():
        if parent_id in processed_mapping:
            # 如果父细胞在映射中，确保其所有子细胞也在映射中
            for child_id in children_ids:
                # 查找子细胞在new_labels中的索引
                child_indices = [i for i, label in enumerate(processed_labels) if str(label) == child_id]
                
                if not child_indices:
                    # 如果子细胞不在new_labels中，我们可能需要添加它
                    continue
                
                # 否则确保子细胞在映射中
                str_child_id = str(child_id)
                if str_child_id not in processed_mapping:
                    processed_mapping[str_child_id] = child_id
    
    if processed_division_cells > 0:
        print(f"已处理 {processed_division_cells} 个分裂细胞标签")
    
    return processed_mapping, processed_labels

def create_label_mapping(json_centers, npy_centers, npy_labels, parent_to_children, threshold=None):
    """
    创建JSON标签到NPY标签的映射
    
    参数:
    - json_centers: JSON文件中的细胞ID到中心点的映射
    - npy_centers: NPY文件中的细胞中心点数组
    - npy_labels: NPY文件中的细胞标签数组
    - parent_to_children: 父细胞ID到子细胞ID的映射
    - threshold: 距离匹配阈值，如果为None则自动计算
    
    返回:
    - 映射字典: {原始标签: 新标签}
    - 新的标签数组
    """
    # 如果没有提供阈值，则自动计算
    if threshold is None:
        threshold = auto_calculate_threshold(json_centers, npy_centers)
    
    # 创建映射: cellpose标签 -> 手动标签
    mapping = {}
    # 创建新的标签数组，初始化为原始标签，但转换为对象类型以支持字符串标签
    new_labels = npy_labels.astype('object').copy()
    
    # 记录已经映射的JSON标签和NPY索引，避免重复映射
    used_json_labels = set()
    used_npy_indices = set()
    
    # 按照距离排序进行映射
    all_mappings = []
    
    # 遍历所有JSON标签
    for json_label, json_center in json_centers.items():
        # 查找最近的NPY细胞
        npy_idx = find_nearest_cell(json_center, npy_centers, threshold)
        
        if npy_idx is not None:
            npy_label = npy_labels[npy_idx]
            distance = np.sqrt(np.sum((np.array(json_center) - npy_centers[npy_idx])**2))
            all_mappings.append((json_label, npy_idx, npy_label, distance))
    
    # 按距离排序映射
    all_mappings.sort(key=lambda x: x[3])
    
    for json_label, npy_idx, npy_label, distance in all_mappings:
        # 如果JSON标签或NPY索引已被映射，跳过
        if json_label in used_json_labels or npy_idx in used_npy_indices:
            continue
        
        used_json_labels.add(json_label)
        used_npy_indices.add(npy_idx)
        
        # 更新映射和新标签数组
        mapping[str(npy_label)] = json_label
        new_labels[npy_idx] = json_label
        
        # 如果当前标签是父细胞并且有子细胞，则也需要标记子细胞
        if json_label in parent_to_children:
            children = parent_to_children[json_label]
            print(f"标签 {json_label} 有 {len(children)} 个子细胞: {children}")
    
    # 处理分裂细胞标签
    mapping, new_labels = process_mapping(mapping, new_labels, parent_to_children)
    
    return mapping, new_labels

def apply_mapping_to_tracking_results(all_tracks, mapping_t0, mapping_t1):
    """
    将映射应用到追踪结果上
    
    参数:
    - all_tracks: 追踪结果数组，格式为 [t0标签, t1标签, 置信度]
    - mapping_t0: t0时间点的标签映射
    - mapping_t1: t1时间点的标签映射
    
    返回:
    - 应用映射后的追踪结果
    """
    if len(all_tracks) == 0 or not isinstance(all_tracks, np.ndarray):
        return all_tracks
    
    # 创建一个新的数组，支持对象类型（可以存储字符串）
    mapped_tracks = np.empty(all_tracks.shape, dtype=object)
    
    # 复制原始数据
    for i in range(all_tracks.shape[0]):
        for j in range(all_tracks.shape[1]):
            mapped_tracks[i, j] = all_tracks[i, j]
    
    # 遍历所有追踪对，更新标签
    for i in range(len(mapped_tracks)):
        # 更新t0标签
        try:
            # 尝试转换为整数标签
            t0_label = str(int(mapped_tracks[i, 0]))
            if t0_label in mapping_t0:
                # 如果在映射中找到，使用映射的标签
                mapped_tracks[i, 0] = mapping_t0[t0_label]
            else:
                # 如果不在映射中，添加"00"前缀
                mapped_tracks[i, 0] = f"00{t0_label}"
        except (ValueError, TypeError) as e:
            # 如果无法转换为整数，使用原始值
            print(f"警告: 无法处理t0标签 {mapped_tracks[i, 0]}: {e}")
            t0_label = str(mapped_tracks[i, 0])
            if t0_label in mapping_t0:
                mapped_tracks[i, 0] = mapping_t0[t0_label]
            else:
                # 无法转换但也不在映射中，添加"00"前缀
                mapped_tracks[i, 0] = f"00{t0_label}"
        
        # 更新t1标签
        try:
            # 尝试转换为整数标签
            t1_label = str(int(mapped_tracks[i, 1]))
            if t1_label in mapping_t1:
                # 如果在映射中找到，使用映射的标签
                mapped_tracks[i, 1] = mapping_t1[t1_label]
            else:
                # 如果不在映射中，添加"00"前缀
                mapped_tracks[i, 1] = f"00{t1_label}"
        except (ValueError, TypeError) as e:
            # 如果无法转换为整数，使用原始值
            print(f"警告: 无法处理t1标签 {mapped_tracks[i, 1]}: {e}")
            t1_label = str(mapped_tracks[i, 1])
            if t1_label in mapping_t1:
                mapped_tracks[i, 1] = mapping_t1[t1_label]
            else:
                # 无法转换但也不在映射中，添加"00"前缀
                mapped_tracks[i, 1] = f"00{t1_label}"
    
    return mapped_tracks

def apply_mapping_to_division_results(all_divisions, mapping_t0, mapping_t1):
    """
    将映射应用到细胞分裂结果上
    
    参数:
    - all_divisions: 细胞分裂结果数组，格式为 [母细胞标签, 子细胞1标签, 子细胞2标签, 置信度]
    - mapping_t0: t0时间点的标签映射
    - mapping_t1: t1时间点的标签映射
    
    返回:
    - 应用映射后的分裂结果
    """
    if len(all_divisions) == 0 or not isinstance(all_divisions, np.ndarray):
        return all_divisions
    
    # 创建一个新的数组，支持对象类型（可以存储字符串）
    mapped_divisions = np.empty(all_divisions.shape, dtype=object)
    
    # 复制原始数据
    for i in range(all_divisions.shape[0]):
        for j in range(all_divisions.shape[1]):
            mapped_divisions[i, j] = all_divisions[i, j]
    
    # 遍历所有分裂信息，更新标签
    for i in range(len(mapped_divisions)):
        # 更新母细胞标签（t0时间点）
        try:
            mother_label = str(int(mapped_divisions[i, 0]))
            if mother_label in mapping_t0:
                mapped_divisions[i, 0] = mapping_t0[mother_label]
            else:
                # 添加"00"前缀表示未在json中找到的标签
                mapped_divisions[i, 0] = f"00{mother_label}"
        except (ValueError, TypeError) as e:
            print(f"警告: 无法处理母细胞标签 {mapped_divisions[i, 0]} 为整数: {e}")
            mother_label = str(mapped_divisions[i, 0])
            if mother_label in mapping_t0:
                mapped_divisions[i, 0] = mapping_t0[mother_label]
            else:
                # 添加"00"前缀
                mapped_divisions[i, 0] = f"00{mother_label}"
        
        # 更新子细胞1标签（t1时间点）
        try:
            daughter1_label = str(int(mapped_divisions[i, 1]))
            if daughter1_label in mapping_t1:
                mapped_divisions[i, 1] = mapping_t1[daughter1_label]
            else:
                # 添加"00"前缀
                mapped_divisions[i, 1] = f"00{daughter1_label}"
        except (ValueError, TypeError) as e:
            print(f"警告: 无法处理子细胞1标签 {mapped_divisions[i, 1]} 为整数: {e}")
            daughter1_label = str(mapped_divisions[i, 1])
            if daughter1_label in mapping_t1:
                mapped_divisions[i, 1] = mapping_t1[daughter1_label]
            else:
                # 添加"00"前缀
                mapped_divisions[i, 1] = f"00{daughter1_label}"
        
        # 更新子细胞2标签（t1时间点）
        try:
            daughter2_label = str(int(mapped_divisions[i, 2]))
            if daughter2_label in mapping_t1:
                mapped_divisions[i, 2] = mapping_t1[daughter2_label]
            else:
                # 添加"00"前缀
                mapped_divisions[i, 2] = f"00{daughter2_label}"
        except (ValueError, TypeError) as e:
            print(f"警告: 无法处理子细胞2标签 {mapped_divisions[i, 2]} 为整数: {e}")
            daughter2_label = str(mapped_divisions[i, 2])
            if daughter2_label in mapping_t1:
                mapped_divisions[i, 2] = mapping_t1[daughter2_label]
            else:
                # 添加"00"前缀
                mapped_divisions[i, 2] = f"00{daughter2_label}"
    
    return mapped_divisions

def visualize_tracking_mapping(image_path, tracks, is_t0=True, output_path=None):
    """
    可视化追踪映射结果
    
    参数:
    - image_path: 图像路径
    - tracks: 追踪结果数组
    - is_t0: 是否为t0时间点的图像
    - output_path: 输出图像路径
    
    返回:
    - 可视化图像
    """
    # 读取图像
    try:
        img = cv2.imread(image_path)
        if img is None:
            img = np.zeros((1024, 1024, 3), dtype=np.uint8)
            print(f"警告: 无法读取图像 {image_path}，使用空白图像")
    except Exception as e:
        print(f"错误: 无法读取图像 {image_path}. 错误: {e}")
        img = np.zeros((1024, 1024, 3), dtype=np.uint8)
    
    # 加载原始标签位置（从stack_info目录）
    
    # 绘制标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    
    # 如果是追踪可视化，只需要在图像上标注出标签编号
    # 这里需要依赖stack_info中的中心点信息
    
    # 保存可视化结果
    if output_path:
        cv2.imwrite(output_path, img)
    
    return img

def main():
    parser = argparse.ArgumentParser(description='将手动标记的JSON标签映射到追踪和分裂结果中的标签')
    parser.add_argument('--json_t0', type=str, required=True, help='0小时的JSON标签文件路径')
    parser.add_argument('--json_t1', type=str, required=True, help='24小时的JSON标签文件路径')
    parser.add_argument('--stack_info_dir', type=str, required=True, help='stack_info目录路径')
    parser.add_argument('--tracking_result_dir', type=str, required=True, help='追踪结果目录路径')
    parser.add_argument('--files_prefix', type=str, required=True, help='文件前缀，如"00hrs_plant1_trim-acylYFP.tif_mask.tif_24hrs_plant1_trim-acylYFP.tif_mask.tif"')
    parser.add_argument('--image_t0', type=str, default='', help='0小时的图像路径（用于可视化）')
    parser.add_argument('--image_t1', type=str, default='', help='24小时的图像路径（用于可视化）')
    parser.add_argument('--output_dir', type=str, default='mapped_tracking_labels', help='输出目录')
    parser.add_argument('--threshold', type=float, default=None, help='距离匹配阈值（像素），不指定则自动计算')
    parser.add_argument('--auto_threshold', action='store_true', help='自动计算最优距离阈值')
    
    args = parser.parse_args()
    
    # 如果指定了auto_threshold，强制使用自动阈值
    if args.auto_threshold:
        args.threshold = None
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载JSON文件中的标签和中心点
    print("加载手动标注的JSON文件...")
    json_centers_t0, parent_to_children_t0 = load_json_labels(args.json_t0)
    json_centers_t1, parent_to_children_t1 = load_json_labels(args.json_t1)
    
    if json_centers_t0 is None or json_centers_t1 is None:
        print("无法加载JSON文件，程序终止")
        return
    
    # 加载NPY文件中的中心点和标签
    print("加载cellpose生成的NPY文件...")
    cen_t0_path = os.path.join(args.stack_info_dir, "cen_00hrs_plant1_trim-acylYFP.tif_mask.tif.npy")
    cen_t1_path = os.path.join(args.stack_info_dir, "cen_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy")
    label_t0_path = os.path.join(args.stack_info_dir, "label_00hrs_plant1_trim-acylYFP.tif_mask.tif.npy")
    label_t1_path = os.path.join(args.stack_info_dir, "label_24hrs_plant1_trim-acylYFP.tif_mask.tif.npy")
    
    try:
        cen_t0 = np.load(cen_t0_path, allow_pickle=True)
        cen_t1 = np.load(cen_t1_path, allow_pickle=True)
        label_t0 = np.load(label_t0_path, allow_pickle=True)
        label_t1 = np.load(label_t1_path, allow_pickle=True)
    except Exception as e:
        print(f"错误: 无法加载NPY文件. 错误: {e}")
        return
    
    print(f"t0时间点: 找到 {len(json_centers_t0)} 个手动标签和 {len(cen_t0)} 个cellpose标签")
    print(f"t1时间点: 找到 {len(json_centers_t1)} 个手动标签和 {len(cen_t1)} 个cellpose标签")
    
    # 创建标签映射
    print("创建标签映射...")
    
    # 如果threshold为None，则会自动计算最优阈值
    mapping_t0, new_labels_t0 = create_label_mapping(json_centers_t0, cen_t0, label_t0, parent_to_children_t0, args.threshold)
    mapping_t1, new_labels_t1 = create_label_mapping(json_centers_t1, cen_t1, label_t1, parent_to_children_t1, args.threshold)
    
    print(f"t0时间点: 成功映射 {len(mapping_t0)} 个标签")
    print(f"t1时间点: 成功映射 {len(mapping_t1)} 个标签")
    
    # 保存映射结果
    mapping_t0_path = os.path.join(args.output_dir, "mapping_t0.json")
    mapping_t1_path = os.path.join(args.output_dir, "mapping_t1.json")
    with open(mapping_t0_path, 'w') as f:
        json.dump(mapping_t0, f, indent=2)
    with open(mapping_t1_path, 'w') as f:
        json.dump(mapping_t1, f, indent=2)
    
    # 加载追踪和分裂结果
    print("加载追踪和分裂结果...")
    
    tracks_path = os.path.join(args.tracking_result_dir, f"all_tracks_stack_{args.files_prefix}.npy")
    divisions_path = os.path.join(args.tracking_result_dir, f"all_divisions_stack_{args.files_prefix}.npy")
    
    try:
        all_tracks = np.load(tracks_path, allow_pickle=True)
        print(f"成功加载追踪结果，形状: {all_tracks.shape}")
    except Exception as e:
        print(f"警告: 无法加载追踪结果文件 {tracks_path}. 错误: {e}")
        all_tracks = np.array([])
    
    try:
        all_divisions = np.load(divisions_path, allow_pickle=True)
        if isinstance(all_divisions, list) and len(all_divisions) == 0:
            print("分裂结果为空列表")
            all_divisions = np.array([])
        else:
            print(f"成功加载分裂结果，形状: {all_divisions.shape}")
    except Exception as e:
        print(f"警告: 无法加载分裂结果文件 {divisions_path}. 错误: {e}")
        all_divisions = np.array([])
    
    # 应用映射到追踪和分裂结果
    print("应用标签映射到追踪和分裂结果...")
    
    mapped_tracks = apply_mapping_to_tracking_results(all_tracks, mapping_t0, mapping_t1)
    mapped_divisions = apply_mapping_to_division_results(all_divisions, mapping_t0, mapping_t1)
    
    # 保存映射后的结果
    mapped_tracks_path = os.path.join(args.output_dir, f"mapped_all_tracks_stack_{args.files_prefix}.npy")
    mapped_divisions_path = os.path.join(args.output_dir, f"mapped_all_divisions_stack_{args.files_prefix}.npy")
    
    # 确保使用allow_pickle=True保存对象数组
    np.save(mapped_tracks_path, mapped_tracks, allow_pickle=True)
    print(f"已保存映射后的追踪结果: {mapped_tracks_path}")
    
    if len(mapped_divisions) > 0:
        np.save(mapped_divisions_path, mapped_divisions, allow_pickle=True)
        print(f"已保存映射后的分裂结果: {mapped_divisions_path}")
    
    print(f"\n映射结果已保存到:")
    print(f"- 追踪映射: {mapped_tracks_path}")
    if len(mapped_divisions) > 0:
        print(f"- 分裂映射: {mapped_divisions_path}")
    
    # 保存一个文本版本的映射结果，方便查看
    mapped_tracks_txt_path = os.path.join(args.output_dir, f"mapped_all_tracks_stack_{args.files_prefix}.txt")
    with open(mapped_tracks_txt_path, 'w') as f:
        f.write("原始T0标签,映射后T0标签,原始T1标签,映射后T1标签,置信度,是否手动标注T0,是否手动标注T1\n")
        for i in range(len(mapped_tracks)):
            # 判断是否是手动标注的标签（不含"00"前缀）
            is_manual_t0 = not (isinstance(mapped_tracks[i, 0], str) and mapped_tracks[i, 0].startswith("00"))
            is_manual_t1 = not (isinstance(mapped_tracks[i, 1], str) and mapped_tracks[i, 1].startswith("00"))
            
            f.write(f"{all_tracks[i, 0]},{mapped_tracks[i, 0]},{all_tracks[i, 1]},{mapped_tracks[i, 1]},{mapped_tracks[i, 2]},{is_manual_t0},{is_manual_t1}\n")
    
    print(f"- 追踪映射文本版: {mapped_tracks_txt_path}")
    
    if len(mapped_divisions) > 0 and len(all_divisions) > 0:
        mapped_divisions_txt_path = os.path.join(args.output_dir, f"mapped_all_divisions_stack_{args.files_prefix}.txt")
        with open(mapped_divisions_txt_path, 'w') as f:
            f.write("原始母细胞标签,映射后母细胞标签,原始子细胞1标签,映射后子细胞1标签,原始子细胞2标签,映射后子细胞2标签,置信度,是否手动标注母细胞,是否手动标注子细胞1,是否手动标注子细胞2\n")
            for i in range(len(mapped_divisions)):
                # 判断是否是手动标注的标签（不含"00"前缀）
                is_manual_mother = not (isinstance(mapped_divisions[i, 0], str) and mapped_divisions[i, 0].startswith("00"))
                is_manual_daughter1 = not (isinstance(mapped_divisions[i, 1], str) and mapped_divisions[i, 1].startswith("00"))
                is_manual_daughter2 = not (isinstance(mapped_divisions[i, 2], str) and mapped_divisions[i, 2].startswith("00"))
                
                f.write(f"{all_divisions[i, 0]},{mapped_divisions[i, 0]},{all_divisions[i, 1]},{mapped_divisions[i, 1]},{all_divisions[i, 2]},{mapped_divisions[i, 2]},{mapped_divisions[i, 3]},{is_manual_mother},{is_manual_daughter1},{is_manual_daughter2}\n")
        print(f"- 分裂映射文本版: {mapped_divisions_txt_path}")
    
    # 添加统计信息
    print("\n标签映射统计:")
    if len(mapped_tracks) > 0:
        manual_t0_count = sum(1 for i in range(len(mapped_tracks)) if not (isinstance(mapped_tracks[i, 0], str) and mapped_tracks[i, 0].startswith("00")))
        manual_t1_count = sum(1 for i in range(len(mapped_tracks)) if not (isinstance(mapped_tracks[i, 1], str) and mapped_tracks[i, 1].startswith("00")))
        print(f"- 追踪中手动标注的T0标签: {manual_t0_count}/{len(mapped_tracks)} ({manual_t0_count/len(mapped_tracks)*100:.1f}%)")
        print(f"- 追踪中手动标注的T1标签: {manual_t1_count}/{len(mapped_tracks)} ({manual_t1_count/len(mapped_tracks)*100:.1f}%)")
    
    if len(mapped_divisions) > 0:
        manual_mother_count = sum(1 for i in range(len(mapped_divisions)) if not (isinstance(mapped_divisions[i, 0], str) and mapped_divisions[i, 0].startswith("00")))
        manual_daughter1_count = sum(1 for i in range(len(mapped_divisions)) if not (isinstance(mapped_divisions[i, 1], str) and mapped_divisions[i, 1].startswith("00")))
        manual_daughter2_count = sum(1 for i in range(len(mapped_divisions)) if not (isinstance(mapped_divisions[i, 2], str) and mapped_divisions[i, 2].startswith("00")))
        print(f"- 分裂中手动标注的母细胞标签: {manual_mother_count}/{len(mapped_divisions)} ({manual_mother_count/len(mapped_divisions)*100:.1f}%)")
        print(f"- 分裂中手动标注的子细胞1标签: {manual_daughter1_count}/{len(mapped_divisions)} ({manual_daughter1_count/len(mapped_divisions)*100:.1f}%)")
        print(f"- 分裂中手动标注的子细胞2标签: {manual_daughter2_count}/{len(mapped_divisions)} ({manual_daughter2_count/len(mapped_divisions)*100:.1f}%)")
    
    print("\n标签映射完成！")

if __name__ == "__main__":
    main()
