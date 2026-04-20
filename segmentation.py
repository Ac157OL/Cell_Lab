#python segmentation.py --main_dir data --plant_idx 0 --segmentation cellpose4 --auto_diameter --visualize
import numpy as np
import os, pdb, cv2
import tifffile
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm
from cellpose4 import models, core, io, plot
from cellpose3 import models as models3  # 导入cellpose3用于细胞直径估算
from data_process import STACK_INF0_3D, STACK_INF0_Registration
import random

# 初始化 Cellpose 日志记录器
io.logger_setup()

# 从cell_segmentation_visualization.py导入质心提取函数
def extract_centroids(masks):
    """提取每个细胞区域的质心"""
    # 获取唯一标签(跳过背景标签0)
    labels = np.unique(masks)[1:]
    centroids = []
    
    # 计算每个细胞区域的质心
    for label in tqdm(labels, desc="计算细胞质心"):
        # 获取当前标签的坐标
        y, x = np.where(masks == label)
        if len(y) < 100:  # 过滤过小的区域
            continue
        # 计算质心
        centroid_x = int(np.mean(x))
        centroid_y = int(np.mean(y))
        centroids.append((centroid_x, centroid_y, label))
    
    return centroids

def generate_random_colors(num_colors):
    """生成随机颜色列表，确保颜色足够区分"""
    colors = []
    for _ in range(num_colors):
        color = [random.randint(0, 255) for _ in range(3)]
        colors.append(color)
    return colors

def colorize_segmentation(segmentation):
    """根据分割标签上色"""
    # 获取唯一标签(跳过背景标签0)
    labels = np.unique(segmentation)[1:]
    
    # 生成颜色字典
    colors = generate_random_colors(len(labels))
    color_dict = {label: colors[i] for i, label in enumerate(labels)}
    
    # 创建彩色图像
    colored_image = np.zeros((*segmentation.shape, 3), dtype=np.uint8)
    
    # 为每个标签区域上色
    for label, color in tqdm(color_dict.items(), desc="为细胞区域上色"):
        colored_image[segmentation == label] = color
    
    return colored_image, color_dict, labels

def mark_centroids_on_image(image, centroids, font_scale=0.5, thickness=1, circle_radius=3):
    """在图像上标记质心位置和标签"""
    marked_image = image.copy()
    
    for x, y, label in centroids:
        # 在质心位置画圆
        cv2.circle(marked_image, (x, y), circle_radius, (255, 255, 255), thickness)
        
        # 在质心位置添加标签文本
        cv2.putText(marked_image, str(label), (x + 5, y), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    
    return marked_image

def parse_args():
    parser = argparse.ArgumentParser(description="使用 Cellpose 进行植物细胞分割")
    
    parser.add_argument("--main_dir", type=str, default="data", help="包含植物数据的主目录")
    parser.add_argument("--plant_idx", type=int, default=6, help="数据集中植物的索引")
    parser.add_argument("--segmentation", type=str, default="cellpose4", help="分割方法名称")
    parser.add_argument("--diameter", type=float, default=None, help="细胞直径估计值（像素），不提供则自动估算")
    parser.add_argument("--auto_diameter", action="store_true", help="自动估算细胞直径")
    parser.add_argument("--visualize", action="store_true", help="生成可视化结果")
    parser.add_argument("--font_scale", type=float, default=0.5, help="标签文本大小")
    parser.add_argument("--thickness", type=int, default=1, help="文本和圆圈线条粗细")
    parser.add_argument("--circle_radius", type=int, default=3, help="质心标记圆的半径")
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    plant_names = ['plant_1', 'plant_2', 'plant_4', 'plant_13', 'plant_15', 'plant_18', 'test_plant']
    
    # 检查植物索引是否有效
    if args.plant_idx < 0 or args.plant_idx >= len(plant_names):
        raise ValueError(f"无效的植物索引 {args.plant_idx}。请选择 0 到 {len(plant_names) - 1} 之间的值。")
    
    # 定义数据和分割结果的目录
    data_dir = os.path.join(args.main_dir, plant_names[args.plant_idx], "microscopic_images")
    segmentation_dir = os.path.join(args.main_dir, plant_names[args.plant_idx], args.segmentation, "seg")
    
    # 如果启用可视化，创建可视化目录
    if args.visualize:
        vis_dir = os.path.join(args.main_dir, plant_names[args.plant_idx], args.segmentation, "visualization")
        os.makedirs(vis_dir, exist_ok=True)

    print(f"数据目录: {data_dir}")
    print(f"分割目录: {segmentation_dir}")
    print(f"分割模式: 2D")
    
    # 如果没有提供直径参数或指定了自动估算，则设置自动估算标志
    auto_estimate_diameter = args.auto_diameter or args.diameter is None
    if not auto_estimate_diameter:
        print(f"细胞直径: {args.diameter} 像素 (手动指定)")
    else:
        print("细胞直径: 自动估算")

    # 创建分割目录（如果不存在）
    os.makedirs(segmentation_dir, exist_ok=True)

    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据目录 {data_dir} 不存在！")

    # 获取 TIFF 文件列表
    files = [f for f in os.listdir(data_dir) if f.endswith('.tif')]

    # 检查是否找到 TIFF 文件
    if not files:
        raise ValueError(f"在 {data_dir} 中未找到 TIFF 文件。")

    # 检查能否用 GPU
    if not core.use_gpu():
        print("警告：无法使用GPU，将使用CPU进行处理")
    
    # 初始化 Cellpose 模型 (cellpose4)
    model = models.CellposeModel(gpu=True)  # 使用cellpose4模型
    
    # 如果需要自动估算直径，初始化cellpose3模型
    if auto_estimate_diameter:
        size_model = models3.Cellpose(model_type="cyto3", gpu=True)
    
    # 设置参数
    flow_threshold = 0.4
    cellprob_threshold = 0.0
    batch_size = 32

    # 遍历并处理图像文件
    for file_name in tqdm(files, desc="处理图像"):
        file_path = os.path.join(data_dir, file_name)
        data = tifffile.imread(file_path)
        
        # 估计直径
        if auto_estimate_diameter:
            # 使用cellpose3自动估算直径
            diams, _ = size_model.sz.eval(
                data,
                channels=[0, 0],  # 根据实际图像通道调整
                normalize=True,
                invert=False
            )
            print(f"图像 {file_name} 的估算直径: {diams:.2f} 像素")
        else:
            # 使用命令行参数指定的直径
            diams = args.diameter
        
        # 对图像执行分割 (cellpose4方式，仅2D)
        masks, flows, styles = model.eval(
            data,
            batch_size=batch_size,
            diameter=diams,
            flow_threshold=flow_threshold,
            cellprob_threshold=cellprob_threshold
        )

        # 保存分割掩码（保留_mask后缀以做区别）
        output_mask_path = os.path.join(segmentation_dir, f"{file_name}_mask.tif")
        tifffile.imwrite(output_mask_path, masks)
        
        # 如果启用可视化，生成可视化结果
        if args.visualize:
            # 提取质心（使用新方法）
            centroids = extract_centroids(masks)
            
            # 生成彩色分割图
            colored_masks, _, _ = colorize_segmentation(masks)
            
            # 在彩色图上标记质心和标签
            marked_image = mark_centroids_on_image(
                colored_masks, centroids, 
                font_scale=args.font_scale, 
                thickness=args.thickness, 
                circle_radius=args.circle_radius
            )
            
            # 保存彩色分割图
            vis_filename = f"{file_name}_visualization.tif"
            vis_path = os.path.join(vis_dir, vis_filename)
            tifffile.imwrite(vis_path, marked_image)
            print(f"保存可视化结果: {vis_path}")
            
            # 创建原图和掩码的叠加效果
            overlay_img = data
            if len(data.shape) == 2:  # 灰度图像转换为RGB
                overlay_img = cv2.cvtColor(data, cv2.COLOR_GRAY2RGB)
            elif data.shape[2] == 1:  # 单通道转换为RGB
                overlay_img = cv2.cvtColor(data.squeeze(), cv2.COLOR_GRAY2RGB)
            
            # 确保图像是8位RGB格式
            if overlay_img.dtype != np.uint8:
                overlay_img = (overlay_img / overlay_img.max() * 255).astype(np.uint8)
            
            # 创建半透明叠加
            alpha = 0.5
            overlay = cv2.addWeighted(overlay_img, 1-alpha, colored_masks, alpha, 0)
            overlay = mark_centroids_on_image(
                overlay, centroids, 
                font_scale=args.font_scale, 
                thickness=args.thickness, 
                circle_radius=args.circle_radius
            )
            
            # 保存叠加效果图
            overlay_filename = f"{file_name}_overlay.tif"
            overlay_path = os.path.join(vis_dir, overlay_filename)
            tifffile.imwrite(overlay_path, overlay)
            print(f"保存叠加效果: {overlay_path}")

    # 数据预处理 - 确保传递正确的索引
    print("开始生成Stack信息...")
    STACK_INF0_3D(args.main_dir, plant_names, plant_idx=[args.plant_idx], segmentation=args.segmentation)
    print("开始生成Registration信息...")
    STACK_INF0_Registration(args.main_dir, plant_names, plant_idx=[args.plant_idx], segmentation=args.segmentation)

if __name__ == "__main__":
    main()