# python Inference_Tracking_Celldiv.py --main_dir data --plant_idx 6 --segmentation cellpose
# 命令行执行示例，用于细胞分裂追踪推理

import sys
sys.path.append('graph_sim')
# 添加graph_sim模块路径到系统路径

import sys,os,argparse,copy
sys.path.insert(0,'graph_sim')  # 将graph_sim目录添加到Python模块搜索路径的最前面

import torch  # 导入PyTorch库
from torchvision import datasets, transforms  # 导入PyTorch视觉库中的数据集和变换模块
from torch.utils.data import Dataset, DataLoader  # 导入数据集和数据加载器
from torch import nn, optim  # 导入神经网络和优化器模块


import numpy as np  # 导入NumPy库用于科学计算
from numpy import random  # 导入随机数生成模块
import pickle, json  # 导入序列化和JSON处理库
from PIL import Image  # 导入PIL库处理图像
import open3d as o3d  # 导入Open3D库处理3D点云数据
from tqdm import tqdm  # 导入进度条库
import matplotlib.pyplot as plt  # 导入matplotlib用于绘图
import h5py, scipy  # 导入HDF5文件处理和科学计算库

import torch.nn as nn  # 导入PyTorch神经网络模块
import torch.nn.functional as F  # 导入PyTorch函数式接口
from graph_sim.utils import str2bool, to_cuda  # 从graph_sim模块导入工具函数

import matplotlib.pyplot as plt  # 再次导入matplotlib绘图库
from itertools import combinations  # 导入组合工具

from model import *  # 导入模型定义
from data_loaders_inference import *  # 导入推理数据加载器
from utils_tracking_2 import *  # 导入追踪工具函数
from Registration import get_Registration_Matrix  # 导入配准矩阵获取函数

from visualize import visualize_and_save  # 导入可视化和保存函数
import pdb  # 导入Python调试器



SEED = 1337  # 设置随机种子
torch.manual_seed(SEED)  # 为PyTorch设置随机种子
np.random.seed(SEED)  # 为NumPy设置随机种子

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser()

    parser.add_argument('--batch_size', type=int, default=4)  # 批处理大小，减小为4以减轻GPU负担
    parser.add_argument('--ckp', type=str, default='checkpoints')  # 检查点目录
    parser.add_argument('--main_dir', type=str, default= 'data')  # 主数据目录
    parser.add_argument('--plant_idx', type=int, default= 0)  # 植物索引
    parser.add_argument('--segmentation', type=str,default='cellpose')  # 分割方法
    parser.add_argument('--n_points', type=int, default= 15)  # 采样点数量
    parser.add_argument('--k', type=int, default= 6)  # KNN参数
    parser.add_argument('--n_cand', type=int, default= 20)  # 候选数量
    parser.add_argument('--max_dist', type=int, default= 15)  # 最大距离阈值
    parser.add_argument('--v_size', type=int, default= 100)  # 体素化尺寸
    parser.add_argument('--cell_div_th', type=float, default= 0.9)  # 细胞分裂阈值

    parser.add_argument('--checkpoint_Registration', type=str, default= 'checkpoints/Registration_ckp.pt')  # 配准模型检查点路径
    parser.add_argument('--checkpoint_cell_division', type=str, default= 'checkpoints/cell_div_ckp.pt')  # 细胞分裂模型检查点路径
    parser.add_argument('--checkpoint_tracking', type=str, default='checkpoints/tracking_ckp.pt')  # 追踪模型检查点路径
    parser.add_argument('--checkpoint_graph_pair', type=str, default='checkpoints/graph_pair_ckp.pt')  # 图对模型检查点路径

    parser.add_argument('--sched', type=str)  # 调度器参数
    args = parser.parse_args()

    return args

args = parse_args()  # 解析命令行参数
print(args)  # 打印参数


def main():
    plant_name = ['plant_1','plant_2','plant_4','plant_13','plant_15','plant_18','test_plant']  # 植物名称列表
    MAIN_DIR = args.main_dir  # 主数据目录
    seg_method = args.segmentation  # 分割方法
    plant_idx = args.plant_idx  # 植物索引

    target_plant = plant_name[args.plant_idx]  # 目标植物名称
    target_plant_dir = os.path.join(MAIN_DIR,target_plant,seg_method)  # 目标植物目录
    seg_dir = os.path.join(target_plant_dir,'seg')  # 分割结果目录
    seg_files = sorted([f for f in os.listdir(seg_dir) if f.endswith('.tif')])  # 获取所有tif格式的分割文件

    # 创建保存结果的目录
    save_dir_label = f'results/label/{seg_method}_{target_plant}'  # 标签保存目录
    save_dir_vis = f'results/visual/{seg_method}_{target_plant}'  # 可视化保存目录
    os.makedirs(save_dir_label,exist_ok=True)  # 创建标签目录（如果不存在）
    os.makedirs(save_dir_vis,exist_ok=True)  # 创建可视化目录（如果不存在）


    # 加载追踪模型
    model_track = Graph_Similarity_Model(input_dim=3,n_points=args.n_points,n_edges = 16, output_dim = 512)  # 创建追踪模型
    model_track.load_state_dict(torch.load(args.checkpoint_tracking, weights_only=True))  # 加载模型权重
    model_track = model_track.cuda()  # 将模型移到GPU
    model_track.eval()  # 设置为评估模式

    # 加载图对模型
    model_pair = Graph_Pair_Model(input_dim=3,n_points=args.n_points,n_edges = 16, output_dim = 512)  # 创建图对模型
    model_pair.load_state_dict(torch.load(args.checkpoint_graph_pair, weights_only=True))  # 加载模型权重
    model_pair = model_pair.cuda()  # 将模型移到GPU
    model_pair.eval()  # 设置为评估模式

    # 加载细胞分裂模型
    model_div = C3D(ip_shape=args.v_size)  # 创建3D卷积模型
    model_div.load_state_dict(torch.load(args.checkpoint_cell_division, weights_only=True))  # 加载模型权重
    model_div = model_div.cuda()  # 将模型移到GPU
    model_div.eval()  # 设置为评估模式
    model_div.eval()  # 设置为评估模式


    n = len(seg_files)  # 分割文件数量
    d = 1  # 时间步长，这里设为1帧


    start = 0  # 起始帧索引

    for t1 in tqdm(range(start,n-d)):  # 遍历所有连续的时间帧对
        # 读取分割结果
        seg0 = tifffile.imread(os.path.join(seg_dir,seg_files[t1]))  # 读取第一帧分割结果
        seg1 = tifffile.imread(os.path.join(seg_dir,seg_files[t1+d]))  # 读取第二帧分割结果
        
        # 执行配准
        Registration_Mtx = get_Registration_Matrix(args,target_plant_dir, t1,t1+d, thresh=0.98, weight=0.7)  # 获取配准矩阵

        # 准备数据加载器
        cell_div_data = mother_daughter_pair_loader(MAIN_DIR,plant_name = plant_name, plant_idx= plant_idx,t1 = t1,t2 = t1+d, Reg_Mtx = Registration_Mtx,n_cand = args.n_cand,segmentation=seg_method)  # 母细胞-子细胞对数据加载器
        graph_pair_data = Graph_pair_loader(MAIN_DIR,plant_name = plant_name,plant_idx= plant_idx, Reg_Mtx = Registration_Mtx, n_points=args.n_points-1,k=args.k,max_dist=args.max_dist,segmentation=seg_method)  # 图对数据加载器
        plant_data = Plant_data_loader(MAIN_DIR,plant_name = plant_name,plant_idx= plant_idx,t1 = t1,t2 = t1+d, Reg_Mtx = Registration_Mtx, n_points=args.n_points-1,k=args.k,n_cand = args.n_cand,max_dist=args.max_dist,segmentation=seg_method)  # 植物数据加载器
        # 修改DataLoader配置，使用单GPU模式，批处理大小为args.batch_size，关闭多进程加载
        plant_loader = DataLoader(plant_data, batch_size=args.batch_size, num_workers=0, shuffle=False, pin_memory=True)  # 创建数据加载器


        # 细胞分裂检测
        all_div_info, _ = cell_division_detection(cell_div_data, seg0, seg1, model_div, graph_pair_data, model_pair, args.cell_div_th)  # 检测细胞分裂，传递model_div、graph_pair_data和model_pair参数

        # 处理细胞分裂结果
        if len(all_div_info)>0:  # 如果检测到细胞分裂
            # 打印出all_div_info的形状和内容，便于调试
            print("all_div_info shape:", all_div_info.shape)
            print("all_div_info content:", all_div_info)
            
            mother = all_div_info[:,0]  # 获取母细胞标签
            # 检查all_div_info的列数是否足够
            if all_div_info.shape[1] >= 3:
                daughter = all_div_info[:,1:3]  # 获取子细胞标签对
                all_d = (copy.deepcopy(daughter)).flatten()  # 展平子细胞标签为一维数组
            else:
                print("Warning: all_div_info column count insufficient, expected at least 3 columns")
                mother = all_div_info[:,0]  # 获取母细胞标签
                # 如果列数不足，初始化空数组
                daughter = np.array([])
                all_d = np.array([])

        else:  # 如果没有检测到细胞分裂
            mother = []  # 母细胞标签为空
            daughter = []  # 子细胞标签为空
            all_d = []  # 所有子细胞标签为空
            
        # 细胞追踪
        corr_label_0,corr_label_1,track_scores = tracker(plant_loader, model_track)  # 执行初始追踪
        corr_label_0,corr_label_1,track_scores = track_rest(plant_data,corr_label_0,corr_label_1,track_scores)  # 追踪剩余未匹配的细胞

        # 处理追踪结果，排除细胞分裂相关的标签
        tr_0 = []  # 存储最终第一帧标签
        tr_1 = []  # 存储最终第二帧标签
        tr_score = []  # 存储最终置信度分数

        for kk in range(len(corr_label_0)):  # 遍历所有追踪标签对

            # 如果标签是母细胞或子细胞，则跳过（避免重复计算）
            if (corr_label_0[kk] in mother) or (corr_label_1[kk] in all_d):
                continue

            tr_0.append(corr_label_0[kk])  # 添加第一帧标签
            tr_1.append(corr_label_1[kk])  # 添加第二帧标签
            tr_score.append(track_scores[kk])  # 添加置信度分数


        # 将结果转换为numpy数组并调整形状
        tr_0  = np.array(tr_0)  # 转换为NumPy数组
        tr_0 = np.resize(tr_0,(len(tr_0),1))  # 调整为列向量
        
        tr_1  = np.array(tr_1)  # 转换为NumPy数组
        tr_1 = np.resize(tr_1,(len(tr_1),1))  # 调整为列向量

        tr_score  = np.array(tr_score)  # 转换为NumPy数组
        tr_score = np.resize(tr_score,(len(tr_score),1))  # 调整为列向量

        # 合并所有追踪信息：第一帧标签、第二帧标签和置信度分数
        all_tracks = np.concatenate((tr_0,tr_1,tr_score),axis=1)  # 水平拼接

        # 保存追踪结果
        np.save(f'{save_dir_label}/all_tracks_stack_{seg_files[t1]}_{seg_files[t1+d]}.npy',all_tracks)  # 保存追踪结果
        np.save(f'{save_dir_label}/all_divisions_stack_{seg_files[t1]}_{seg_files[t1+d]}.npy',all_div_info)  # 保存分裂结果


        # 可视化结果并保存
        visualize_and_save(seg0,seg1,all_tracks[:,0],all_tracks[:,1],f'{save_dir_vis}/output_time_pair_{t1}_{seg_files[t1]}',f'{save_dir_vis}/output_time_pair_{t1}_{seg_files[t1+d]}')



def find_point_knn(c, cen):
    """
    查找点的K近邻
    
    参数:
        c: 中心点
        cen: 所有点集
    返回:
        knn_idx: 按距离排序的近邻点索引
    """
    a = np.linalg.norm(cen-c, axis=1)  # 计算点c到点集cen中所有点的欧几里得距离
    knn_idx = np.argsort(a)  # 根据距离排序得到索引
    return knn_idx


def tracker(loader, model_track):
    """
    细胞追踪主函数
    
    参数:
        loader: 数据加载器
        model_track: 追踪模型
    返回:
        corr_label_1: 第一帧中的对应标签
        corr_label_2: 第二帧中的对应标签
        all_scores: 追踪置信度分数
    """
    
    print("开始追踪过程...")
    # 添加数据加载器长度的调试信息
    try:
        print(f"数据加载器长度: {len(loader)}")
    except:
        print("无法获取数据加载器长度")
    
    loader = tqdm(loader)  # 添加进度条
    corr_label_1 = []  # 存储第一帧标签
    corr_label_2 = []  # 存储第二帧标签
    score = []  # 存储置信度分数

    
    with torch.no_grad():  # 禁用梯度计算，用于推理模式

        for i, data_batch in enumerate(loader):  # 遍历数据批次
            print(f"处理批次 {i}...")

            try:
                PT0,KNN_PT0,PT1,KNN_PT1,MASK, label,cand = to_cuda(data_batch,1)  # 将数据移至CUDA设备
                
                label = label.cpu().detach().numpy()  # 将标签转为NumPy数组
                cand = cand.cpu().detach().numpy()  # 将候选标签转为NumPy数组

                p = torch.zeros(label.shape[0],args.n_cand+1).cuda()  # 创建概率矩阵

                for j in range(args.n_cand):  # 遍历所有候选项
                    print(f"  处理候选项 {j}/{args.n_cand}...")

                    pt0 = PT0[:,j,:,:]  # 获取第一帧点集
                    knn_pt0 = KNN_PT0[:,j,:,:]  # 获取第一帧KNN点集
                    pt1 = PT1[:,j,:,:]  # 获取第二帧点集
                    knn_pt1 = KNN_PT1[:,j,:,:]  # 获取第二帧KNN点集
                    mask = MASK[:,j,:]  # 获取掩码

                    out1,out2 = model_track(pt0, knn_pt0, pt1, knn_pt1, mask)  # 使用追踪模型获取输出
                    print(f"  模型执行完成，输出形状: {out2.shape}")

                    p[:,j] = out2.view(-1)  # 存储模型输出概率
            except Exception as e:
                print(f"处理批次 {i} 时出错: {e}")
                continue

            non_p = 1 - torch.max(p[:,0:-1],dim=1)[0]  # 计算非匹配概率
            p[:,-1] = non_p  # 存储非匹配概率

            pred_idx = torch.argmax(p,dim = 1)  # 获取最大概率索引
            pred_score = torch.max(p,dim = 1)[0]  # 获取最大概率值

            pred_idx = pred_idx.cpu().detach().numpy()  # 转换为NumPy数组
            pred_score = pred_score.cpu().detach().numpy()  # 转换为NumPy数组


            # 收集匹配结果
            for k in range(label.shape[0]):
                
                if pred_idx[k]==args.n_cand:  # 如果预测为非匹配类别，则跳过
                    continue

                corr_label_1.append(label[k][0])  # 添加第一帧标签
                corr_label_2.append(cand[k,pred_idx[k]])  # 添加第二帧对应标签
                score.append(pred_score[k])  # 添加匹配置信度


    corr_label_1 = np.array(corr_label_1)  # 转换为NumPy数组
    corr_label_2 = np.array(corr_label_2)  # 转换为NumPy数组
    score = np.array(score)  # 转换为NumPy数组


    tr1 = []  # 存储最终第一帧标签
    tr2 = []  # 存储最终第二帧标签
    s = []  # 存储最终置信度分数
    for i in range(len(corr_label_2)):  # 遍历所有第二帧标签
        
        if corr_label_2[i] in tr2:  # 如果标签已经在跟踪结果中，则跳过（避免一个细胞被追踪多次）
            continue

        loc = np.where(corr_label_2==corr_label_2[i])[0]  # 找到所有匹配到该标签的位置

        if score[loc[0]]>=0.80:  # 如果置信度大于0.8

            if len(loc)==1:  # 如果只有一个匹配
                tr1.append(corr_label_1[loc[0]])  # 添加第一帧标签
                tr2.append(corr_label_2[loc[0]])  # 添加第二帧标签
                s.append(score[loc[0]])  # 添加置信度

            else:  # 如果有多个匹配，选择置信度最高的
                d = score[loc]
                ind = np.argmax(d)
                tr1.append(corr_label_1[loc[ind]])
                tr2.append(corr_label_2[loc[ind]])
                s.append(score[loc[ind]])



    tr1 = np.array(tr1)  # 转换为NumPy数组
    tr2 = np.array(tr2)  # 转换为NumPy数组
    s = np.array(s)  # 转换为NumPy数组

    sorted_idx = np.flip(np.argsort(np.array(s)))  # 根据置信度排序索引（降序）

    corr_label_1 = np.array([ tr1[ff] for ff in sorted_idx])  # 按置信度排序第一帧标签
    corr_label_2 = np.array([ tr2[ff] for ff in sorted_idx])  # 按置信度排序第二帧标签
    all_scores = np.array([ s[ff] for ff in sorted_idx])  # 按置信度排序分数



    return corr_label_1,corr_label_2,all_scores  # 返回结果


def evaluate_track(tr1, tr2, plant_data):
    """
    评估追踪结果的准确性
    
    参数:
        tr1: 预测的第一帧标签
        tr2: 预测的第二帧标签
        plant_data: 植物数据对象，包含真实标签
    返回:
        match: 正确匹配的数量
        found: 找到的标签数量
        len(plant_data.gt_l0): 真实标签总数
    """
    match = 0  # 匹配正确的数量
    found = 0  # 找到标签的数量
    for i in range(len(plant_data.gt_l0)):  # 遍历所有真实标签
        idx1 = np.where(tr1==plant_data.gt_l0[i])[0]  # 查找预测中是否包含真实标签

        if len(idx1)>0:  # 如果找到了
            found+=1  # 增加找到的计数

            l = idx1[0]  # 获取第一个匹配位置
            
            if tr2[l]== plant_data.gt_l1[i]:  # 如果第二帧标签也匹配
                match+=1  # 增加正确匹配计数

    
    # match/(len(plant_data.gt_l0)+1e-20)
    return match, found, len(plant_data.gt_l0)

def evaluate_division(mother, daughter, cell_division_data):
    """
    评估细胞分裂检测结果的准确性
    
    参数:
        mother: 预测的母细胞标签
        daughter: 预测的子细胞标签
        cell_division_data: 细胞分裂数据对象，包含真实标签
    返回:
        match: 正确匹配的数量
        found: 找到的母细胞数量
        len(cell_division_data.gt_mother): 真实母细胞总数
    """
    match = 0  # 匹配正确的数量
    found = 0  # 找到母细胞的数量

    for i in range(len(cell_division_data.gt_mother)):  # 遍历所有真实母细胞
        idx1 = np.where(mother==cell_division_data.gt_mother[i])[0]  # 查找预测中是否包含真实母细胞

        if len(idx1)>0:  # 如果找到了
            found+=1  # 增加找到的计数

            l = idx1[0]  # 获取第一个匹配位置
            d_out = np.sort(daughter[l])  # 对预测的子细胞标签排序
            d_gt = np.sort(cell_division_data.gt_daughter[i])  # 对真实的子细胞标签排序
            if d_out[0]== d_gt[0] and d_out[1]== d_gt[1]:  # 如果两个子细胞都匹配
                match+=1  # 增加正确匹配计数

    
    # match/(len(plant_data.gt_l0)+1e-20)
    return match, found, len(cell_division_data.gt_mother)

def track_rest(plant_data, corr_label_0, corr_label_1, track_scores):
    """
    追踪剩余未匹配的细胞
    
    参数:
        plant_data: 植物数据对象
        corr_label_0: 当前已匹配的第一帧标签
        corr_label_1: 当前已匹配的第二帧标签
        track_scores: 当前匹配的置信度分数
    返回:
        corr_label_0: 更新后的第一帧标签
        corr_label_1: 更新后的第二帧标签
        track_scores: 更新后的置信度分数
    """
    corr_label_0 = corr_label_0.tolist()  # 转换为列表
    corr_label_1 = corr_label_1.tolist()  # 转换为列表
    track_scores = track_scores.tolist()  # 转换为列表

    label0 = plant_data.label_0  # 获取第一帧所有标签
    label1 = plant_data.label_1  # 获取第二帧所有标签
    cen_0 = plant_data.cen_0  # 获取第一帧中心点
    cen_1 = plant_data.cen_1  # 获取第二帧中心点
    neighbour0 = get_neighbouring_structure_knn(cen_0, 150)  # 获取第一帧KNN邻居结构
    neighbour1 = get_neighbouring_structure_knn(cen_1, 150)  # 获取第二帧KNN邻居结构

    aa = 0
    while aa<len(corr_label_1):  # 遍历所有已匹配的标签对

        # 获取当前匹配对在原始数据中的索引
        idx0 = np.where(label0==corr_label_0[aa])[0][0]  # 第一帧标签索引
        idx1 = np.where(label1==corr_label_1[aa])[0][0]  # 第二帧标签索引

        # 获取邻居索引
        nbr0 = copy.deepcopy(neighbour0[idx0])  # 复制第一帧邻居
        nbr1 = copy.deepcopy(neighbour1[idx1])  # 复制第二帧邻居

        # 创建KNN图
        cord_c0 = create_graph_knn(cen_0, nbr0, T=np.eye(4))  # 创建第一帧KNN图
        cord_c1 = create_graph_knn(cen_1, nbr1, T=np.eye(4))  # 创建第二帧KNN图

        # 计算距离矩阵并找到对应关系
        c00, c11, corr0, corr1, _ = distance_matrix(cord_c0, cord_c1, 8)

        # 遍历找到的对应关系
        for z in range(len(corr0)):
            # 获取对应的标签
            x0 = label0[nbr0[corr0[z]]]  # 第一帧标签
            x1 = label1[nbr1[corr1[z]]]  # 第二帧标签

            # 如果这两个标签都还没有匹配，则添加到结果中
            if (x0 not in corr_label_0) and (x1 not in corr_label_1):
                corr_label_0.append(x0)  # 添加第一帧标签
                corr_label_1.append(x1)  # 添加第二帧标签
                track_scores.append(0.5)  # 添加固定置信度分数

        aa+=1  # 增加索引

    # 将结果转换回NumPy数组
    corr_label_0 = np.array(corr_label_0)
    corr_label_1 = np.array(corr_label_1)
    track_scores = np.array(track_scores)

    # 返回更新后的结果
    return corr_label_0, corr_label_1, track_scores




def voxelization(pc, n):
    """
    将点云转换为体素网格表示
    
    参数:
        pc: 输入点云，形状为(N, 3)
        n: 体素网格的尺寸
    返回:
        box: 体素化后的3D网格，形状为(n, n, n)
    """
   
    c = np.mean(pc, axis=0)                   # 计算点云的中心
    pc0 = pc - c + n // 2                     # 将点云平移到体素网格中心附近
    pc1 = np.round(pc0)                       # 四舍五入到最近的整数体素坐标
    pc2 = np.clip(pc1, 0, n - 1).astype(int) # 限制坐标在 [0, n-1] 范围内，并转换为整数索引

    box = np.zeros((n, n, n))                 # 初始化体素网格
    box[pc2[:, 0], pc2[:, 1], pc2[:, 2]] = 1 # 将对应体素位置置为1，表示有点

   
    return box


def get_nbr_score(data_batch, model_pair):
    """
    获取邻居相似性分数
    
    参数:
        data_batch: 输入数据批次
        model_pair: 图对模型
    返回:
        nbr_score: 邻居相似性分数
    """

    # 将数据转换为正确的格式并添加批次维度
    data_batch = [torch.unsqueeze(torch.from_numpy(temp), dim=0) for temp in data_batch]

    with torch.no_grad():  # 禁用梯度计算
        pt0, knn_pt0, pt1, knn_pt1, mask, _ = to_cuda(data_batch, 1)  # 将数据移至CUDA设备
        _, nbr_score = model_pair(pt0, knn_pt0, pt1, knn_pt1, mask)  # 使用模型计算邻居分数

        nbr_score = nbr_score.cpu().detach().numpy()  # 将结果转为NumPy数组
        nbr_score = nbr_score[0][0]  # 获取分数值

    return nbr_score



def cell_division_detection(cell_div_data, seg0, seg1, model_div, graph_pair_data, model_pair, cell_div_th=0.7):
    """
    细胞分裂检测函数
    
    参数:
        cell_div_data: 细胞分裂数据对象
        seg0: 第一帧分割结果
        seg1: 第二帧分割结果
        model_div: 细胞分裂模型
        graph_pair_data: 图对数据对象
        model_pair: 图对模型
        cell_div_th: 细胞分裂阈值，默认为0.7
    返回:
        all_div_info: 所有检测到的分裂信息
        all_d: 所有子细胞标签
    """

    mother = []  # 存储母细胞标签
    daughter = []  # 存储子细胞标签对
    div_scores = []  # 存储分裂置信度分数
    all_d = []  # 存储所有子细胞标签

    n = cell_div_data.__len__()  # 获取数据数量

    for i in tqdm(range(n)):  # 遍历所有可能的母细胞

        l0, daughter_cand = cell_div_data.__getitem__(i)  # 获取当前母细胞和候选子细胞对

        # 获取母细胞点云
        loc0 = np.array(np.where(seg0==l0)).T  # 找到母细胞在第一帧中的所有像素位置
        try:
            tt = points_to_pcd(loc0).transform(cell_div_data.T)  # 对母细胞点云应用配准变换
        except Exception as e:
            print(f"Error in points_to_pcd for l0={l0}: {e}")  # 错误处理
            continue
        pc0 = np.array(tt.points)  # 获取变换后的点云
        box0 = np.max(pc0,axis=0) - np.min(pc0,axis=0)  # 计算边界框大小
        vox_0 = voxelization(pc0,args.v_size)  # 体素化母细胞

        div_score = []  # 存储分裂分数


        for j in range(daughter_cand.shape[0]):  # 遍历所有候选子细胞对

            l1 = daughter_cand[j,0]  # 第一个子细胞标签
            l2 = daughter_cand[j,1]  # 第二个子细胞标签

            # 获取两个子细胞的点云
            loc1 = np.array(np.where(seg1==l1)).T  # 第一个子细胞像素位置
            loc2 = np.array(np.where(seg1==l2)).T  # 第二个子细胞像素位置

            pc1 = np.concatenate((loc1,loc2),axis=0)  # 合并两个子细胞点云
            box1 = np.max(pc1,axis=0) - np.min(pc1,axis=0)  # 计算子细胞合并后的边界框
            delta = np.divide(np.abs(box1-box0),box0)  # 计算边界框变化率
            th = np.max(delta)  # 获取最大变化率

            if th>0.5:  # 如果变化太大，则跳过（过滤不合理的候选对）
                continue

            # 对子细胞对进行体素化
            vox_1 = voxelization(pc1,args.v_size)  # 体素化子细胞
            diff = vox_0-vox_1  # 计算母细胞和子细胞体素的差异
            diff = diff.astype(np.float32)  # 转换为float32类型
            diff = torch.from_numpy(diff)  # 转换为PyTorch张量
            diff = torch.unsqueeze(diff,dim=0)  # 添加批次维度
            diff = torch.unsqueeze(diff,dim=0)  # 添加通道维度
            diff = diff.cuda()  # 移至CUDA设备
            div_probability = model_div(diff)  # 使用分裂模型计算分裂概率
            div_probability = div_probability.cpu().detach().numpy()  # 转换回NumPy数组
            # 确保div_probability是标量，如果是数组则提取第一个元素
            if hasattr(div_probability, 'shape') and div_probability.size > 1:
                div_probability = div_probability.item() if div_probability.size == 1 else div_probability.flatten()[0]

            # 获取图对的邻居分数
            # 确保l0、l1和l2是标量
            l0_scalar = l0.item() if hasattr(l0, 'item') else l0
            l1_scalar = l1.item() if hasattr(l1, 'item') else l1
            
            data_batch = graph_pair_data.__getitem__(cell_div_data.t1, cell_div_data.t2, int(l0_scalar), int(l1_scalar))  # 获取母细胞和第一个子细胞的图对数据
            nbr_score_1 = get_nbr_score(data_batch, model_pair)  # 计算第一个子细胞的邻居分数

            l2_scalar = l2.item() if hasattr(l2, 'item') else l2
            data_batch = graph_pair_data.__getitem__(cell_div_data.t1, cell_div_data.t2, int(l0_scalar), int(l2_scalar))  # 获取母细胞和第二个子细胞的图对数据
            nbr_score_2 = get_nbr_score(data_batch, model_pair)  # 计算第二个子细胞的邻居分数

            w = 0.5  # 权重系数
            # 结合体素差异和邻居分数计算最终分数
            out = w*div_probability+(1-w)*(nbr_score_1+nbr_score_2)/2  # 加权平均
            #print(out)#打印分数
            div_score.append(out)  # 添加到分数列表

        if len(div_score)==0:  # 如果没有有效的分数
            continue
        div_score = np.array(div_score)  # 转换为NumPy数组
        s = np.max(div_score)  # 获取最大分数

        if s>cell_div_th:  # 如果最大分数超过阈值
            idx = np.argmax(div_score)  # 获取最大分数的索引
            # 确保l0是标量
            l0_scalar = l0.item() if hasattr(l0, 'item') else l0
            mother.append(l0_scalar)  # 添加母细胞标签
            daughter.append(daughter_cand[idx])  # 添加子细胞对标签
            div_scores.append(s)  # 添加分数
            all_d.append(daughter_cand[idx,0])  # 添加第一个子细胞标签到所有子细胞列表
            all_d.append(daughter_cand[idx,1])  # 添加第二个子细胞标签到所有子细胞列表

    # 处理结果
    if len(mother)>0:  # 如果检测到细胞分裂
        mother = np.array(mother)  # 转换为NumPy数组
        mother = np.resize(mother,(len(mother),1))  # 调整形状
        daughter = np.array(daughter)  # 转换为NumPy数组
        div_scores = np.array(div_scores)  # 转换为NumPy数组
        div_scores = np.resize(div_scores,(len(mother),1))  # 调整形状

        # 合并所有信息
        all_div_info = np.concatenate((mother,daughter,div_scores),axis=1)  # 拼接母细胞、子细胞和分数
        print(all_div_info.shape)  # 打印形状
    else:
        all_div_info = []  # 如果没有检测到分裂，返回空列表

    print('mother',len(mother))  # 打印检测到的母细胞数量
    return all_div_info, all_d  # 返回分裂信息和所有子细胞标签


if __name__ == '__main__':
    main()  # 执行主函数