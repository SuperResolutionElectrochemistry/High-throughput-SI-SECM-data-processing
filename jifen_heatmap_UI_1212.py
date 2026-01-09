# python默认顺序100后再10、11，修改阵列点的顺序，修改热图为矩形。LSV数据修改命名方式，PAC后通道前是阵列顺序，
# lsv计算时后30个点的平均值减去前30个点的平均值修改成只算后30个点的平均值
# 每个点不再减去后5000点的均值
# 积分方式修改，阵列点以三位数表示一个位，000000表示00,001001表示11
# lsv拟合改为分段函数

import customtkinter as ctk
import tkinter.filedialog as fd
import matplotlib.pyplot as plt
import numpy as np
from nptdms import TdmsFile
import os
import glob
import re
import math
from collections import Counter
import scipy.integrate
from matplotlib import rcParams
from PIL import Image
import pandas as pd
from customtkinter import CTkImage

# 中文字体设置
rcParams['font.sans-serif'] = ['Microsoft YaHei']
rcParams['axes.unicode_minus'] = False


# =========================
# 基础函数
# =========================
def cal_integral(x, y):
    """积分曲线（累计积分序列）"""
    y = y * 1e-9  # 单位转换
    return [scipy.integrate.trapz(y[:i + 1], x[:i + 1]) for i in range(len(y))]


def area_between_curve_and_x(x, y):
    """曲线与 x 轴围成面积（绝对值）"""
    x = np.array(x)
    y = np.array(y)
    y = y * 1e-9
    area = np.trapz(np.abs(y), x)
    return area


def solve_quadratic(a, b, c, y_value):
    """解 ax^2 + bx + c = y_value 的实根（只返回实根，尽量过滤负根）"""
    A = a
    B = b
    C = c - y_value

    discriminant = B ** 2 - 4 * A * C
    if discriminant < 0:
        return []
    elif discriminant == 0:
        x = -B / (2 * A)
        return [x]
    else:
        sqrt_disc = np.sqrt(discriminant)
        x1 = (-B + sqrt_disc) / (2 * A)
        x2 = (-B - sqrt_disc) / (2 * A)

        # 你原来的过滤规则保留
        if x1 > 0 and x2 < 0:
            return [x1]
        elif x1 < 0 and x2 > 0:
            return [x2]
        elif x1 > 0 and x2 > 0:
            return [x1, x2]
        else:
            return []


# =========================
# 新增：两段二次分段拟合 + 分段反解
# =========================
def fit_piecewise_quadratic(x, y, min_points=6):
    """
    自动选择断点，将 (x,y) 分成两段：
    - 左段：二次多项式拟合 y = a2 x^2 + b2 x + c2
    - 右段：直线拟合     y = a1 x + b1

    返回：
    coeffs_quad, coeffs_lin, x_break, (x_min, x_break, x_max)
    其中：
    - coeffs_quad: np.polyfit(..., deg=2) -> [a2, b2, c2]
    - coeffs_lin : np.polyfit(..., deg=1) -> [a1, b1]
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    # 按 x 排序
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    n = len(x)
    if n < 2 * min_points:
        raise ValueError(f"尺寸表数据点太少，至少需要 {2 * min_points} 个点才能分段拟合。当前: {n}")

    best = None  # (sse, idx, coeffs_quad, coeffs_lin)
    for idx in range(min_points, n - min_points + 1):
        x1, y1 = x[:idx], y[:idx]     # 左段
        x2, y2 = x[idx:], y[idx:]     # 右段

        # 左段二次
        c_quad = np.polyfit(x1, y1, deg=2)
        # 右段一次（直线）
        c_lin = np.polyfit(x2, y2, deg=1)

        y1_hat = np.polyval(c_quad, x1)
        y2_hat = np.polyval(c_lin, x2)

        sse = np.sum((y1 - y1_hat) ** 2) + np.sum((y2 - y2_hat) ** 2)
        if (best is None) or (sse < best[0]):
            best = (sse, idx, c_quad, c_lin)

    _, idx, coeffs_quad, coeffs_lin = best

    x_break = x[idx]     # 断点（右段起点）
    x_min, x_max = x[0], x[-1]
    return coeffs_quad, coeffs_lin, x_break, (x_min, x_break, x_max)



def solve_piecewise_quadratic(coeffs1, coeffs2, x_ranges, y_value):
    """
        左段二次、右段直线：
        - 先算断点 xb 处的 yb
        - 若 y_value < yb：用左段二次反解（solve_quadratic）
        - 若 y_value >= yb：用右段直线反解 x=(y-b)/a
        返回：候选解列表（通常 0 或 1 个）
        """
    _, xb, _ = x_ranges

    # 断点处 y，用左右段平均（避免不连续带来抖动）
    yb_left = np.polyval(coeffs1, xb)
    yb_right = np.polyval(coeffs2, xb)
    yb = 0.5 * (yb_left + yb_right)

    if y_value < yb:
        # 左段：二次
        roots = solve_quadratic(*coeffs1, y_value)  # coeffs_quad 有3个参数
        roots = [float(r) for r in roots if r > 0]  # 面积必须为正
        return sorted(set(roots))
    else:
        # 右段：直线 y = a*x + b
        a, b = coeffs2
        if abs(a) < 1e-15:  # 防止除0
            return []
        x_sol = (y_value - b) / a
        if x_sol > 0:
            return [float(x_sol)]
        return []


def piecewise_predict(x, coeffs1, coeffs2, x_break):
    """分段预测 y(x)（可用于检查拟合曲线）"""
    x = np.asarray(x, dtype=float)
    y = np.empty_like(x)
    mask = x <= x_break
    y[mask] = np.polyval(coeffs1, x[mask])
    y[~mask] = np.polyval(coeffs2, x[~mask])
    return y


# =========================
# 主处理逻辑（返回热图路径列表）
# =========================
def process_data(folder_path, outpath, timed, chicun_path):
    tdms_files = glob.glob(os.path.join(folder_path, "*.tdms"))

    # ===== 尺寸读取 =====
    chicun = pd.read_excel(chicun_path)
    chicun_s = np.array(chicun)[:, 0].astype(float)
    chicun_i = np.array(chicun)[:, 1].astype(float)

    # ===== 两段二次分段拟合（替代原 np.polyfit 一段二次）=====
    # min_points 可按你的尺寸表点数调整：5~10 常见
    coeffs1, coeffs2, s_break, s_ranges = fit_piecewise_quadratic(chicun_s, chicun_i, min_points=6)

    # （可选）检查拟合效果：取消注释即可
    # xs = np.linspace(np.min(chicun_s), np.max(chicun_s), 200)
    # plt.figure()
    # plt.scatter(chicun_s, chicun_i, s=10, label="data")
    # plt.plot(xs, piecewise_predict(xs, coeffs1, coeffs2, s_break), label="piecewise quad")
    # plt.axvline(s_break, linestyle="--", label=f"break={s_break:.3g}")
    # plt.legend()
    # plt.show()

    # ===== 构建LSV与面积的字典，阵列的每一个点对应一个面积 =====
    lsvfile = []
    for f in tdms_files:
        filename = os.path.basename(f)
        if "LSV" in filename:
            lsvfile.append(f)

    lsv = {}
    for f in lsvfile:
        filename = os.path.basename(f)
        if "通道1" in filename:
            # 修改提取的lsv文件对应的阵列点
            temp = filename.split('通道1')[0][3:]

            with TdmsFile.open(f) as tdms_file:
                for group in tdms_file.groups():
                    group_name = group.name

                List = []
                for channel in group.channels():
                    List.append(channel.name)

                channel_nameTime = List[0]
                channel_nameCurrent = List[1]

                channel_E = tdms_file[group_name][channel_nameTime]
                data_E = np.array(channel_E[:])

                channel_I = tdms_file[group_name][channel_nameCurrent]
                data_I = np.array(channel_I[:])

                # i_ave = np.mean(data_I[-30:]) - np.mean(data_I[:30])  # 旧逻辑
                i_ave = np.mean(data_I[-30:]) - np.mean(data_I[:30])  # 新逻辑

                # ===== 分段反解：i_ave -> s（面积/尺寸）=====
                cand = solve_piecewise_quadratic(coeffs1, coeffs2, s_ranges, i_ave)

                if len(cand) == 0:
                    lsv[temp] = ''
                else:
                    # 默认取最小正根；如有先验范围可在这里改筛选策略
                    cand_pos = [r for r in cand if r > 0]
                    lsv[temp] = cand_pos[0] if len(cand_pos) else cand[0]

    filtered_files = [f for f in tdms_files if "SI_SECM" in os.path.basename(f)]
    prefixes = sorted(set([os.path.basename(f).split("SI_SECM")[0] for f in filtered_files]))
    unique_prefixes = sorted(set(prefixes))

    image_paths = []

    for pre in unique_prefixes:
        if pre != "C1_":
            continue

        templist = [f for f in filtered_files if pre in os.path.basename(f)]
        point_ids = []
        for f in templist:
            match = os.path.basename(f).split('SECM')[-1].split('_')[0]
            if match:
                point_ids.append(match)

        point_counter = Counter(point_ids)
        first_point_id = list(point_counter.keys())[0]
        count_start_with_0 = sum(1 for key in point_counter if key.startswith('000'))
        count_dian = int(len(point_counter) / count_start_with_0)
        repeat_count = point_counter[first_point_id]

        # 生成想要的点顺序
        matrix = []
        for i in range(count_dian):
            for j in range(count_start_with_0):
                point_id = f"{i:03d}{j:03d}"  # 列行：j在前 i在后
                matrix.append(point_id)

        slices = []

        # 按照想要的顺序进行截取
        for i in range(count_dian):
            for j in range(count_start_with_0):
                point_id = f"{i:03d}{j:03d}"
                tem = "SECM" + point_id
                matching_indices = [ii for ii, s in enumerate(templist) if tem in s]
                if len(matching_indices) == 0:
                    slices.append([])
                    continue

                matching_list = templist[matching_indices[0]:matching_indices[0] + len(matching_indices)]
                if len(matching_indices) > repeat_count:
                    for r in range(len(matching_indices)):
                        if os.path.basename(matching_list[r]).split('SI_')[-1].split('_')[0] == tem:
                            first_index = matching_indices[r]
                            break
                    else:
                        first_index = matching_indices[0]
                else:
                    first_index = matching_indices[0]

                slices.append(templist[first_index:first_index + repeat_count])

        save_dir = os.path.join(outpath, os.path.basename(folder_path), pre)
        os.makedirs(save_dir, exist_ok=True)

        # 以第0个为背景，后面为测试
        if len(slices) == 0 or len(slices[0]) < 2:
            continue

        repeat_count = len(slices[0])  # 每个点的实验次数（如 5）
        empty_lists = [[] for _ in range(repeat_count - 1)]
        point_integral_table = {}

        for point_idx, group in enumerate(slices):
            if len(group) < 2:
                # 没有足够文件（至少 背景+一次测试）
                for k in range(repeat_count - 1):
                    empty_lists[k].append(np.nan)
                continue

            background_file = group[0]
            test_file_group = group[1:]

            # 读取背景数据
            with TdmsFile.open(background_file) as tdms_file:
                for g in tdms_file.groups():
                    group_name = g.name

                List = []
                for channel in g.channels():
                    List.append(channel.name)

                channel_nameTime = List[0]
                channel_nameCurrent = List[1]

                channel_Time = tdms_file[group_name][channel_nameTime]
                back_Time = np.array(channel_Time[:])

                channel_Current = tdms_file[group_name][channel_nameCurrent]
                back_Current = np.array(channel_Current[:])

            # 找背景起始点
            qishi_ind_back = 500
            for i in range(500, len(back_Current) - 2):
                dis1 = abs(back_Current[i] - back_Current[i - 1])
                dis2 = abs(back_Current[i - 1] - back_Current[i - 2])
                dis3 = abs(back_Current[i - 2] - back_Current[i - 3])
                dis4 = abs(back_Current[i - 3] - back_Current[i - 4])
                dis5 = abs(back_Current[i - 4] - back_Current[i - 5])
                dis6 = abs(back_Current[i - 5] - back_Current[i - 6])
                dis7 = abs(back_Current[i - 6] - back_Current[i - 7])
                dis8 = abs(back_Current[i - 7] - back_Current[i - 8])
                dis9 = abs(back_Current[i - 8] - back_Current[i - 9])
                dis10 = abs(back_Current[i + 1] - back_Current[i])
                mean = (dis1 + dis2 + dis3 + dis4 + dis5 + dis6 + dis7 + dis8 + dis9) / 9

                if dis10 > 50 * mean:
                    qishi_ind_back = i
                    break
                elif 6 * mean < dis10 < 50 * mean:
                    if back_Current[i + 1] > back_Current[i]:
                        dis11 = abs(back_Current[i + 1] - back_Current[i])
                        dis12 = abs(back_Current[i] - back_Current[i - 1])
                        dis13 = abs(back_Current[i - 1] - back_Current[i - 2])
                        dis14 = abs(back_Current[i - 2] - back_Current[i - 3])
                        dis15 = abs(back_Current[i - 3] - back_Current[i - 4])
                        dis16 = abs(back_Current[i - 4] - back_Current[i - 5])
                        dis17 = abs(back_Current[i - 5] - back_Current[i - 6])
                        dis18 = abs(back_Current[i - 6] - back_Current[i - 7])
                        dis19 = abs(back_Current[i - 7] - back_Current[i - 8])
                        dis20 = abs(back_Current[i + 2] - back_Current[i + 1])
                        mean2 = (dis11 + dis12 + dis13 + dis14 + dis15 + dis16 + dis17 + dis18 + dis19) / 9
                        if dis20 > 6 * mean2 and back_Current[i + 2] > back_Current[i + 1]:
                            qishi_ind_back = i
                            break

            # 处理每次测试
            for num in range(len(test_file_group)):
                test_file = test_file_group[num]

                with TdmsFile.open(test_file) as tdms_file:
                    for g in tdms_file.groups():
                        group_name = g.name

                    List = []
                    for channel in g.channels():
                        List.append(channel.name)

                    channel_nameTime = List[0]
                    channel_nameCurrent = List[1]

                    channel_Time = tdms_file[group_name][channel_nameTime]
                    data_Time = np.array(channel_Time[:])

                    channel_Current = tdms_file[group_name][channel_nameCurrent]
                    data_Current = np.array(channel_Current[:])

                # 找测试起始点
                qishi_ind_data = 500
                for i in range(500, len(data_Current) - 2):
                    dis1 = abs(data_Current[i] - data_Current[i - 1])
                    dis2 = abs(data_Current[i - 1] - data_Current[i - 2])
                    dis3 = abs(data_Current[i - 2] - data_Current[i - 3])
                    dis4 = abs(data_Current[i - 3] - data_Current[i - 4])
                    dis5 = abs(data_Current[i - 4] - data_Current[i - 5])
                    dis6 = abs(data_Current[i - 5] - data_Current[i - 6])
                    dis7 = abs(data_Current[i - 6] - data_Current[i - 7])
                    dis8 = abs(data_Current[i - 7] - data_Current[i - 8])
                    dis9 = abs(data_Current[i - 8] - data_Current[i - 9])
                    dis10 = abs(data_Current[i + 1] - data_Current[i])
                    mean = (dis1 + dis2 + dis3 + dis4 + dis5 + dis6 + dis7 + dis8 + dis9) / 9

                    if dis10 > 50 * mean and data_Current[i + 1] > data_Current[i]:
                        qishi_ind_data = i
                        break
                    elif 6 * mean < dis10 < 50 * mean:
                        if data_Current[i + 1] > data_Current[i]:
                            dis11 = abs(data_Current[i + 1] - data_Current[i])
                            dis12 = abs(data_Current[i] - data_Current[i - 1])
                            dis13 = abs(data_Current[i - 1] - data_Current[i - 2])
                            dis14 = abs(data_Current[i - 2] - data_Current[i - 3])
                            dis15 = abs(data_Current[i - 3] - data_Current[i - 4])
                            dis16 = abs(data_Current[i - 4] - data_Current[i - 5])
                            dis17 = abs(data_Current[i - 5] - data_Current[i - 6])
                            dis18 = abs(data_Current[i - 6] - data_Current[i - 7])
                            dis19 = abs(data_Current[i - 7] - data_Current[i - 8])
                            dis20 = abs(data_Current[i + 2] - data_Current[i + 1])
                            mean2 = (dis11 + dis12 + dis13 + dis14 + dis15 + dis16 + dis17 + dis18 + dis19) / 9
                            if dis20 > 6 * mean2 and data_Current[i + 2] > data_Current[i + 1]:
                                qishi_ind_data = i
                                break

                jiange = data_Time[1] - data_Time[0]
                n = int(timed / jiange)
                n1 = qishi_ind_data - 500

                back_Time_new = back_Time[n1:(n1 + n)]
                back_Current_new = back_Current[n1:(n1 + n)]
                back_Time_new = back_Time_new - back_Time_new[0]

                data_Time_new = data_Time[n1:(n1 + n)]
                data_Current_new = data_Current[n1:(n1 + n)]
                data_Time_new = data_Time_new - data_Time_new[0]

                # 计算积分（累计积分末值差）
                jifen_data = cal_integral(data_Time_new, data_Current_new)
                jifen_back = cal_integral(back_Time_new, back_Current_new)
                out = jifen_data[-1] - jifen_back[-1]

                name = os.path.basename(test_file)
                name = name.split('SECM')[-1].split('_')[0]

                # 分母保护：lsv[name] 可能是 '' 或 0
                den = lsv.get(name, '')
                if den == '' or den == 0 or (isinstance(den, float) and (np.isnan(den) or np.isinf(den))):
                    out = np.nan
                else:
                    out = out / den * (10 ** 9)

                empty_lists[num].append(out)

                if name not in point_integral_table:
                    point_integral_table[name] = []
                point_integral_table[name].append(out)

        # ===== 画热图 + 保存表格 =====
        for heat_num, heat in enumerate(empty_lists):
            heatmap = np.full((count_dian, count_start_with_0), np.nan)
            for idx, val in enumerate(heat):
                row = idx // count_start_with_0
                col = idx % count_start_with_0
                if (val is not None) and (not (isinstance(val, float) and np.isnan(val))) and val >= 0:
                    heatmap[row, col] = val

            # 保存 heatmap 到 Excel（不同组不同 sheet）
            heatmap_df = pd.DataFrame(heatmap)
            heatmap_df.index.name = "row"
            heatmap_df.columns = [f"col_{j}" for j in range(heatmap_df.shape[1])]

            heatmap_book_path = os.path.join(save_dir, f"{pre}_heatmaps.xlsx")
            sheet_name = f"第{heat_num + 1}组_heatmap"

            if os.path.exists(heatmap_book_path):
                with pd.ExcelWriter(heatmap_book_path, engine="openpyxl", mode="a",
                                    if_sheet_exists="replace") as writer:
                    heatmap_df.to_excel(writer, sheet_name=sheet_name)
            else:
                with pd.ExcelWriter(heatmap_book_path, engine="openpyxl", mode="w") as writer:
                    heatmap_df.to_excel(writer, sheet_name=sheet_name)

            print(f"已保存 heatmap 到：{heatmap_book_path}（sheet='{sheet_name}'）")

            plt.figure(figsize=(8, 6))
            cmap = plt.cm.viridis.copy()
            cmap.set_bad(color='white')
            im = plt.imshow(heatmap, cmap=cmap, interpolation='nearest')
            plt.colorbar(im, label=r'$\mathrm{C}_{\mathrm{*H}}\ (\mathrm{nC}\ \mu \mathrm{m}^{-2})$')
            plt.title(f"{pre}-第{heat_num + 1}组实验积分热图")
            plt.xlabel("列索引")
            plt.ylabel("行索引")
            save_path = os.path.join(save_dir, f"{pre}-第{heat_num + 1}组实验积分热图.png")
            plt.savefig(save_path, dpi=300)
            plt.close()
            print(f"已保存热图：{save_path}")
            image_paths.append(save_path)

            # 保存积分结果表格
            df = pd.DataFrame.from_dict(point_integral_table, orient='index')
            df.index.name = "点编号"
            df.columns = [f"第{i + 1}次积分" for i in range(df.shape[1])]
            table_save_path = os.path.join(save_dir, f"{pre}_积分结果表格.xlsx")
            df.to_excel(table_save_path)
            print(f"已保存积分表格：{table_save_path}")

    return image_paths


# =========================
# 图形界面
# =========================
class SECMApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SI-SECM 积分热图生成器")
        self.geometry("800x700")
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("blue")

        self.folder_path = ctk.StringVar()
        self.out_path = ctk.StringVar()
        self.time_input = ctk.StringVar(value="10")
        self.chicun_path = ctk.StringVar()

        # 输入区
        ctk.CTkLabel(self, text="数据文件夹路径:", anchor="w", width=120)\
            .grid(row=0, column=0, padx=10, pady=10, sticky="e")
        ctk.CTkEntry(self, textvariable=self.folder_path, width=400, justify="left")\
            .grid(row=0, column=1)
        ctk.CTkButton(self, text="浏览", command=self.browse_folder)\
            .grid(row=0, column=2)

        ctk.CTkLabel(self, text="结果保存路径:", anchor="w", width=120)\
            .grid(row=1, column=0, padx=10, pady=10, sticky="e")
        ctk.CTkEntry(self, textvariable=self.out_path, width=400, justify="left")\
            .grid(row=1, column=1)
        ctk.CTkButton(self, text="浏览", command=self.browse_output)\
            .grid(row=1, column=2)

        ctk.CTkLabel(self, text="尺寸表格路径:", anchor="w", width=120)\
            .grid(row=2, column=0, padx=10, pady=10, sticky="e")
        ctk.CTkEntry(self, textvariable=self.chicun_path, width=400, justify="left")\
            .grid(row=2, column=1)
        ctk.CTkButton(self, text="浏览", command=self.browse_chicun)\
            .grid(row=2, column=2)

        ctk.CTkLabel(self, text="滴定时间（秒）:", anchor="w", width=120)\
            .grid(row=3, column=0, padx=10, pady=10, sticky="e")
        ctk.CTkEntry(self, textvariable=self.time_input, width=100, justify="left")\
            .grid(row=3, column=1, sticky="w")

        ctk.CTkButton(self, text="开始处理并绘图", command=self.run_processing, width=200)\
            .grid(row=4, column=1, pady=20)

        self.status = ctk.CTkLabel(self, text="")
        self.status.grid(row=5, column=0, columnspan=3)

        # 图片展示区
        self.image_frame = ctk.CTkScrollableFrame(self, width=750, height=300)
        self.image_frame.grid(row=6, column=0, columnspan=3, padx=10, pady=10)
        self.image_labels = []

    def browse_folder(self):
        self.folder_path.set(fd.askdirectory())

    def browse_output(self):
        self.out_path.set(fd.askdirectory())

    def browse_chicun(self):
        path = fd.askopenfilename(filetypes=[("Excel Files", "*.xlsx")])
        self.chicun_path.set(path)

    def run_processing(self):
        folder = self.folder_path.get()
        out = self.out_path.get()
        chicun_path = self.chicun_path.get()

        try:
            timed = float(self.time_input.get())
        except:
            self.status.configure(text="❌ 滴定时间必须是数字", text_color="red")
            return

        if (not os.path.exists(folder)) or (not os.path.exists(out)) or (not os.path.exists(chicun_path)):
            self.status.configure(text="❌ 路径无效（请检查数据/输出/尺寸表格路径）", text_color="red")
            return

        try:
            self.clear_images()
            image_paths = process_data(folder, out, timed, chicun_path)
            self.display_images(image_paths)
            self.status.configure(text="✅ 处理完成！", text_color="green")
        except Exception as e:
            self.status.configure(text=f"⚠️ 错误：{e}", text_color="red")

    def clear_images(self):
        for label in self.image_labels:
            label.destroy()
        self.image_labels.clear()

    def display_images(self, image_paths):
        for path in image_paths:
            img = Image.open(path)
            img = img.resize((300, 200))
            img_ctk = CTkImage(light_image=img, size=(300, 200))
            label = ctk.CTkLabel(self.image_frame, text="", image=img_ctk)
            label.image = img_ctk
            label.pack(padx=5, pady=5)
            self.image_labels.append(label)


# 启动程序
if __name__ == "__main__":
    app = SECMApp()
    app.mainloop()
