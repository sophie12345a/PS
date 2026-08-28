import os
import sys
import cv2
import torch
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

# 1. 强制环境配置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 确保指向你那个 400MB 的模型文件
MODEL_PATH = r"D:\hf_models\big-lama.pt"


class FinalLaMaFixer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if not os.path.exists(MODEL_PATH):
            messagebox.showerror("找不到文件", f"请确认文件在：{MODEL_PATH}")
            sys.exit(1)

        print(f"📊 检测到模型大小: {os.path.getsize(MODEL_PATH) / 1024 / 1024:.1f} MB")
        print(f"🧠 正在加载 AI 引擎 (适配 PyTorch 2.6+)...")

        try:
            # 尝试方式 A：JIT 格式加载
            self.model = torch.jit.load(MODEL_PATH, map_location=self.device)
            print("✅ 引擎加载成功 (Mode A)")
        except Exception:
            try:
                # 尝试方式 B：针对 PyTorch 2.6+ 的安全加载模式修复
                # 加入 weights_only=False 允许加载模型权重中的复杂对象
                self.model = torch.load(MODEL_PATH, map_location=self.device, weights_only=False)

                # 如果加载出来的是字典，提取其中的模型部分
                if isinstance(self.model, dict):
                    if 'model' in self.model:
                        self.model = self.model['model']
                    elif 'state_dict' in self.model:
                        # 这种情况通常需要结构定义，但 LaMa 多数是全模型保存
                        print("⚠️ 警告：检测到 state_dict 格式，尝试直接提取...")

                print("✅ 引擎加载成功 (Mode B)")
            except Exception as e:
                messagebox.showerror("格式错误", f"模型文件虽在，但格式无法读取。\n错误信息: {e}")
                sys.exit(1)

        # 确保模型处于推理模式
        if hasattr(self, 'model') and self.model is not None:
            try:
                self.model.eval()
                self.model.to(self.device)
            except:
                pass
        else:
            sys.exit(1)

    @torch.no_grad()
    def repair(self, img, mask):
        h_orig, w_orig = img.shape[:2]
        # 尺寸对齐为 8 的倍数
        new_h, new_w = (h_orig // 8) * 8, (w_orig // 8) * 8
        img_p = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (new_w, new_h))
        mask_p = cv2.resize(mask, (new_w, new_h))

        img_t = torch.from_numpy(img_p).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        mask_t = torch.from_numpy(mask_p).unsqueeze(0).unsqueeze(0).float().to(self.device) / 255.0

        # AI 推理执行
        output = self.model(img_t, mask_t)

        # 结果处理
        if isinstance(output, tuple): output = output[0]
        output = output.squeeze().permute(1, 2, 0).cpu().numpy()
        output = (output * 255.0).clip(0, 255).astype(np.uint8)
        output_res = cv2.resize(cv2.cvtColor(output, cv2.COLOR_RGB2BGR), (w_orig, h_orig))

        # 【画质保险】局部缝合：只修补粉色涂抹区域，周围 100% 保持原样
        mask_blur = cv2.GaussianBlur(mask, (11, 11), 0) / 255.0
        mask_blur = np.expand_dims(mask_blur, axis=2)
        return (output_res * mask_blur + img * (1 - mask_blur)).astype(np.uint8)


class WatermarkApp:
    def __init__(self, img_path):
        self.engine = FinalLaMaFixer()
        self.img = cv2.imread(img_path)
        if self.img is None:
            messagebox.showerror("错误", "无法读取图片，请检查文件名是否有中文或路径错误")
            return

        self.mask = np.zeros(self.img.shape[:2], np.uint8)
        self.img_draw = self.img.copy()
        self.drawing = False
        self.brush_size = 20

        cv2.namedWindow("Pro Precision Remover", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Pro Precision Remover", self.on_mouse)

        print("\n🚀 最终版工具已就绪！")
        print("1. 鼠标涂抹 Logo 区域")
        print("2. 按下【空格】执行 AI 修复")
        print("3. 效果满意后按【S】保存高清大图")
        print("4. 按下【Q】退出程序")

        while True:
            cv2.imshow("Pro Precision Remover", self.img_draw)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                print("⏳ 正在重绘大理石纹理...")
                self.res = self.engine.repair(self.img, self.mask)
                cv2.imshow("Result (100% Sharp)", self.res)
            elif key == ord('s') and hasattr(self, 'res'):
                path = filedialog.asksaveasfilename(defaultextension=".png", title="导出保存图片")
                if path:
                    cv2.imwrite(path, self.res)
                    print(f"💾 高清图已保存至: {path}")
                    messagebox.showinfo("成功", "图片已成功导出！")
            elif key == ord('r'):
                self.img_draw, self.mask = self.img.copy(), np.zeros(self.img.shape[:2], np.uint8)
            elif key == ord('q'):
                break
        cv2.destroyAllWindows()

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            cv2.circle(self.img_draw, (x, y), self.brush_size, (255, 0, 255), -1)
            cv2.circle(self.mask, (x, y), self.brush_size, 255, -1)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False


if __name__ == "__main__":
    root = tk.Tk();
    root.withdraw();
    root.attributes('-topmost', True)
    img_p = filedialog.askopenfilename(title="请选择要修补的高清原图")
    if img_p:
        WatermarkApp(img_p)