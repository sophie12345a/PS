import os
import cv2
from basicsr.archs.rrdbnet_arch import RRDBNet
from basicsr.utils.download_util import load_file_from_url
from basicsr.utils import ImgSuperResolution
import torch


def enhance_image_clarity(input_path, output_path, scale=2):
    """
    使用 Real-ESRGAN 进行清晰度增强和超分辨率。

    :param input_path: 输入图片路径 (如去水印后的模糊图)
    :param output_path: 输出图片路径
    :param scale: 放大倍数 (1, 2, 4)
    """
    print(f"🚀 正在对图像进行超分辨率增强: {input_path} ...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 初始化 RRDBNet 架构
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=scale)

    # 2. 下载或加载预训练模型权重 (RealESRGAN_x2plus.pth)
    model_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"
    model_path = load_file_from_url(url=model_url,
                                    model_dir=os.path.join(os.path.expanduser("~"), ".cache", "real-esrgan"),
                                    progress=True, device=device)

    loadnet = torch.load(model_path)
    if 'params_ema' in loadnet:
        keyname = 'params_ema'
    else:
        keyname = 'params'
    model.load_state_dict(loadnet[keyname], strict=True)
    model.eval()
    model = model.to(device)

    # 3. 创建超分辨率工具
    print("🧠 正在使用 Real-ESRGAN 脑补细节，请稍候...")
    upsampler = ImgSuperResolution(model=model, scale=scale, is_half=True if device == "cuda" else False, tile=None)

    # 4. 读取并处理图像
    img = cv2.imread(input_path)
    with torch.no_grad():
        output = upsampler.enhance(img)

    # 5. 保存结果
    cv2.imwrite(output_path, output)
    print(f"✅ 清晰度增强完成！保存至: {output_path}")


if __name__ == "__main__":
    # --- 配置区域 ---
    # 替换为你去水印保存后的模糊图片
    INPUT_BLURRED_IMG = r"C:\Users\Administrator\Desktop\Gemini_Generated_Image_wcb360wcb360wcb3.png"
    # 替换为输出的清晰图片
    OUTPUT_CLEAR_IMG = r"C:\Users\Administrator\Desktop\Enhanced_Clarity_Image.png"

    # 注意：INPUT_BLURRED_IMG 和 OUTPUT_CLEAR_IMG 最好不要是同一个文件。

    if os.path.exists(INPUT_BLURRED_IMG):
        enhance_image_clarity(INPUT_BLURRED_IMG, OUTPUT_CLEAR_IMG, scale=2)
    else:
        print(f"❌ 没找到输入图片，请检查路径: {INPUT_BLURRED_IMG}")