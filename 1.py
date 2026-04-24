import cv2
import numpy as np

# 读取图片
img = cv2.imread('1.jpg')
if img is None:
    print("无法读取图片1.jpg")
    exit()

# 转换到HSV颜色空间
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 定义蓝色范围
lower_blue = np.array([100, 43, 46])
upper_blue = np.array([124, 255, 255])

# 定义红色范围（红色在HSV中有两个区间）
lower_red1 = np.array([0, 43, 46])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([156, 43, 46])
upper_red2 = np.array([180, 255, 255])

# 创建蓝色和红色的掩码
mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)

# 寻找蓝色区域的轮廓
contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 寻找红色区域的轮廓
contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 复制原图用于绘制矩形
img_with_rects = img.copy()

# 处理蓝色区域
if contours_blue:
    # 找到最大的蓝色轮廓
    max_contour_blue = max(contours_blue, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour_blue)
    cv2.rectangle(img_with_rects, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # 裁剪蓝色区域
    blue_roi = img[y:y + h, x:x + w]
    cv2.imwrite('2.jpg', blue_roi)
    cv2.imwrite('2.png', blue_roi)
    print("已保存2.jpg和2.png")

# 处理红色区域
if contours_red:
    # 找到最大的红色轮廓
    max_contour_red = max(contours_red, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(max_contour_red)
    cv2.rectangle(img_with_rects, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # 裁剪红色区域
    red_roi = img[y:y + h, x:x + w]
    cv2.imwrite('3.jpg', red_roi)
    cv2.imwrite('3.png', red_roi)
    print("已保存3.jpg和3.png")

# 保存带有矩形框的图片
cv2.imwrite('1_with_rects.jpg', img_with_rects)
print("已保存1_with_rects.jpg（带有矩形框的原图）")

# 读取2.png和3.png进行拼接
try:
    img2 = cv2.imread('2.png')
    img3 = cv2.imread('3.png')
    
    if img2 is not None and img3 is not None:
        # 调整图片大小，使它们高度相同
        target_height = 300
        # 计算缩放比例
        scale2 = target_height / img2.shape[0]
        scale3 = target_height / img3.shape[0]
        
        # 拉伸变换
        img2_resized = cv2.resize(img2, None, fx=scale2, fy=scale2, interpolation=cv2.INTER_LINEAR)
        img3_resized = cv2.resize(img3, None, fx=scale3, fy=scale3, interpolation=cv2.INTER_LINEAR)
        
        # 水平拼接
        combined = np.hstack([img2_resized, img3_resized])
        
        # 保存拼接后的图片
        cv2.imwrite('4.png', combined)
        print("已保存4.png（拼接后的图片）")
    else:
        print("无法读取2.png或3.png进行拼接")
except Exception as e:
    print(f"拼接图片时出错: {e}")

print("处理完成！")
