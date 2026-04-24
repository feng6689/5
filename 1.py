import cv2
import numpy as np

def is_rectangle(contour, epsilon_factor=0.04):
    """
    检测轮廓是否为矩形
    """
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, epsilon_factor * peri, True)
    # 矩形有4个顶点，且面积与轮廓面积比例接近
    if len(approx) == 4:
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h
        # 矩形的宽高比应该在合理范围内
        if 0.1 < aspect_ratio < 10:
            return True, approx
    return False, None

def detect_shape(contour):
    """
    检测轮廓的形状
    """
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    shape = "unidentified"
    vertices = len(approx)
    
    if vertices == 3:
        shape = "triangle"
    elif vertices == 4:
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h
        shape = "square" if 0.95 <= aspect_ratio <= 1.05 else "rectangle"
    elif vertices == 5:
        shape = "pentagon"
    else:
        shape = "circle"
    
    return shape, approx

# 读取图片
img = cv2.imread('1.jpg')
if img is None:
    print("无法读取图片1.jpg")
    exit()

print(f"图片尺寸: {img.shape}")

# 转换到HSV颜色空间
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 定义蓝色范围（更精确的蓝色范围）
# 蓝色在HSV中的范围通常是100-130
lower_blue = np.array([100, 50, 50])
upper_blue = np.array([130, 255, 255])

# 定义红色范围（红色在HSV中有两个区间）
lower_red1 = np.array([0, 50, 50])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 50, 50])
upper_red2 = np.array([180, 255, 255])

# 创建蓝色和红色的掩码
mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask_red = cv2.bitwise_or(mask_red1, mask_red2)

#  morphology操作来清理噪声
kernel = np.ones((5, 5), np.uint8)
mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)
mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)

# 寻找蓝色区域的轮廓
contours_blue, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 寻找红色区域的轮廓
contours_red, _ = cv2.findContours(mask_red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

print(f"找到 {len(contours_blue)} 个蓝色轮廓")
print(f"找到 {len(contours_red)} 个红色轮廓")

# 复制原图用于绘制矩形
img_with_rects = img.copy()

# 处理蓝色区域 - 只选择矩形
blue_rectangles = []
for contour in contours_blue:
    area = cv2.contourArea(contour)
    if area > 100:  # 过滤掉小的噪声
        shape, approx = detect_shape(contour)
        print(f"蓝色轮廓形状: {shape}, 面积: {area}")
        if shape in ["rectangle", "square"]:
            x, y, w, h = cv2.boundingRect(contour)
            # 检查是否真的是矩形（宽高比）
            aspect_ratio = float(w) / h
            if 0.2 < aspect_ratio < 5.0:  # 更严格的矩形宽高比
                blue_rectangles.append((contour, x, y, w, h, area))
                print(f"  确认是矩形，位置: ({x}, {y}), 尺寸: {w}x{h}")

# 处理红色区域 - 选择所有红色几何图形
red_shapes = []
for contour in contours_red:
    area = cv2.contourArea(contour)
    if area > 100:  # 过滤掉小的噪声
        shape, approx = detect_shape(contour)
        print(f"红色轮廓形状: {shape}, 面积: {area}")
        x, y, w, h = cv2.boundingRect(contour)
        red_shapes.append((contour, x, y, w, h, area, shape))

# 按面积排序，选择最大的
if blue_rectangles:
    # 按面积排序
    blue_rectangles.sort(key=lambda x: x[5], reverse=True)
    # 选择最大的蓝色矩形
    max_blue = blue_rectangles[0]
    contour_blue, x_blue, y_blue, w_blue, h_blue, area_blue = max_blue
    
    cv2.rectangle(img_with_rects, (x_blue, y_blue), (x_blue + w_blue, y_blue + h_blue), (0, 255, 0), 2)
    
    # 裁剪蓝色矩形区域
    blue_roi = img[y_blue:y_blue + h_blue, x_blue:x_blue + w_blue]
    cv2.imwrite('2.jpg', blue_roi)
    cv2.imwrite('2.png', blue_roi)
    print(f"\n已保存2.jpg和2.png（蓝色矩形，位置: ({x_blue}, {y_blue}), 尺寸: {w_blue}x{h_blue}")
else:
    print("\n警告: 未找到蓝色矩形！")
    # 如果没有找到矩形，尝试使用最大的蓝色区域
    if contours_blue:
        max_contour_blue = max(contours_blue, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(max_contour_blue)
        cv2.rectangle(img_with_rects, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # 裁剪蓝色区域
        blue_roi = img[y:y + h, x:x + w]
        cv2.imwrite('2.jpg', blue_roi)
        cv2.imwrite('2.png', blue_roi)
        print(f"已保存2.jpg和2.png（最大蓝色区域，位置: ({x}, {y}), 尺寸: {w}x{h}）")

# 处理红色区域
if red_shapes:
    # 按面积排序
    red_shapes.sort(key=lambda x: x[5], reverse=True)
    # 选择最大的红色几何图形
    max_red = red_shapes[0]
    contour_red, x_red, y_red, w_red, h_red, area_red, shape_red = max_red
    
    cv2.rectangle(img_with_rects, (x_red, y_red), (x_red + w_red, y_red + h_red), (0, 255, 0), 2)
    
    # 裁剪红色几何图形区域
    red_roi = img[y_red:y_red + h_red, x_red:x_red + w_red]
    cv2.imwrite('3.jpg', red_roi)
    cv2.imwrite('3.png', red_roi)
    print(f"已保存3.jpg和3.png（红色{shape_red}，位置: ({x_red}, {y_red}), 尺寸: {w_red}x{h_red}")
else:
    print("警告: 未找到红色几何图形！")
    # 如果没有找到，尝试使用最大的红色区域
    if contours_red:
        max_contour_red = max(contours_red, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(max_contour_red)
        cv2.rectangle(img_with_rects, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # 裁剪红色区域
        red_roi = img[y:y + h, x:x + w]
        cv2.imwrite('3.jpg', red_roi)
        cv2.imwrite('3.png', red_roi)
        print(f"已保存3.jpg和3.png（最大红色区域，位置: ({x}, {y}), 尺寸: {w}x{h}）")

# 保存带有矩形框的图片
cv2.imwrite('1_with_rects.jpg', img_with_rects)
print("已保存1_with_rects.jpg（带有矩形框的原图）")

# 读取2.png和3.png进行拼接
try:
    img2 = cv2.imread('2.png')
    img3 = cv2.imread('3.png')
    
    if img2 is not None and img3 is not None:
        print(f"\n2.png尺寸: {img2.shape}")
        print(f"3.png尺寸: {img3.shape}")
        
        # 调整图片大小，使它们高度相同
        target_height = 400
        # 计算缩放比例
        scale2 = target_height / img2.shape[0]
        scale3 = target_height / img3.shape[0]
        
        # 拉伸变换 - 保持宽高比
        img2_resized = cv2.resize(img2, None, fx=scale2, fy=scale2, interpolation=cv2.INTER_LINEAR)
        img3_resized = cv2.resize(img3, None, fx=scale3, fy=scale3, interpolation=cv2.INTER_LINEAR)
        
        print(f"调整后2.png尺寸: {img2_resized.shape}")
        print(f"调整后3.png尺寸: {img3_resized.shape}")
        
        # 水平拼接
        combined = np.hstack([img2_resized, img3_resized])
        
        # 保存拼接后的图片
        cv2.imwrite('4.png', combined)
        print(f"已保存4.png（拼接后的图片，尺寸: {combined.shape}）")
    else:
        print("无法读取2.png或3.png进行拼接")
except Exception as e:
    print(f"拼接图片时出错: {e}")
    import traceback
    traceback.print_exc()

print("\n处理完成！")
