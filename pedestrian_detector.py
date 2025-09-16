import sys
sys.path.insert(0, './ultralytics')  # 将本地ultralytics路径添加到搜索路径首位

from ultralytics import YOLO

from flask import Flask, request, jsonify, send_file, send_from_directory
import cv2
import numpy as np
import json
import os
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from datetime import datetime
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# 允许的视频格式
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'webm'}

class PedestrianDetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)
        self.class_names = ['person']  # 只检测行人
        self.colors = [(0, 255, 0)]  # 绿色边界框
        
    def detect_pedestrians_in_image(self, image_path):
        """检测图片中的行人"""
        results = self.model(image_path)
        person_count = 0
        
        # 获取检测结果
        for result in results:
            boxes = result.boxes
            person_count = len(boxes)  # 行人数量
            
            # 如果有检测结果，绘制边界框
            if person_count > 0:
                img = cv2.imread(image_path)
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cv2.rectangle(img, (x1, y1), (x2, y2), self.colors[0], 2)
                    cv2.putText(img, f'Person {int(box.cls)}', (x1, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.colors[0], 2)
                
                # 保存结果图像
                result_path = os.path.splitext(image_path)[0] + '_result.jpg'
                cv2.imwrite(result_path, img)
                
                # 转换为base64以便在网页上显示
                _, buffer = cv2.imencode('.jpg', img)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                
                return person_count, img_base64, result_path
        
        return person_count, None, None
    
    def detect_pedestrians_in_video(self, video_path, output_path=None, save_frames_data=True):
        """检测视频中的行人"""
        if not output_path:
            output_path = os.path.splitext(video_path)[0] + '_result.mp4'
        
        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return None
        
        # 获取视频的帧率和尺寸
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 创建视频写入对象，强制使用mp4v编码以确保兼容性7:58改为使用H.264编码（avc1)
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_count = 0
        total_persons = []
        frames_data = []  # 存储每帧的行人数量和边界框信息
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # 处理进度
            frame_count += 1
            progress = (frame_count / total_frames) * 100
            
            # 检测行人
            results = self.model(frame)
            boxes = results[0].boxes
            person_count = len(boxes)
            total_persons.append(person_count)
            
            # 存储当前帧的检测数据
            if save_frames_data:
                frame_boxes = []
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    frame_boxes.append({
                        'box': [x1, y1, x2, y2],
                        'confidence': float(box.conf)
                    })
                
                frames_data.append({
                    'frame_number': frame_count,
                    'person_count': person_count,
                    'boxes': frame_boxes
                })
            
            # 在帧上绘制检测结果
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), self.colors[0], 2)
                cv2.putText(frame, f'Person {int(box.cls)}', (x1, y1-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, self.colors[0], 2)
            
            # 显示进度和当前帧行人数量
            cv2.putText(frame, f'Progress: {progress:.1f}%', (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(frame, f'Persons: {person_count}', (10, 60), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # 写入输出视频
            out.write(frame)
        
        # 释放资源
        cap.release()
        out.release()
        
        # 计算统计信息
        avg_persons = sum(total_persons) / len(total_persons) if total_persons else 0
        max_persons = max(total_persons) if total_persons else 0
        
        return {
            'total_frames': total_frames,
            'processed_frames': frame_count,
            'total_persons_detected': sum(total_persons),
            'average_persons_per_frame': avg_persons,
            'max_persons_in_single_frame': max_persons,
            'persons_per_frame': total_persons,  # 每帧行人数量
            'frames_data': frames_data,  # 每帧详细数据
            'output_path': output_path
        }

# 辅助函数：检查文件扩展名
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

# API路由：图片行人检测
@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # 生成唯一文件名
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"image_{timestamp}.jpg"
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(image_path)
    
    # 创建检测器实例并检测行人
    detector = PedestrianDetector()
    person_count, img_base64, result_path = detector.detect_pedestrians_in_image(image_path)
    
    # 构建响应数据
    response_data = {
        'person_count': person_count,
        'image_base64': img_base64
    }
    
    # 清理原始文件（保留结果文件）
    os.remove(image_path)
    
    return jsonify(response_data)

# API路由：视频行人检测
@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video provided'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # 检查文件类型
    if not allowed_file(file.filename):
        return jsonify({'error': f'不支持的视频格式。支持的格式: {", ".join(ALLOWED_VIDEO_EXTENSIONS)}'}), 400
    
    # 生成唯一文件名
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"video_{timestamp}.mp4"  # 强制使用.mp4扩展名
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(video_path)
    
    # 创建检测器实例并检测行人
    detector = PedestrianDetector()
    
    # 生成输出文件名
    output_filename = f"video_{timestamp}_result.mp4"
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    
    # 处理视频
    result = detector.detect_pedestrians_in_video(video_path, output_path)
    
    if result is None:
        return jsonify({'error': '视频处理失败，请检查视频文件'}), 500
    
    # 构建响应数据，包含可访问的视频URL和详细统计信息
    response_data = {
        'total_frames': result['total_frames'],
        'processed_frames': result['processed_frames'],
        'total_persons_detected': result['total_persons_detected'],
        'average_persons_per_frame': result['average_persons_per_frame'],
        'max_persons_in_single_frame': result['max_persons_in_single_frame'],
        'persons_per_frame': result['persons_per_frame'],  # 每帧行人数量
        'video_url': f"/api/video/{output_filename}"  # 构建可访问的URL
    }
    
    # 清理原始文件（保留结果文件）
    os.remove(video_path)
    
    return jsonify(response_data)

# 路由：提供处理后的视频文件
@app.route('/api/video/<path:filename>')
def serve_video(filename):
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)

# 路由：获取每帧详细数据
@app.route('/api/video-data/<path:filename>')
def get_video_data(filename):
    # 从文件名中提取时间戳
    timestamp = filename.split('_')[1]
    
    # 构建数据文件路径
    data_file = os.path.join(app.config['OUTPUT_FOLDER'], f"video_{timestamp}_data.json")
    
    # 检查数据文件是否存在
    if os.path.exists(data_file):
        with open(data_file, 'r') as f:
            return jsonify(json.load(f))
    else:
        return jsonify({'error': '数据文件不存在'}), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)