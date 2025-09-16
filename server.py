import os
import time
import uuid
from flask import Flask, render_template, request, jsonify, send_file
from flask_socketio import SocketIO, emit
from pedestrian_detector import PedestrianDetector

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")  # 支持WebSocket跨域

# 配置文件夹路径
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB上传限制

# 确保文件夹存在
for folder in [app.config['UPLOAD_FOLDER'], app.config['OUTPUT_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

# 初始化行人检测器
try:
    detector = PedestrianDetector()
    print("行人检测模型初始化成功")
except Exception as e:
    print(f"模型初始化失败: {str(e)}")
    detector = None

@app.route('/')
def index():
    """返回前端页面"""
    return render_template('index.html')

@app.route('/detect/image', methods=['POST'])
def detect_image():
    """处理图片检测请求"""
    if detector is None:
        return jsonify({'error': '检测模型未初始化'}), 500
    
    if 'image' not in request.files:
        return jsonify({'error': '未上传图片'}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': '未选择图片'}), 400
    
    # 生成唯一文件名并保存
    filename = f"upload_{uuid.uuid4().hex}{os.path.splitext(file.filename)[1]}"
    image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(image_path)
    
    try:
        # 执行行人检测
        person_count, img_base64, result_path = detector.detect_pedestrians_in_image(image_path)
        
        # 清理临时文件
        if os.path.exists(image_path):
            os.remove(image_path)
            
        return jsonify({
            'success': True,
            'person_count': person_count,
            'image_base64': img_base64,
            'message': f"检测完成，共发现 {person_count} 个行人。"
        })
        
    except Exception as e:
        print(f"图片处理错误: {str(e)}")
        return jsonify({'error': f'图片处理失败: {str(e)}'}), 500

@app.route('/detect/video', methods=['POST'])
def detect_video():
    """处理视频检测请求"""
    if detector is None:
        return jsonify({'error': '检测模型未初始化'}), 500
    
    if 'video' not in request.files:
        return jsonify({'error': '未上传视频'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': '未选择视频'}), 400
    
    # 生成唯一文件名并保存
    filename = f"upload_{uuid.uuid4().hex}{os.path.splitext(file.filename)[1]}"
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(video_path)
    
    try:
        # 生成输出文件路径
        output_filename = f"result_{uuid.uuid4().hex}.mp4"
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
        
        # 定义进度更新回调函数
        def update_progress(progress):
            socketio.emit('video_progress', {'progress': progress})
        
        # 执行视频检测（包含进度回调）
        result = detector.detect_pedestrians_in_video(
            video_path, 
            output_path, 
            # progress_callback=update_progress
        )
        
        if result is None:
            return jsonify({'error': '视频处理失败，请检查视频文件'}), 500
        
        # 构建返回结果
        response_data = {
            'success': True,
            'total_frames': result['total_frames'],
            'total_persons_detected': result['total_persons_detected'],
            'average_persons_per_frame': result['average_persons_per_frame'],
            'max_persons_in_single_frame': result['max_persons_in_single_frame'],
            'video_url': f"/download/{output_filename}",
            'message': f"视频处理完成，共检测到 {result['total_persons_detected']} 个行人。"
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"视频处理错误: {str(e)}")
        return jsonify({'error': f'视频处理失败: {str(e)}'}), 500
    
    finally:
        # 清理临时文件
        if os.path.exists(video_path):
            os.remove(video_path)

@app.route('/download/<path:filename>')
def download_file(filename):
    """下载处理后的文件"""
    # 从输出文件夹下载（修正为正确路径）
    file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if not os.path.exists(file_path):
        return jsonify({'error': '文件不存在'}), 404
    return send_file(file_path, as_attachment=True)

# WebSocket事件处理
@socketio.on('connect')
def handle_connect():
    """客户端连接处理"""
    print("客户端已连接")

@socketio.on('disconnect')
def handle_disconnect():
    """客户端断开处理"""
    print("客户端已断开")

if __name__ == '__main__':
    """启动服务"""
    print("行人检测服务启动中...")
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)