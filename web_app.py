"""
加密货币强化学习交易系统 - Web界面
使用Flask + SocketIO实现实时训练监控
"""

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import os
import threading
import numpy as np
from trading_env import CryptoTradingEnv
from agent import DQNAgent

app = Flask(__name__)
app.config['SECRET_KEY'] = 'crypto_trading_secret'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# 全局变量
training_thread = None
agent = None
env = None
is_training = False
training_config = {}


class WebTrainingThread(threading.Thread):
    """Web训练线程"""
    
    def __init__(self, agent, env, num_episodes, socketio):
        super().__init__()
        self.agent = agent
        self.env = env
        self.num_episodes = num_episodes
        self.socketio = socketio
        self.is_running = True
        self.daemon = True
    
    def run(self):
        """运行训练"""
        for episode in range(self.num_episodes):
            if not self.is_running:
                break
            
            # 发送episode开始信号
            self.socketio.emit('episode_start', {'episode': episode + 1})
            
            # 重置环境
            state = self.env.reset()
            done = False
            step_count = 0
            total_reward = 0
            
            # 训练一个episode
            while not done:
                if not self.is_running:
                    break
                
                # 选择动作
                action = self.agent.select_action(state, training=True)
                
                # 执行动作
                next_state, reward, done, info = self.env.step(action)
                
                # 存储经验
                self.agent.store_transition(state, action, reward, next_state, done)
                
                # 更新网络
                loss = self.agent.update()
                
                # 发送步骤数据
                step_data = {
                    'step': step_count,
                    'episode': episode + 1,
                    'action': action,
                    'action_name': ['HOLD', 'BUY', 'SELL'][action],
                    'reward': reward,
                    'price': float(info['price']),
                    'balance': float(info['balance']),
                    'position': float(info['position']),
                    'total_value': float(info['total_value']),
                    'profit': float(info['profit'] * 100),
                    'loss': float(loss) if loss is not None else 0.0,
                    'done': done,
                    'executed': info.get('executed', False),
                    'trade_type': info.get('trade', 'HOLD'),
                    'total_trades': info.get('total_trades', 0),
                    'epsilon': float(self.agent.epsilon)
                }
                self.socketio.emit('step_update', step_data)
                
                state = next_state
                total_reward += reward
                step_count += 1
            
            # 获取episode统计
            stats = self.env.get_stats()
            
            # episode结束时衰减epsilon
            self.agent.episodes += 1
            self.agent.epsilon = max(self.agent.epsilon_end, 
                                    self.agent.epsilon * self.agent.epsilon_decay)
            
            # 发送episode结束信号
            episode_data = {
                'episode': episode + 1,
                'total_reward': float(total_reward),
                'total_value': float(stats['total_value']),
                'profit_rate': float(stats['profit_rate'] * 100),
                'total_trades': stats['total_trades'],
                'epsilon': float(self.agent.epsilon),
                'steps': step_count
            }
            self.socketio.emit('episode_end', episode_data)
        
        # 训练完成
        self.socketio.emit('training_finished', {
            'message': '训练完成！',
            'total_episodes': self.num_episodes
        })
    
    def stop(self):
        """停止训练"""
        self.is_running = False


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/api/initialize', methods=['POST'])
def initialize():
    """初始化环境"""
    global agent, env, training_config
    
    try:
        data = request.json
        csv_path = data.get('csv_path')
        initial_balance = float(data.get('initial_balance', 10000))
        window_size = int(data.get('window_size', 200))
        episode_length = int(data.get('episode_length', 1000))
        learning_rate = float(data.get('learning_rate', 0.0001))
        gamma = float(data.get('gamma', 0.99998))
        epsilon_start = float(data.get('epsilon_start', 1.0))
        epsilon_end = float(data.get('epsilon_end', 0.1))
        epsilon_decay = float(data.get('epsilon_decay', 0.98))
        batch_size = int(data.get('batch_size', 64))
        
        # 检查文件
        if not os.path.exists(csv_path):
            return jsonify({'success': False, 'message': '数据文件不存在！'})
        
        # 创建环境
        env = CryptoTradingEnv(
            csv_path=csv_path,
            initial_balance=initial_balance,
            window_size=window_size,
            episode_length=episode_length
        )
        
        # 创建代理
        agent = DQNAgent(
            state_dim=env.state_dim,
            action_dim=3,
            learning_rate=learning_rate,
            gamma=gamma,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            batch_size=batch_size,
            use_dueling=True,
            use_prioritized=True
        )
        
        # 保存配置
        training_config = {
            'csv_path': csv_path,
            'data_length': len(env.df),
            'window_size': window_size,
            'episode_length': episode_length,
            'state_dim': env.state_dim,
            'device': str(agent.device).upper(),
            'gamma': gamma,
            'epsilon_start': epsilon_start,
            'epsilon_end': epsilon_end,
            'epsilon_decay': epsilon_decay
        }
        
        return jsonify({
            'success': True,
            'message': '环境初始化成功！',
            'config': training_config
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'初始化失败：{str(e)}'})


@app.route('/api/start_training', methods=['POST'])
def start_training():
    """开始训练"""
    global training_thread, agent, env, is_training
    
    if agent is None or env is None:
        return jsonify({'success': False, 'message': '请先初始化环境！'})
    
    if is_training:
        return jsonify({'success': False, 'message': '训练已在进行中！'})
    
    try:
        data = request.json
        num_episodes = int(data.get('num_episodes', 1000))
        
        # 创建训练线程
        training_thread = WebTrainingThread(agent, env, num_episodes, socketio)
        training_thread.start()
        is_training = True
        
        return jsonify({
            'success': True,
            'message': f'开始训练 {num_episodes} 个回合...'
        })
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'启动训练失败：{str(e)}'})


@app.route('/api/stop_training', methods=['POST'])
def stop_training():
    """停止训练"""
    global training_thread, is_training
    
    if training_thread and is_training:
        training_thread.stop()
        is_training = False
        return jsonify({'success': True, 'message': '训练已停止'})
    
    return jsonify({'success': False, 'message': '没有正在进行的训练'})


@app.route('/api/save_model', methods=['POST'])
def save_model():
    """保存模型"""
    global agent
    
    if agent is None:
        return jsonify({'success': False, 'message': '没有可保存的模型！'})
    
    try:
        data = request.json
        file_path = data.get('file_path', 'model_web.pth')
        agent.save(file_path)
        return jsonify({'success': True, 'message': f'模型已保存到：{file_path}'})
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'保存失败：{str(e)}'})


@app.route('/api/load_model', methods=['POST'])
def load_model():
    """加载模型"""
    global agent
    
    if agent is None:
        return jsonify({'success': False, 'message': '请先初始化环境！'})
    
    try:
        data = request.json
        file_path = data.get('file_path')
        
        if not os.path.exists(file_path):
            return jsonify({'success': False, 'message': '模型文件不存在！'})
        
        agent.load(file_path)
        return jsonify({'success': True, 'message': f'模型已加载：{file_path}'})
    
    except Exception as e:
        return jsonify({'success': False, 'message': f'加载失败：{str(e)}'})


@app.route('/api/list_csv_files', methods=['GET'])
def list_csv_files():
    """列出当前目录的CSV文件"""
    try:
        csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
        return jsonify({'success': True, 'files': csv_files})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@socketio.on('connect')
def handle_connect():
    """客户端连接"""
    print('客户端已连接')
    emit('connected', {'message': '已连接到服务器'})


@socketio.on('disconnect')
def handle_disconnect():
    """客户端断开"""
    print('客户端已断开')


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 加密货币强化学习交易系统 - Web界面")
    print("=" * 60)
    print("📡 服务器启动中...")
    print("🌐 访问地址: http://localhost:5000")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
