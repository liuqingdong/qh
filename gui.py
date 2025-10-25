import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QLineEdit,
                             QTextEdit, QGroupBox, QGridLayout, QProgressBar,
                             QFileDialog, QTabWidget, QSpinBox, QDoubleSpinBox)
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QFont
import pyqtgraph as pg
import numpy as np

from trading_env import CryptoTradingEnv
from agent import DQNAgent


class TrainingThread(QThread):
    """训练线程 - 每个时间步都发送信号"""
    step_signal = pyqtSignal(dict)  # 每个时间步的信号
    episode_start_signal = pyqtSignal(int)  # episode开始信号
    episode_end_signal = pyqtSignal(int, dict)  # episode结束信号
    finished_signal = pyqtSignal()
    log_signal = pyqtSignal(str)

    def __init__(self, agent, env, num_episodes):
        super().__init__()
        self.agent = agent
        self.env = env
        self.num_episodes = num_episodes
        self.is_running = True

    def run(self):
        """运行训练"""
        for episode in range(self.num_episodes):
            if not self.is_running:
                break

            # 发送episode开始信号
            self.episode_start_signal.emit(episode + 1)

            # 重置环境
            state = self.env.reset()
            done = False
            step_count = 0
            total_reward = 0

            # 训练一个episode，每步都发送信号
            while not done:
                # 选择动作
                action = self.agent.select_action(state, training=True)

                # 执行动作
                next_state, reward, done, info = self.env.step(action)

                # 存储经验
                self.agent.store_transition(state, action, reward, next_state, done)

                # 更新网络
                loss = self.agent.update()

                # 发送步骤信号
                step_data = {
                    'step': step_count,
                    'episode': episode + 1,
                    'action': action,
                    'action_name': ['HOLD', 'BUY', 'SELL'][action],
                    'reward': reward,
                    'price': info['price'],
                    'balance': info['balance'],
                    'position': info['position'],
                    'total_value': info['total_value'],
                    'profit': info['profit'] * 100,
                    'loss': loss,
                    'done': done,
                    'executed': info.get('executed', False),  # 交易是否实际执行
                    'trade_type': info.get('trade', 'HOLD'),   # 交易类型
                    'total_trades': info.get('total_trades', 0),  # 累计交易次数
                    'epsilon': self.agent.epsilon  # 当前探索率
                }
                self.step_signal.emit(step_data)

                state = next_state
                total_reward += reward
                step_count += 1

            # 获取episode统计
            stats = self.env.get_stats()

            # episode结束时衰减epsilon
            self.agent.episodes += 1
            self.agent.epsilon = max(self.agent.epsilon_end, self.agent.epsilon * self.agent.epsilon_decay)

            # 发送episode结束信号
            episode_data = {
                'episode': episode + 1,
                'total_reward': total_reward,
                'total_value': stats['total_value'],
                'profit_rate': stats['profit_rate'] * 100,
                'total_trades': stats['total_trades'],
                'epsilon': self.agent.epsilon,
                'steps': step_count,
                'trade_history': stats['trade_history']
            }
            self.episode_end_signal.emit(episode + 1, episode_data)

            # 日志
            log_msg = (f"Episode {episode + 1}/{self.num_episodes} | "
                      f"Steps: {step_count} | "
                      f"Reward: {total_reward:.2f} | "
                      f"Profit: {stats['profit_rate']*100:.2f}% | "
                      f"Trades: {stats['total_trades']} | "
                      f"ε: {self.agent.epsilon:.3f}")
            self.log_signal.emit(log_msg)

        self.finished_signal.emit()

    def stop(self):
        """停止训练"""
        self.is_running = False


class MainWindow(QMainWindow):
    """主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("加密货币强化学习交易系统 - 实时步进可视化")
        self.setGeometry(50, 50, 1800, 1000)

        # 设置样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 6px;
                margin-top: 6px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
            QLabel {
                color: #333333;
            }
        """)

        # 初始化变量
        self.agent = None
        self.env = None
        self.training_thread = None

        # Episode级别数据
        self.episode_data = {
            'rewards': [],
            'profits': [],
            'values': [],
            'trades': []
        }

        # Step级别数据（当前episode）
        self.current_episode_steps = []
        self.current_episode_prices = []
        self.current_episode_values = []
        self.current_episode_trades = []
        self.current_episode_rewards = []  # 奖励曲线
        self.current_episode_trade_counts = []  # 累计交易次数
        self.current_episode_losses = []  # 训练损失

        # 图表更新节流
        self.update_counter = 0
        self.update_interval = 10  # 每10步更新一次图表

        # 图表引用（避免重复创建）
        self.price_curve = None
        self.value_curve = None
        self.reward_curve = None
        self.trade_count_curve = None
        self.loss_curve = None
        self.buy_scatter = None
        self.sell_scatter = None

        # 创建UI
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 标题
        title_label = QLabel("🚀 加密货币强化学习交易系统 - 实时步进可视化")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #2196F3; padding: 10px;")
        main_layout.addWidget(title_label)

        # 创建标签页
        tab_widget = QTabWidget()
        main_layout.addWidget(tab_widget)

        # 标签页1：训练控制
        train_tab = QWidget()
        train_layout = QVBoxLayout(train_tab)
        self.create_control_panel(train_layout)
        self.create_stats_panel(train_layout)
        tab_widget.addTab(train_tab, "🎯 训练控制")

        # 标签页2：实时交易可视化（K线+信号）
        trade_tab = QWidget()
        trade_layout = QVBoxLayout(trade_tab)
        self.create_trading_chart_panel(trade_layout)
        tab_widget.addTab(trade_tab, "📈 实时交易")

        # 标签页3：Episode汇总图表
        summary_tab = QWidget()
        summary_layout = QVBoxLayout(summary_tab)
        self.create_summary_chart_panel(summary_layout)
        tab_widget.addTab(summary_tab, "📊 Episode汇总")

        # 标签页4：训练日志
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        self.create_log_panel(log_layout)
        tab_widget.addTab(log_tab, "📝 训练日志")

    def create_control_panel(self, parent_layout):
        """创建控制面板"""
        group_box = QGroupBox("训练控制面板")
        layout = QGridLayout()

        # 数据文件
        layout.addWidget(QLabel("数据文件:"), 0, 0)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setText(r"C:\Users\Administrator\Desktop\qh\RAYSOLUSDT_30000_202507071958-202507281557.csv")
        layout.addWidget(self.file_path_edit, 0, 1, 1, 2)

        browse_btn = QPushButton("📁 浏览")
        browse_btn.clicked.connect(self.browse_file)
        layout.addWidget(browse_btn, 0, 3)

        # 训练回合数
        layout.addWidget(QLabel("训练回合数:"), 1, 0)
        self.episodes_spinbox = QSpinBox()
        self.episodes_spinbox.setRange(1, 100000)
        self.episodes_spinbox.setValue(10000)  # 默认10000回合
        layout.addWidget(self.episodes_spinbox, 1, 1)

        # 学习率
        layout.addWidget(QLabel("学习率:"), 1, 2)
        self.lr_spinbox = QDoubleSpinBox()
        self.lr_spinbox.setDecimals(5)
        self.lr_spinbox.setRange(0.00001, 0.01)
        self.lr_spinbox.setValue(0.0001)
        self.lr_spinbox.setSingleStep(0.00001)
        layout.addWidget(self.lr_spinbox, 1, 3)

        # 初始资金
        layout.addWidget(QLabel("初始资金:"), 2, 0)
        self.balance_spinbox = QSpinBox()
        self.balance_spinbox.setRange(1000, 1000000)
        self.balance_spinbox.setValue(10000)
        layout.addWidget(self.balance_spinbox, 2, 1)

        # 时间窗口
        layout.addWidget(QLabel("时间窗口(步):"), 2, 2)
        self.window_size_spinbox = QSpinBox()
        self.window_size_spinbox.setRange(10, 1000)
        self.window_size_spinbox.setValue(200)
        self.window_size_spinbox.setToolTip("观察历史K线的窗口大小，200步=4天，配合长期gamma建议100-500")
        layout.addWidget(self.window_size_spinbox, 2, 3)

        # Episode长度
        layout.addWidget(QLabel("Episode长度(步):"), 3, 0)
        self.episode_length_spinbox = QSpinBox()
        self.episode_length_spinbox.setRange(100, 30000)
        self.episode_length_spinbox.setValue(1000)
        self.episode_length_spinbox.setToolTip("每个episode走多少步K线数据，建议500-2000")
        layout.addWidget(self.episode_length_spinbox, 3, 1)

        # 批次大小
        layout.addWidget(QLabel("批次大小:"), 3, 2)
        self.batch_spinbox = QSpinBox()
        self.batch_spinbox.setRange(16, 512)
        self.batch_spinbox.setValue(64)
        layout.addWidget(self.batch_spinbox, 3, 3)

        # Gamma折扣因子
        layout.addWidget(QLabel("Gamma(折扣因子):"), 4, 0)
        self.gamma_spinbox = QDoubleSpinBox()
        self.gamma_spinbox.setDecimals(5)
        self.gamma_spinbox.setRange(0.9, 0.99999)
        self.gamma_spinbox.setValue(0.99998)
        self.gamma_spinbox.setSingleStep(0.00001)
        self.gamma_spinbox.setToolTip("折扣因子：0.99=重视短期，0.998=重视中期，0.99998=极重视长期")
        layout.addWidget(self.gamma_spinbox, 4, 1)

        # 图表更新间隔
        layout.addWidget(QLabel("图表更新间隔(步):"), 4, 2)
        self.update_interval_spinbox = QSpinBox()
        self.update_interval_spinbox.setRange(1, 100)
        self.update_interval_spinbox.setValue(10)
        self.update_interval_spinbox.setToolTip("每N步更新一次图表，值越小越实时但可能卡顿")
        self.update_interval_spinbox.valueChanged.connect(self.on_update_interval_changed)
        layout.addWidget(self.update_interval_spinbox, 4, 3)

        # Epsilon探索率参数
        layout.addWidget(QLabel("Epsilon起始值:"), 5, 0)
        self.epsilon_start_spinbox = QDoubleSpinBox()
        self.epsilon_start_spinbox.setDecimals(2)
        self.epsilon_start_spinbox.setRange(0.0, 1.0)
        self.epsilon_start_spinbox.setValue(1.0)
        self.epsilon_start_spinbox.setSingleStep(0.05)
        self.epsilon_start_spinbox.setToolTip("初始探索率，1.0=完全随机探索")
        layout.addWidget(self.epsilon_start_spinbox, 5, 1)

        layout.addWidget(QLabel("Epsilon最小值:"), 5, 2)
        self.epsilon_end_spinbox = QDoubleSpinBox()
        self.epsilon_end_spinbox.setDecimals(2)
        self.epsilon_end_spinbox.setRange(0.01, 0.5)
        self.epsilon_end_spinbox.setValue(0.1)
        self.epsilon_end_spinbox.setSingleStep(0.05)
        self.epsilon_end_spinbox.setToolTip("最终探索率，0.1=保留10%随机性，0.5=保留50%随机性（慎用）")
        layout.addWidget(self.epsilon_end_spinbox, 5, 3)

        layout.addWidget(QLabel("Epsilon衰减率:"), 6, 0)
        self.epsilon_decay_spinbox = QDoubleSpinBox()
        self.epsilon_decay_spinbox.setDecimals(4)
        self.epsilon_decay_spinbox.setRange(0.90, 0.9999)
        self.epsilon_decay_spinbox.setValue(0.98)
        self.epsilon_decay_spinbox.setSingleStep(0.01)
        self.epsilon_decay_spinbox.setToolTip("探索率衰减速度（每episode衰减），0.98=70个episode后约0.24，100个episode后约0.13")
        layout.addWidget(self.epsilon_decay_spinbox, 6, 1)

        # 按钮
        button_layout = QHBoxLayout()

        self.init_btn = QPushButton("⚙️ 初始化环境")
        self.init_btn.clicked.connect(self.initialize_env)
        button_layout.addWidget(self.init_btn)

        self.train_btn = QPushButton("▶️ 开始训练")
        self.train_btn.clicked.connect(self.start_training)
        self.train_btn.setEnabled(False)
        button_layout.addWidget(self.train_btn)

        self.stop_btn = QPushButton("⏸️ 停止训练")
        self.stop_btn.clicked.connect(self.stop_training)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("QPushButton { background-color: #f44336; }")
        button_layout.addWidget(self.stop_btn)

        self.save_btn = QPushButton("💾 保存模型")
        self.save_btn.clicked.connect(self.save_model)
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet("QPushButton { background-color: #2196F3; }")
        button_layout.addWidget(self.save_btn)

        self.load_btn = QPushButton("📂 加载模型")
        self.load_btn.clicked.connect(self.load_model)
        self.load_btn.setStyleSheet("QPushButton { background-color: #FF9800; }")
        button_layout.addWidget(self.load_btn)

        layout.addLayout(button_layout, 7, 0, 1, 4)

        # 进度条
        layout.addWidget(QLabel("Episode进度:"), 8, 0)
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #cccccc;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
            }
        """)
        layout.addWidget(self.progress_bar, 8, 1, 1, 3)

        group_box.setLayout(layout)
        parent_layout.addWidget(group_box)

    def on_update_interval_changed(self, value):
        """更新图表更新间隔"""
        self.update_interval = value
        self.log(f"图表更新间隔已设置为：每 {value} 步更新一次")

    def create_stats_panel(self, parent_layout):
        """创建统计面板"""
        group_box = QGroupBox("实时训练统计")
        layout = QGridLayout()

        label_style = """
            QLabel {
                background-color: white;
                padding: 8px;
                border-radius: 4px;
                border: 1px solid #e0e0e0;
            }
        """

        # 统计标签
        self.episode_label = QLabel("当前Episode: 0")
        self.episode_label.setStyleSheet(label_style)
        layout.addWidget(self.episode_label, 0, 0)

        self.step_label = QLabel("当前Step: 0")
        self.step_label.setStyleSheet(label_style)
        layout.addWidget(self.step_label, 0, 1)

        self.action_label = QLabel("当前动作: HOLD")
        self.action_label.setStyleSheet(label_style)
        layout.addWidget(self.action_label, 0, 2)

        self.price_label = QLabel("当前价格: 0.00")
        self.price_label.setStyleSheet(label_style)
        layout.addWidget(self.price_label, 1, 0)

        self.value_label = QLabel("账户价值: 0.00")
        self.value_label.setStyleSheet(label_style)
        layout.addWidget(self.value_label, 1, 1)

        self.profit_label = QLabel("利润率: 0.00%")
        self.profit_label.setStyleSheet(label_style)
        layout.addWidget(self.profit_label, 1, 2)

        self.epsilon_label = QLabel("探索率: 1.000")
        self.epsilon_label.setStyleSheet(label_style)
        layout.addWidget(self.epsilon_label, 2, 0)

        self.best_profit_label = QLabel("最佳利润: 0.00%")
        self.best_profit_label.setStyleSheet(label_style + "QLabel { background-color: #C8E6C9; font-weight: bold; }")
        layout.addWidget(self.best_profit_label, 2, 1)

        self.device_label = QLabel("计算设备: CPU")
        self.device_label.setStyleSheet(label_style)
        layout.addWidget(self.device_label, 2, 2)

        group_box.setLayout(layout)
        parent_layout.addWidget(group_box)

    def create_trading_chart_panel(self, parent_layout):
        """创建实时交易图表面板"""
        # 价格和交易信号图
        price_label = QLabel("📈 实时价格 & 交易信号（当前Episode）")
        price_label.setStyleSheet("font-weight: bold; font-size: 12pt; color: #1976D2; padding: 5px;")
        parent_layout.addWidget(price_label)

        self.price_plot = pg.PlotWidget()
        self.price_plot.setBackground('w')
        self.price_plot.setLabel('left', '价格', color='k')
        self.price_plot.setLabel('bottom', 'Step', color='k')
        self.price_plot.showGrid(x=True, y=True, alpha=0.3)
        self.price_plot.addLegend()
        parent_layout.addWidget(self.price_plot)

        # 账户价值图
        value_label = QLabel("💵 账户价值变化（当前Episode）")
        value_label.setStyleSheet("font-weight: bold; font-size: 12pt; color: #388E3C; padding: 5px;")
        parent_layout.addWidget(value_label)

        self.value_plot = pg.PlotWidget()
        self.value_plot.setBackground('w')
        self.value_plot.setLabel('left', '账户价值', color='k')
        self.value_plot.setLabel('bottom', 'Step', color='k')
        self.value_plot.showGrid(x=True, y=True, alpha=0.3)
        self.value_plot.addLegend()
        parent_layout.addWidget(self.value_plot)

        # 奖励曲线图
        reward_label = QLabel("🎯 即时奖励/惩罚曲线（当前Episode）")
        reward_label.setStyleSheet("font-weight: bold; font-size: 12pt; color: #F57C00; padding: 5px;")
        parent_layout.addWidget(reward_label)

        self.reward_plot = pg.PlotWidget()
        self.reward_plot.setBackground('w')
        self.reward_plot.setLabel('left', '奖励值', color='k')
        self.reward_plot.setLabel('bottom', 'Step', color='k')
        self.reward_plot.showGrid(x=True, y=True, alpha=0.3)
        self.reward_plot.addLegend()
        parent_layout.addWidget(self.reward_plot)

        # 交易次数曲线图
        trade_count_label = QLabel("📊 累计交易次数（当前Episode）")
        trade_count_label.setStyleSheet("font-weight: bold; font-size: 12pt; color: #9C27B0; padding: 5px;")
        parent_layout.addWidget(trade_count_label)

        self.trade_count_plot = pg.PlotWidget()
        self.trade_count_plot.setBackground('w')
        self.trade_count_plot.setLabel('left', '交易次数', color='k')
        self.trade_count_plot.setLabel('bottom', 'Step', color='k')
        self.trade_count_plot.showGrid(x=True, y=True, alpha=0.3)
        self.trade_count_plot.addLegend()
        parent_layout.addWidget(self.trade_count_plot)

        # Loss损失曲线图
        loss_label = QLabel("📉 训练损失曲线（当前Episode）")
        loss_label.setStyleSheet("font-weight: bold; font-size: 12pt; color: #D32F2F; padding: 5px;")
        parent_layout.addWidget(loss_label)

        self.loss_plot = pg.PlotWidget()
        self.loss_plot.setBackground('w')
        self.loss_plot.setLabel('left', 'Loss', color='k')
        self.loss_plot.setLabel('bottom', 'Step', color='k')
        self.loss_plot.showGrid(x=True, y=True, alpha=0.3)
        self.loss_plot.addLegend()
        parent_layout.addWidget(self.loss_plot)

    def create_summary_chart_panel(self, parent_layout):
        """创建Episode汇总图表面板"""
        chart_layout = QGridLayout()

        # Episode奖励图
        self.episode_reward_plot = pg.PlotWidget()
        self.episode_reward_plot.setBackground('w')
        self.episode_reward_plot.setTitle('Episode总奖励', color='k', size='12pt')
        self.episode_reward_plot.setLabel('left', 'Reward', color='k')
        self.episode_reward_plot.setLabel('bottom', 'Episode', color='k')
        self.episode_reward_plot.showGrid(x=True, y=True, alpha=0.3)
        chart_layout.addWidget(self.episode_reward_plot, 0, 0)

        # Episode利润图
        self.episode_profit_plot = pg.PlotWidget()
        self.episode_profit_plot.setBackground('w')
        self.episode_profit_plot.setTitle('Episode利润率', color='k', size='12pt')
        self.episode_profit_plot.setLabel('left', 'Profit (%)', color='k')
        self.episode_profit_plot.setLabel('bottom', 'Episode', color='k')
        self.episode_profit_plot.showGrid(x=True, y=True, alpha=0.3)
        chart_layout.addWidget(self.episode_profit_plot, 0, 1)

        parent_layout.addLayout(chart_layout)

    def create_log_panel(self, parent_layout):
        """创建日志面板"""
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setStyleSheet("""
            QTextEdit {
                background-color: #263238;
                color: #00FF00;
                font-family: 'Consolas', 'Courier New', monospace;
                font-size: 10pt;
                border-radius: 4px;
            }
        """)
        parent_layout.addWidget(self.log_text)

    def browse_file(self):
        """浏览文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择数据文件", "", "CSV Files (*.csv)"
        )
        if file_path:
            self.file_path_edit.setText(file_path)

    def initialize_env(self):
        """初始化环境"""
        try:
            csv_path = self.file_path_edit.text()
            if not os.path.exists(csv_path):
                self.log("❌ 错误：数据文件不存在！")
                return

            self.log("🔄 正在初始化环境...")

            # 创建环境
            self.env = CryptoTradingEnv(
                csv_path=csv_path,
                initial_balance=self.balance_spinbox.value(),
                window_size=self.window_size_spinbox.value(),
                episode_length=self.episode_length_spinbox.value()
            )

            # 创建代理
            self.agent = DQNAgent(
                state_dim=self.env.state_dim,
                action_dim=3,
                learning_rate=self.lr_spinbox.value(),
                gamma=self.gamma_spinbox.value(),
                epsilon_start=self.epsilon_start_spinbox.value(),
                epsilon_end=self.epsilon_end_spinbox.value(),
                epsilon_decay=self.epsilon_decay_spinbox.value(),
                batch_size=self.batch_spinbox.value(),
                use_dueling=True,
                use_prioritized=True
            )

            # 更新设备标签
            device_name = str(self.agent.device).upper()
            self.device_label.setText(f"计算设备: {device_name}")

            self.log(f"✅ 环境初始化成功！")
            self.log(f"📊 数据总长度: {len(self.env.df)} 条")
            self.log(f"🪟 时间窗口: {self.env.window_size} 步 ({self.env.window_size/48:.1f}天)")
            self.log(f"📏 Episode长度: {self.env.episode_length} 步")
            self.log(f"🧠 状态维度: {self.env.state_dim}")
            self.log(f"💻 计算设备: {device_name}")
            self.log(f"🎯 Gamma折扣因子: {self.agent.gamma:.5f}")
            self.log(f"🔍 Epsilon探索率: {self.agent.epsilon:.2f} → {self.agent.epsilon_end:.2f} (衰减率: {self.agent.epsilon_decay:.4f})")

            self.train_btn.setEnabled(True)
            self.save_btn.setEnabled(True)

        except Exception as e:
            self.log(f"❌ 初始化失败：{str(e)}")
            import traceback
            self.log(traceback.format_exc())

    def start_training(self):
        """开始训练"""
        if self.agent is None or self.env is None:
            self.log("⚠️ 请先初始化环境！")
            return

        # 创建训练线程
        num_episodes = self.episodes_spinbox.value()
        self.training_thread = TrainingThread(self.agent, self.env, num_episodes)
        self.training_thread.step_signal.connect(self.on_step_update)
        self.training_thread.episode_start_signal.connect(self.on_episode_start)
        self.training_thread.episode_end_signal.connect(self.on_episode_end)
        self.training_thread.log_signal.connect(self.log)
        self.training_thread.finished_signal.connect(self.training_finished)

        # 更新UI
        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.init_btn.setEnabled(False)
        self.progress_bar.setValue(0)

        # 重置数据
        self.episode_data = {
            'rewards': [],
            'profits': [],
            'values': [],
            'trades': []
        }

        # 开始训练
        self.training_thread.start()
        self.log("🚀 开始训练...")
        self.log(f"🎯 目标回合数: {num_episodes}")
        self.log("=" * 60)

    def stop_training(self):
        """停止训练"""
        if self.training_thread:
            self.training_thread.stop()
            self.log("⏸️ 正在停止训练...")

    def training_finished(self):
        """训练完成"""
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.init_btn.setEnabled(True)
        self.log("=" * 60)
        self.log("🎉 训练完成！")

        # 显示最终统计
        if len(self.episode_data['profits']) > 0:
            avg_profit = np.mean(self.episode_data['profits'])
            max_profit = np.max(self.episode_data['profits'])
            self.log(f"📊 平均利润率: {avg_profit:.2f}%")
            self.log(f"🏆 最大利润率: {max_profit:.2f}%")

    def on_episode_start(self, episode):
        """Episode开始 - 清空图表"""
        self.current_episode_steps = []
        self.current_episode_prices = []
        self.current_episode_values = []
        self.current_episode_trades = []
        self.current_episode_rewards = []
        self.current_episode_trade_counts = []
        self.current_episode_losses = []

        # 重置更新计数器
        self.update_counter = 0

        # 清空实时交易图表并重置曲线引用
        self.price_plot.clear()
        self.value_plot.clear()
        self.reward_plot.clear()
        self.trade_count_plot.clear()
        self.loss_plot.clear()
        self.price_curve = None
        self.value_curve = None
        self.reward_curve = None
        self.trade_count_curve = None
        self.loss_curve = None

        self.episode_label.setText(f"当前Episode: {episode}")
        self.log(f"--- Episode {episode} 开始 ---")

    def on_step_update(self, data):
        """每个时间步更新"""
        # 记录数据（始终记录）
        self.current_episode_steps.append(data['step'])
        self.current_episode_prices.append(data['price'])
        self.current_episode_values.append(data['total_value'])
        self.current_episode_rewards.append(data['reward'])
        self.current_episode_trade_counts.append(data['total_trades'])
        self.current_episode_losses.append(data['loss'] if data['loss'] is not None else 0.0)

        # 记录交易信号（只记录实际执行的交易）
        if data.get('executed', False):  # 只有成功执行的交易才记录
            self.current_episode_trades.append({
                'step': data['step'],
                'price': data['price'],
                'action': data['trade_type']
            })

        # 更新统计标签（每次都更新，很轻量）
        self.step_label.setText(f"当前Step: {data['step']}")
        self.action_label.setText(f"当前动作: {data['action_name']}")
        self.price_label.setText(f"当前价格: {data['price']:.4f}")
        self.value_label.setText(f"账户价值: {data['total_value']:.2f}")
        self.epsilon_label.setText(f"探索率: {data['epsilon']:.3f}")

        # 利润率颜色编码
        profit_color = "#C8E6C9" if data['profit'] >= 0.5 else "#FFCDD2" if data['profit'] < 0 else "white"
        self.profit_label.setText(f"利润率: {data['profit']:.2f}%")
        self.profit_label.setStyleSheet(f"QLabel {{ background-color: {profit_color}; padding: 8px; border-radius: 4px; border: 1px solid #e0e0e0; font-weight: bold; }}")

        # 图表更新节流：每N步更新一次
        self.update_counter += 1
        if self.update_counter >= self.update_interval or data['done']:
            self.update_trading_charts()
            self.update_counter = 0

    def on_episode_end(self, episode, data):
        """Episode结束"""
        # 更新进度条
        progress = int((episode / self.episodes_spinbox.value()) * 100)
        self.progress_bar.setValue(progress)

        # 更新epsilon
        self.epsilon_label.setText(f"探索率: {data['epsilon']:.3f}")

        # 记录Episode级别数据
        self.episode_data['rewards'].append(data['total_reward'])
        self.episode_data['profits'].append(data['profit_rate'])
        self.episode_data['values'].append(data['total_value'])
        self.episode_data['trades'].append(data['total_trades'])

        # 更新最佳利润
        best_profit_text = self.best_profit_label.text().split(': ')[1].replace('%', '')
        try:
            current_best = float(best_profit_text)
        except:
            current_best = -float('inf')

        if data['profit_rate'] > current_best:
            self.best_profit_label.setText(f"最佳利润: {data['profit_rate']:.2f}%")

        # 更新Episode汇总图表
        self.update_summary_charts()

        self.log(f"--- Episode {episode} 完成：利润率 {data['profit_rate']:.2f}% ---")

    def update_trading_charts(self):
        """更新实时交易图表（高效方式）"""
        if len(self.current_episode_steps) == 0:
            return

        # 价格曲线 - 使用setData()高效更新
        if self.price_curve is None:
            pen_price = pg.mkPen(color='b', width=2)
            self.price_curve = self.price_plot.plot(pen=pen_price, name='价格')
        self.price_curve.setData(self.current_episode_steps, self.current_episode_prices)

        # 交易信号 - 只重绘交易点（数量少）
        # 清除旧的交易信号
        for item in self.price_plot.items():
            if item != self.price_curve and hasattr(item, 'scatter'):
                self.price_plot.removeItem(item)

        # 添加买入信号（绿色三角形向上）
        buy_steps = [t['step'] for t in self.current_episode_trades if t['action'] == 'BUY']
        buy_prices = [t['price'] for t in self.current_episode_trades if t['action'] == 'BUY']
        if buy_steps:
            self.price_plot.plot(buy_steps, buy_prices, pen=None, symbol='t',
                                symbolSize=15, symbolBrush='g', symbolPen='g',
                                name='买入(做多)')

        # 添加卖出信号（红色三角形向下）
        sell_steps = [t['step'] for t in self.current_episode_trades if t['action'] == 'SELL']
        sell_prices = [t['price'] for t in self.current_episode_trades if t['action'] == 'SELL']
        if sell_steps:
            self.price_plot.plot(sell_steps, sell_prices, pen=None, symbol='t1',
                                symbolSize=15, symbolBrush='r', symbolPen='r',
                                name='卖出(平仓)')

        # 账户价值曲线 - 使用setData()高效更新
        if self.value_curve is None:
            pen_value = pg.mkPen(color='g', width=2)
            self.value_curve = self.value_plot.plot(pen=pen_value, name='账户价值')
        self.value_curve.setData(self.current_episode_steps, self.current_episode_values)

        # 奖励曲线 - 使用setData()高效更新
        if self.reward_curve is None:
            pen_reward = pg.mkPen(color='#F57C00', width=2)
            self.reward_curve = self.reward_plot.plot(pen=pen_reward, name='奖励')
        self.reward_curve.setData(self.current_episode_steps, self.current_episode_rewards)

        # 添加奖励=0的参考线
        if len(self.current_episode_steps) > 0:
            pen_zero = pg.mkPen(color='k', width=1, style=pg.QtCore.Qt.DashLine)
            zero_line = [0] * len(self.current_episode_steps)
            # 先移除旧的零线
            for item in self.reward_plot.items():
                if item != self.reward_curve:
                    self.reward_plot.removeItem(item)
            # 添加新的零线
            self.reward_plot.plot(self.current_episode_steps, zero_line, pen=pen_zero)

        # 交易次数曲线 - 使用setData()高效更新
        if self.trade_count_curve is None:
            pen_trade_count = pg.mkPen(color='#9C27B0', width=2)
            self.trade_count_curve = self.trade_count_plot.plot(pen=pen_trade_count, name='累计交易次数')
        self.trade_count_curve.setData(self.current_episode_steps, self.current_episode_trade_counts)

        # Loss损失曲线 - 使用setData()高效更新
        if self.loss_curve is None:
            pen_loss = pg.mkPen(color='#D32F2F', width=2)
            self.loss_curve = self.loss_plot.plot(pen=pen_loss, name='训练损失')
        self.loss_curve.setData(self.current_episode_steps, self.current_episode_losses)

    def update_summary_charts(self):
        """更新Episode汇总图表"""
        if len(self.episode_data['rewards']) == 0:
            return

        episodes = list(range(1, len(self.episode_data['rewards']) + 1))

        # 奖励图
        self.episode_reward_plot.clear()
        pen_reward = pg.mkPen(color='b', width=2)
        self.episode_reward_plot.plot(episodes, self.episode_data['rewards'],
                                     pen=pen_reward, name='总奖励')

        # 利润图（带目标线）
        self.episode_profit_plot.clear()
        pen_profit = pg.mkPen(color='g', width=2)
        self.episode_profit_plot.plot(episodes, self.episode_data['profits'],
                                     pen=pen_profit, name='利润率')

        # 添加0.5%目标线
        pen_target = pg.mkPen(color='r', width=2, style=pg.QtCore.Qt.DashLine)
        self.episode_profit_plot.plot([1, max(episodes)], [0.5, 0.5],
                                     pen=pen_target, name='目标(0.5%)')

    def log(self, message):
        """添加日志"""
        from datetime import datetime
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"[{timestamp}] {message}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def save_model(self):
        """保存模型"""
        if self.agent is None:
            self.log("⚠️ 没有可保存的模型！")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存模型", "model.pth", "Model Files (*.pth)"
        )
        if file_path:
            self.agent.save(file_path)
            self.log(f"💾 模型已保存到：{file_path}")

    def load_model(self):
        """加载模型"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "加载模型", "", "Model Files (*.pth)"
        )
        if file_path:
            if self.agent is None:
                self.log("⚠️ 请先初始化环境！")
                return
            try:
                self.agent.load(file_path)
                self.log(f"📂 模型已加载：{file_path}")
            except Exception as e:
                self.log(f"❌ 加载失败：{str(e)}")


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
