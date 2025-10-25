"""
加密货币强化学习交易系统 - 主训练脚本

支持命令行训练和GUI训练两种模式
"""

import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from trading_env import CryptoTradingEnv
from agent import DQNAgent


def plot_results(episode_data, save_path='training_results.png'):
    """绘制训练结果"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 奖励曲线
    axes[0, 0].plot(episode_data['rewards'], color='blue', alpha=0.6)
    axes[0, 0].plot(moving_average(episode_data['rewards'], 20), color='red', linewidth=2)
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Reward')
    axes[0, 0].set_title('Training Reward')
    axes[0, 0].grid(True, alpha=0.3)

    # 利润曲线
    axes[0, 1].plot(episode_data['profits'], color='green', alpha=0.6)
    axes[0, 1].plot(moving_average(episode_data['profits'], 20), color='red', linewidth=2)
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Profit (%)')
    axes[0, 1].set_title('Profit Rate')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0.5, color='orange', linestyle='--', label='Target (0.5%)')
    axes[0, 1].legend()

    # 账户价值
    axes[1, 0].plot(episode_data['values'], color='purple', alpha=0.6)
    axes[1, 0].plot(moving_average(episode_data['values'], 20), color='red', linewidth=2)
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Total Value')
    axes[1, 0].set_title('Account Value')
    axes[1, 0].grid(True, alpha=0.3)

    # 交易次数
    axes[1, 1].plot(episode_data['trades'], color='orange', alpha=0.6)
    axes[1, 1].plot(moving_average(episode_data['trades'], 20), color='red', linewidth=2)
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Number of Trades')
    axes[1, 1].set_title('Trading Frequency')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"结果图表已保存到：{save_path}")
    plt.show()


def moving_average(data, window_size):
    """计算移动平均"""
    if len(data) < window_size:
        return data
    cumsum = np.cumsum(np.insert(data, 0, 0))
    return (cumsum[window_size:] - cumsum[:-window_size]) / window_size


def train_command_line(args):
    """命令行训练模式"""
    print("=" * 60)
    print("加密货币强化学习交易系统 - 命令行训练模式")
    print("=" * 60)

    # 创建环境
    print(f"\n加载数据：{args.data_path}")
    env = CryptoTradingEnv(
        csv_path=args.data_path,
        initial_balance=args.initial_balance,
        window_size=args.window_size
    )
    print(f"环境初始化成功！数据长度：{len(env.df)}")

    # 创建代理
    print(f"\n创建DQN代理...")
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=3,
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        target_update_freq=args.target_update_freq,
        use_dueling=args.use_dueling,
        use_prioritized=args.use_prioritized
    )

    # 加载预训练模型
    if args.load_model and os.path.exists(args.load_model):
        print(f"加载预训练模型：{args.load_model}")
        agent.load(args.load_model)

    # 训练
    print(f"\n开始训练 {args.episodes} 个回合...")
    print("-" * 60)

    episode_data = {
        'rewards': [],
        'profits': [],
        'values': [],
        'trades': []
    }

    best_profit = -float('inf')
    best_episode = 0

    for episode in range(args.episodes):
        # 训练一个回合
        total_reward, stats = agent.train_episode(env)

        # 记录数据
        profit_rate = stats['profit_rate'] * 100
        episode_data['rewards'].append(total_reward)
        episode_data['profits'].append(profit_rate)
        episode_data['values'].append(stats['total_value'])
        episode_data['trades'].append(stats['total_trades'])

        # 更新最佳结果
        if profit_rate > best_profit:
            best_profit = profit_rate
            best_episode = episode + 1

        # 打印进度
        if (episode + 1) % args.print_freq == 0:
            avg_reward = np.mean(episode_data['rewards'][-args.print_freq:])
            avg_profit = np.mean(episode_data['profits'][-args.print_freq:])
            avg_value = np.mean(episode_data['values'][-args.print_freq:])

            print(f"Episode {episode + 1:4d} | "
                  f"Reward: {total_reward:7.2f} | "
                  f"Profit: {profit_rate:6.2f}% | "
                  f"Value: {stats['total_value']:9.2f} | "
                  f"Trades: {stats['total_trades']:3d} | "
                  f"ε: {agent.epsilon:.3f} | "
                  f"Avg(Reward): {avg_reward:7.2f} | "
                  f"Avg(Profit): {avg_profit:6.2f}%")

        # 定期保存模型
        if (episode + 1) % args.save_freq == 0:
            save_path = f"model_episode_{episode + 1}.pth"
            agent.save(save_path)

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳利润：{best_profit:.2f}% (Episode {best_episode})")
    print("=" * 60)

    # 保存最终模型
    if args.save_model:
        agent.save(args.save_model)
        print(f"最终模型已保存到：{args.save_model}")

    # 绘制结果
    if args.plot:
        plot_results(episode_data, save_path='training_results.png')

    return agent, episode_data


def evaluate_model(args):
    """评估模型"""
    print("=" * 60)
    print("加密货币强化学习交易系统 - 评估模式")
    print("=" * 60)

    # 创建环境
    print(f"\n加载数据：{args.data_path}")
    env = CryptoTradingEnv(
        csv_path=args.data_path,
        initial_balance=args.initial_balance
    )

    # 创建代理
    print(f"创建DQN代理...")
    agent = DQNAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=3
    )

    # 加载模型
    if not os.path.exists(args.load_model):
        print(f"错误：模型文件不存在：{args.load_model}")
        return

    print(f"加载模型：{args.load_model}")
    agent.load(args.load_model)

    # 评估
    print(f"\n评估模型...")
    total_reward, stats = agent.evaluate_episode(env)

    print("\n" + "=" * 60)
    print("评估结果：")
    print(f"总奖励：{total_reward:.2f}")
    print(f"账户价值：{stats['total_value']:.2f}")
    print(f"利润：{stats['total_profit']:.2f}")
    print(f"利润率：{stats['profit_rate'] * 100:.2f}%")
    print(f"交易次数：{stats['total_trades']}")
    print("=" * 60)

    # 打印交易历史
    if stats['trade_history']:
        print("\n交易历史：")
        for trade in stats['trade_history']:
            if 'profit' in trade:
                print(f"Step {trade['step']:4d} | {trade['action']:4s} | "
                      f"Price: {trade['price']:.4f} | "
                      f"Profit: {trade['profit']*100:6.2f}%")
            else:
                print(f"Step {trade['step']:4d} | {trade['action']:4s} | "
                      f"Price: {trade['price']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='加密货币强化学习交易系统')

    # 模式选择
    parser.add_argument('--mode', type=str, default='gui',
                       choices=['gui', 'train', 'evaluate'],
                       help='运行模式：gui(GUI界面), train(命令行训练), evaluate(评估)')

    # 数据参数
    parser.add_argument('--data-path', type=str,
                       default=r'C:\Users\Administrator\Desktop\qh\RAYSOLUSDT_30000_202507071958-202507281557.csv',
                       help='数据文件路径')
    parser.add_argument('--initial-balance', type=float, default=10000.0,
                       help='初始资金')
    parser.add_argument('--window-size', type=int, default=30,
                       help='观察窗口大小')

    # 训练参数
    parser.add_argument('--episodes', type=int, default=500,
                       help='训练回合数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='折扣因子')
    parser.add_argument('--epsilon-start', type=float, default=1.0,
                       help='初始探索率')
    parser.add_argument('--epsilon-end', type=float, default=0.01,
                       help='最终探索率')
    parser.add_argument('--epsilon-decay', type=float, default=0.995,
                       help='探索率衰减')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='批次大小')
    parser.add_argument('--buffer-size', type=int, default=100000,
                       help='经验回放缓冲区大小')
    parser.add_argument('--target-update-freq', type=int, default=1000,
                       help='目标网络更新频率')

    # 模型选项
    parser.add_argument('--use-dueling', action='store_true', default=True,
                       help='使用Dueling DQN')
    parser.add_argument('--use-prioritized', action='store_true', default=True,
                       help='使用优先经验回放')

    # 保存/加载
    parser.add_argument('--save-model', type=str, default='model_final.pth',
                       help='保存模型路径')
    parser.add_argument('--load-model', type=str, default='',
                       help='加载模型路径')
    parser.add_argument('--save-freq', type=int, default=100,
                       help='模型保存频率')

    # 日志
    parser.add_argument('--print-freq', type=int, default=10,
                       help='打印频率')
    parser.add_argument('--plot', action='store_true', default=True,
                       help='绘制训练结果')

    args = parser.parse_args()

    # 根据模式运行
    if args.mode == 'gui':
        # GUI模式
        from gui import main as gui_main
        gui_main()
    elif args.mode == 'train':
        # 命令行训练模式
        train_command_line(args)
    elif args.mode == 'evaluate':
        # 评估模式
        evaluate_model(args)


if __name__ == '__main__':
    main()
