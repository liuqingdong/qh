"""
快速测试脚本 - 诊断训练问题
"""
import sys
sys.path.append(r'C:\Users\Administrator\Desktop\qh')

from trading_env import CryptoTradingEnv
from agent import DQNAgent
import traceback

print("=" * 60)
print("开始测试...")
print("=" * 60)

try:
    # 1. 测试环境
    print("\n1. 测试环境创建...")
    env = CryptoTradingEnv(
        csv_path=r'C:\Users\Administrator\Desktop\qh\RAYSOLUSDT_30000_202507071958-202507281557.csv',
        initial_balance=10000.0
    )
    print(f"✓ 环境创建成功")
    print(f"  - 数据长度: {len(env.df)}")
    print(f"  - 状态维度: {env.state_dim}")
    print(f"  - 动作空间: {env.action_dim}")

    # 2. 测试状态获取
    print("\n2. 测试状态获取...")
    state = env.reset()
    print(f"✓ 状态获取成功")
    print(f"  - 状态形状: {state.shape}")
    print(f"  - 状态范围: [{state.min():.4f}, {state.max():.4f}]")

    # 3. 测试代理创建
    print("\n3. 测试代理创建...")
    agent = DQNAgent(
        state_dim=env.state_dim,
        action_dim=3,
        learning_rate=0.0001,
        batch_size=64
    )
    print(f"✓ 代理创建成功")
    print(f"  - 设备: {agent.device}")

    # 4. 测试单步训练
    print("\n4. 测试单步交互...")
    action = agent.select_action(state, training=True)
    print(f"  - 选择动作: {action}")

    next_state, reward, done, info = env.step(action)
    print(f"✓ 单步交互成功")
    print(f"  - 奖励: {reward:.4f}")
    print(f"  - 完成: {done}")

    # 5. 测试一个完整回合
    print("\n5. 测试完整回合...")
    state = env.reset()
    step_count = 0
    total_reward = 0

    for i in range(100):  # 只跑100步测试
        action = agent.select_action(state, training=True)
        next_state, reward, done, info = env.step(action)
        agent.store_transition(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward
        step_count += 1

        if done:
            break

        # 尝试更新
        if len(agent.memory) >= agent.batch_size:
            loss = agent.update()
            if i == 99:
                print(f"  - 第{i+1}步，损失: {loss:.6f}")

    print(f"✓ 完整回合测试成功")
    print(f"  - 步数: {step_count}")
    print(f"  - 总奖励: {total_reward:.4f}")
    print(f"  - 内存大小: {len(agent.memory)}")

    print("\n" + "=" * 60)
    print("✅ 所有测试通过！系统正常工作")
    print("=" * 60)

except Exception as e:
    print("\n" + "=" * 60)
    print("❌ 测试失败！")
    print("=" * 60)
    print(f"\n错误信息: {str(e)}")
    print("\n详细堆栈:")
    traceback.print_exc()
