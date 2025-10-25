"""
Test executed flag functionality
"""
import sys
sys.path.append(r'C:\Users\Administrator\Desktop\qh')

from trading_env import CryptoTradingEnv
from agent import DQNAgent

print("=" * 60)
print("Testing executed flag...")
print("=" * 60)

# Create environment
env = CryptoTradingEnv(
    csv_path=r'C:\Users\Administrator\Desktop\qh\RAYSOLUSDT_30000_202507071958-202507281557.csv',
    initial_balance=10000.0
)

# Create agent
agent = DQNAgent(
    state_dim=env.state_dim,
    action_dim=3,
    learning_rate=0.0001,
    batch_size=64
)

print("\nTest Case 1: First BUY should execute (no position)")
state = env.reset()
action = 1  # BUY
next_state, reward, done, info = env.step(action)
print(f"  Action: BUY")
print(f"  Executed: {info['executed']}")
print(f"  Reward: {reward:.4f}")
print(f"  Position: {info['position']:.4f}")
print(f"  Expected: executed=True, reward=-0.05, position>0")
print(f"  Result: {'PASS' if info['executed'] and reward == -0.05 and info['position'] > 0 else 'FAIL'}")

print("\nTest Case 2: Second BUY should fail (already holding)")
action = 1  # BUY again
next_state, reward, done, info = env.step(action)
print(f"  Action: BUY")
print(f"  Executed: {info['executed']}")
print(f"  Reward: {reward:.4f}")
print(f"  Expected: executed=False, reward=-0.1")
print(f"  Result: {'PASS' if not info['executed'] and reward == -0.1 else 'FAIL'}")

print("\nTest Case 3: SELL should execute (has position)")
action = 2  # SELL
next_state, reward, done, info = env.step(action)
print(f"  Action: SELL")
print(f"  Executed: {info['executed']}")
print(f"  Reward: {reward:.4f}")
print(f"  Position: {info['position']:.4f}")
print(f"  Expected: executed=True, position=0")
print(f"  Result: {'PASS' if info['executed'] and info['position'] == 0 else 'FAIL'}")

print("\nTest Case 4: SELL should fail (no position)")
action = 2  # SELL again
next_state, reward, done, info = env.step(action)
print(f"  Action: SELL")
print(f"  Executed: {info['executed']}")
print(f"  Reward: {reward:.4f}")
print(f"  Expected: executed=False, reward=-0.1")
print(f"  Result: {'PASS' if not info['executed'] and reward == -0.1 else 'FAIL'}")

print("\n" + "=" * 60)
print("Test completed!")
print("=" * 60)
