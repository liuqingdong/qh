import numpy as np
import pandas as pd
from typing import Tuple, Dict


class CryptoTradingEnv:
    """
    加密货币交易环境（无gym依赖）

    动作空间：
    0 - 持有（HOLD）
    1 - 买入（BUY）
    2 - 卖出（SELL）

    奖励机制：
    - 盈利 > 0.5%: 正奖励，盈利越多奖励越大
    - 盈利 < 0.5%: 小额正奖励或零奖励
    - 亏损: 负奖励，亏损越多惩罚越大
    - 持仓时间过长: 额外惩罚
    - 过度交易: 交易成本惩罚
    """

    def __init__(self, csv_path: str, initial_balance: float = 10000.0,
                 commission: float = 0.001, window_size: int = 30,
                 episode_length: int = 2000):

        # 加载数据
        self.df = pd.read_csv(csv_path)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])

        # 参数设置
        self.initial_balance = initial_balance
        self.commission = commission  # 手续费率 0.1%
        self.window_size = window_size  # 观察窗口
        self.profit_threshold = 0.005  # 盈利阈值 0.5%
        self.episode_length = episode_length  # 每个episode的长度（步数）

        # 状态空间和动作空间
        self.state_dim = window_size * 5 + 5  # OHLCV * window + 账户状态
        self.action_dim = 3  # 0=持有, 1=买入, 2=卖出

        # Episode起始位置（随机选择）
        self.episode_start_idx = 0

        # 初始化环境
        self.reset()

    def reset(self) -> np.ndarray:
        """重置环境（随机选择一段数据）"""
        # 随机选择episode起始位置
        max_start = len(self.df) - self.episode_length - self.window_size - 1
        if max_start > self.window_size:
            self.episode_start_idx = np.random.randint(self.window_size, max_start)
        else:
            self.episode_start_idx = self.window_size

        # 设置当前步数
        self.current_step = self.episode_start_idx

        # 重置账户状态
        self.balance = self.initial_balance
        self.position = 0.0  # 持仓数量
        self.entry_price = 0.0  # 买入均价
        self.holding_time = 0  # 持仓时间（步数）
        self.total_trades = 0  # 总交易次数
        self.total_profit = 0.0  # 总利润
        self.max_balance = self.initial_balance

        # 交易历史
        self.trade_history = []
        self.balance_history = [self.initial_balance]
        self.action_history = []

        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """获取当前观察状态"""
        # 获取历史K线数据
        start_idx = self.current_step - self.window_size
        end_idx = self.current_step

        window_data = self.df.iloc[start_idx:end_idx][['open', 'high', 'low', 'close', 'volume']].values

        # 归一化处理
        window_data_normalized = self._normalize_data(window_data)

        # 当前价格 - 使用当前K线的open价格（避免未来数据泄露）
        # 在实际交易中，在K线开盘时就能知道开盘价，可以基于此做决策
        current_price = self.df.iloc[self.current_step]['open']

        # 账户状态
        account_state = np.array([
            self.balance / self.initial_balance,  # 归一化余额
            self.position,  # 持仓量
            self.entry_price / current_price if current_price > 0 else 0,  # 相对买入价
            1.0,  # 当前价格（归一化为1）
            self.holding_time / 100.0  # 归一化持仓时间
        ], dtype=np.float32)

        # 组合状态
        obs = np.concatenate([window_data_normalized.flatten(), account_state])

        return obs

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        """归一化数据（使用窗口内的最小-最大归一化）"""
        normalized = data.copy()

        # 对价格列（OHLC）进行归一化
        price_data = normalized[:, :4]
        if price_data.max() > 0:
            price_data = (price_data - price_data.min()) / (price_data.max() - price_data.min() + 1e-8)
        normalized[:, :4] = price_data

        # 对成交量进行归一化
        volume_data = normalized[:, 4]
        if volume_data.max() > 0:
            volume_data = (volume_data - volume_data.min()) / (volume_data.max() - volume_data.min() + 1e-8)
        normalized[:, 4] = volume_data

        return normalized.astype(np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行一步动作

        时间线逻辑（避免数据泄露）：
        1. 在第n根K线开盘时，观察到前30根K线的历史数据[n-30, n)和当前开盘价
        2. 基于这些信息做出决策（action）
        3. 在第n根K线的交易时段内执行交易，使用close价格作为成交价
        4. 移动到第n+1根K线
        """
        # 执行价格：使用当前K线的close作为成交价（模拟在K线期间成交）
        current_price = self.df.iloc[self.current_step]['close']
        reward = 0.0
        info = {'action': action, 'price': current_price, 'executed': False}

        # 记录交易历史长度，用于判断交易是否成功执行
        trade_count_before = len(self.trade_history)

        # 执行动作
        if action == 1:  # 买入
            reward = self._execute_buy(current_price)
            info['trade'] = 'BUY'
        elif action == 2:  # 卖出
            reward = self._execute_sell(current_price)
            info['trade'] = 'SELL'
        else:  # 持有
            reward = self._execute_hold()
            info['trade'] = 'HOLD'

        # 检查trade_history是否增加，判断交易是否实际执行
        info['executed'] = (len(self.trade_history) > trade_count_before)

        # 更新持仓时间
        if self.position > 0:
            self.holding_time += 1

        # 记录历史
        self.action_history.append(action)
        total_value = self.balance + self.position * current_price
        self.balance_history.append(total_value)
        self.max_balance = max(self.max_balance, total_value)

        # 下一步
        self.current_step += 1

        # 检查是否结束（到达数据末尾 或 达到episode长度限制）
        steps_in_episode = self.current_step - self.episode_start_idx
        done = (self.current_step >= len(self.df) - 1) or (steps_in_episode >= self.episode_length)

        # 如果到达终点且有持仓，强制平仓
        if done and self.position > 0:
            final_reward = self._force_close(current_price)
            reward += final_reward

        # 获取新状态
        obs = self._get_observation() if not done else np.zeros(self.state_dim, dtype=np.float32)

        info['balance'] = self.balance
        info['position'] = self.position
        info['total_value'] = self.balance + self.position * current_price
        info['profit'] = (info['total_value'] - self.initial_balance) / self.initial_balance
        info['total_trades'] = self.total_trades

        return obs, reward, done, info

    def _execute_buy(self, price: float) -> float:
        """执行买入操作"""
        if self.position > 0:
            # 已有持仓，不重复买入，给予小额惩罚
            return -0.1

        if self.balance < price * 0.1:  # 余额不足
            return -0.5

        # 全仓买入
        buy_amount = self.balance / price
        commission_cost = self.balance * self.commission
        self.position = buy_amount * (1 - self.commission)
        self.entry_price = price
        self.balance = 0
        self.holding_time = 0
        self.total_trades += 1

        self.trade_history.append({
            'step': self.current_step,
            'action': 'BUY',
            'price': price,
            'amount': self.position
        })

        # 买入本身给予小额负奖励（交易成本）
        return -0.05

    def _execute_sell(self, price: float) -> float:
        """执行卖出操作"""
        if self.position <= 0:
            # 没有持仓，无法卖出，给予惩罚
            return -0.1

        # 计算盈亏
        sell_value = self.position * price
        commission_cost = sell_value * self.commission
        final_value = sell_value * (1 - self.commission)

        # 计算盈利率
        profit = (price - self.entry_price) / self.entry_price
        profit_value = final_value - (self.position * self.entry_price)

        self.balance = final_value
        self.total_profit += profit_value

        self.trade_history.append({
            'step': self.current_step,
            'action': 'SELL',
            'price': price,
            'amount': self.position,
            'profit': profit,
            'profit_value': profit_value
        })

        # 重置持仓
        holding_duration = self.holding_time
        self.position = 0
        self.entry_price = 0
        self.holding_time = 0
        self.total_trades += 1

        # 奖励函数设计（核心！）
        reward = self._calculate_reward(profit, holding_duration)

        return reward

    def _execute_hold(self) -> float:
        """执行持有操作"""
        # 持有不给奖励也不惩罚
        # 让agent根据最终盈亏学习，而不是每步都惩罚
        return 0.0

    def _calculate_reward(self, profit_rate: float, holding_duration: int) -> float:
        """
        计算奖励（重新设计 - 更科学合理）

        核心原则：奖励 = 实际盈亏 × 放大系数 + 额外激励/惩罚

        1. 盈利 > 0.5%: 正奖励 + 额外激励
        2. 盈利 0-0.5%: 小额正奖励
        3. 亏损 0 ~ -0.5%: 小额负奖励
        4. 亏损 < -0.5%: 负奖励，越大越严重
        5. 持仓时间影响
        """

        # 基础奖励 = 盈利率 × 100（将百分比转为奖励值）
        base_reward = profit_rate * 100.0

        # 额外奖励/惩罚
        bonus = 0.0

        if profit_rate > self.profit_threshold:  # 盈利 > 0.5%
            # 超额部分额外奖励（指数）
            excess = profit_rate - self.profit_threshold
            bonus = 10.0 * excess + 20.0 * (excess ** 2)

        elif profit_rate > 0:  # 盈利 0-0.5%
            # 小额正奖励，但不够目标
            bonus = 0.5

        elif profit_rate > -0.005:  # 小额亏损 0 ~ -0.5%
            # 轻微惩罚
            bonus = -1.0

        elif profit_rate > -0.02:  # 中等亏损 -0.5% ~ -2%
            # 中等惩罚
            bonus = -2.0 - 10.0 * abs(profit_rate)

        else:  # 大额亏损 < -2%
            # 重惩罚
            bonus = -5.0 - 50.0 * abs(profit_rate)

        # 持仓时间因素
        time_factor = 0.0
        if holding_duration < 3:
            # 持仓太短（可能过度交易）
            time_factor = -0.5
        elif holding_duration > 100:
            # 持仓过长
            time_factor = -0.2 * (holding_duration - 100) / 50.0

        total_reward = base_reward + bonus + time_factor

        return total_reward

    def _force_close(self, price: float) -> float:
        """强制平仓（回合结束时）"""
        if self.position <= 0:
            return 0

        profit = (price - self.entry_price) / self.entry_price
        reward = self._calculate_reward(profit, self.holding_time)

        sell_value = self.position * price * (1 - self.commission)
        self.balance = sell_value
        self.position = 0

        return reward

    def get_stats(self) -> Dict:
        """获取统计信息"""
        current_price = self.df.iloc[self.current_step]['close'] if self.current_step < len(self.df) else 0
        total_value = self.balance + self.position * current_price

        return {
            'total_value': total_value,
            'total_profit': total_value - self.initial_balance,
            'profit_rate': (total_value - self.initial_balance) / self.initial_balance,
            'total_trades': self.total_trades,
            'balance': self.balance,
            'position': self.position,
            'max_balance': self.max_balance,
            'trade_history': self.trade_history,
            'balance_history': self.balance_history
        }
