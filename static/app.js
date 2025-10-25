// WebSocket连接
const socket = io();

// 全局变量
let isInitialized = false;
let isTraining = false;
let bestProfit = -Infinity;
let updateInterval = 10;
let updateCounter = 0;

// Episode级别数据
let episodeData = {
    rewards: [],
    profits: [],
    episodes: []
};

// Step级别数据（当前episode）
let currentEpisodeData = {
    steps: [],
    prices: [],
    values: [],
    rewards: [],
    tradeCounts: [],
    losses: [],
    buySignals: [],
    sellSignals: []
};

// Chart.js图表对象
let charts = {};

// 页面加载完成
document.addEventListener('DOMContentLoaded', function() {
    initializeCharts();
    loadCSVFiles();
    setupEventListeners();
    setupSocketListeners();
});

// 初始化所有图表
function initializeCharts() {
    // 价格图表（带买卖信号）
    charts.price = new Chart(document.getElementById('priceChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: '价格',
                    data: [],
                    borderColor: 'rgb(75, 192, 192)',
                    backgroundColor: 'rgba(75, 192, 192, 0.1)',
                    borderWidth: 2,
                    tension: 0.1,
                    pointRadius: 0,
                    pointHoverRadius: 4
                },
                {
                    label: '买入(做多)',
                    data: [],
                    borderColor: 'rgb(76, 175, 80)',
                    backgroundColor: 'rgb(76, 175, 80)',
                    pointStyle: 'triangle',
                    pointRadius: 8,
                    pointHoverRadius: 10,
                    showLine: false,
                    order: 0
                },
                {
                    label: '卖出(平仓)',
                    data: [],
                    borderColor: 'rgb(244, 67, 54)',
                    backgroundColor: 'rgb(244, 67, 54)',
                    pointStyle: 'rectRot',
                    pointRadius: 8,
                    pointHoverRadius: 10,
                    showLine: false,
                    order: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: {
                mode: 'index',
                intersect: false
            },
            plugins: {
                legend: { 
                    display: true,
                    labels: {
                        font: { size: 12, weight: 'bold' },
                        usePointStyle: true
                    }
                },
                tooltip: {
                    enabled: true,
                    callbacks: {
                        label: function(context) {
                            let label = context.dataset.label || '';
                            if (label) {
                                label += ': ';
                            }
                            if (context.parsed.y !== null) {
                                label += context.parsed.y.toFixed(4);
                            }
                            return label;
                        }
                    }
                }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Step', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: { 
                    beginAtZero: false,
                    title: { display: true, text: '价格', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });

    // 账户价值图表
    charts.value = new Chart(document.getElementById('valueChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: '账户价值',
                data: [],
                borderColor: 'rgb(76, 175, 80)',
                backgroundColor: 'rgba(76, 175, 80, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 0,
                pointHoverRadius: 4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Step', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: '价值', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });

    // 奖励图表
    charts.reward = new Chart(document.getElementById('rewardChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: '奖励',
                data: [],
                borderColor: 'rgb(255, 152, 0)',
                backgroundColor: 'rgba(255, 152, 0, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 0,
                pointHoverRadius: 4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Step', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: '奖励值', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });

    // 交易次数图表
    charts.tradeCount = new Chart(document.getElementById('tradeCountChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: '累计交易次数',
                data: [],
                borderColor: 'rgb(156, 39, 176)',
                backgroundColor: 'rgba(156, 39, 176, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 0,
                pointHoverRadius: 4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Step', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: '交易次数', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' },
                    ticks: { stepSize: 1 }
                }
            }
        }
    });

    // Loss图表
    charts.loss = new Chart(document.getElementById('lossChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: '训练损失',
                data: [],
                borderColor: 'rgb(211, 47, 47)',
                backgroundColor: 'rgba(211, 47, 47, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 0,
                pointHoverRadius: 4,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Step', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'Loss', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });

    // Episode奖励图表
    charts.episodeReward = new Chart(document.getElementById('episodeRewardChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Episode总奖励',
                data: [],
                borderColor: 'rgb(33, 150, 243)',
                backgroundColor: 'rgba(33, 150, 243, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 2,
                pointHoverRadius: 5,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Episode', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: '总奖励', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });

    // Episode利润图表
    charts.episodeProfit = new Chart(document.getElementById('episodeProfitChart'), {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Episode利润率',
                data: [],
                borderColor: 'rgb(76, 175, 80)',
                backgroundColor: 'rgba(76, 175, 80, 0.1)',
                borderWidth: 2,
                tension: 0.1,
                pointRadius: 2,
                pointHoverRadius: 5,
                fill: true
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: true, labels: { font: { size: 12, weight: 'bold' } } }
            },
            scales: {
                x: {
                    display: true,
                    title: { display: true, text: 'Episode', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.05)' }
                },
                y: {
                    title: { display: true, text: '利润率 (%)', font: { size: 12, weight: 'bold' } },
                    grid: { display: true, color: 'rgba(0, 0, 0, 0.1)' }
                }
            }
        }
    });
}

// 设置事件监听器
function setupEventListeners() {
    document.getElementById('initBtn').addEventListener('click', initializeEnvironment);
    document.getElementById('trainBtn').addEventListener('click', startTraining);
    document.getElementById('stopBtn').addEventListener('click', stopTraining);
    document.getElementById('saveBtn').addEventListener('click', saveModel);
    document.getElementById('loadBtn').addEventListener('click', loadModel);
}

// 设置Socket监听器
function setupSocketListeners() {
    socket.on('connected', (data) => {
        addLog('✅ ' + data.message);
    });

    socket.on('episode_start', (data) => {
        addLog(`--- Episode ${data.episode} 开始 ---`);
        clearCurrentEpisodeData();
        updateCounter = 0;
    });

    socket.on('step_update', (data) => {
        updateStepData(data);
    });

    socket.on('episode_end', (data) => {
        updateEpisodeData(data);
        addLog(`--- Episode ${data.episode} 完成：利润率 ${data.profit_rate.toFixed(2)}% ---`);
    });

    socket.on('training_finished', (data) => {
        addLog('🎉 ' + data.message);
        isTraining = false;
        document.getElementById('trainBtn').disabled = false;
        document.getElementById('stopBtn').disabled = true;
        document.getElementById('initBtn').disabled = false;
    });
}

// 加载CSV文件列表
function loadCSVFiles() {
    fetch('/api/list_csv_files')
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                const select = document.getElementById('csvFile');
                select.innerHTML = '';
                data.files.forEach(file => {
                    const option = document.createElement('option');
                    option.value = file;
                    option.textContent = file;
                    select.appendChild(option);
                });
                // 默认选择RAYSOL文件
                const defaultFile = data.files.find(f => f.includes('RAYSOL'));
                if (defaultFile) {
                    select.value = defaultFile;
                }
            }
        })
        .catch(error => {
            addLog('❌ 加载CSV文件列表失败：' + error);
        });
}

// 初始化环境
function initializeEnvironment() {
    const config = {
        csv_path: document.getElementById('csvFile').value,
        initial_balance: parseFloat(document.getElementById('initialBalance').value),
        window_size: parseInt(document.getElementById('windowSize').value),
        episode_length: parseInt(document.getElementById('episodeLength').value),
        learning_rate: parseFloat(document.getElementById('learningRate').value),
        gamma: parseFloat(document.getElementById('gamma').value),
        epsilon_start: parseFloat(document.getElementById('epsilonStart').value),
        epsilon_end: parseFloat(document.getElementById('epsilonEnd').value),
        epsilon_decay: parseFloat(document.getElementById('epsilonDecay').value),
        batch_size: parseInt(document.getElementById('batchSize').value)
    };

    addLog('🔄 正在初始化环境...');

    fetch('/api/initialize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config)
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            addLog('✅ ' + data.message);
            addLog(`📊 数据总长度: ${data.config.data_length} 条`);
            addLog(`🪟 时间窗口: ${data.config.window_size} 步`);
            addLog(`📏 Episode长度: ${data.config.episode_length} 步`);
            addLog(`🧠 状态维度: ${data.config.state_dim}`);
            addLog(`💻 计算设备: ${data.config.device}`);
            addLog(`🎯 Gamma折扣因子: ${data.config.gamma.toFixed(5)}`);
            addLog(`🔍 Epsilon探索率: ${data.config.epsilon_start.toFixed(2)} → ${data.config.epsilon_end.toFixed(2)}`);
            
            document.getElementById('device').textContent = data.config.device;
            document.getElementById('trainBtn').disabled = false;
            document.getElementById('saveBtn').disabled = false;
            isInitialized = true;
        } else {
            addLog('❌ ' + data.message);
        }
    })
    .catch(error => {
        addLog('❌ 初始化失败：' + error);
    });
}

// 开始训练
function startTraining() {
    if (!isInitialized) {
        addLog('⚠️ 请先初始化环境！');
        return;
    }

    const numEpisodes = parseInt(document.getElementById('numEpisodes').value);
    
    addLog('🚀 开始训练...');
    addLog(`🎯 目标回合数: ${numEpisodes}`);
    addLog('=' .repeat(60));

    fetch('/api/start_training', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ num_episodes: numEpisodes })
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            isTraining = true;
            document.getElementById('trainBtn').disabled = true;
            document.getElementById('stopBtn').disabled = false;
            document.getElementById('initBtn').disabled = true;
            
            // 重置数据
            episodeData = { rewards: [], profits: [], episodes: [] };
            bestProfit = -Infinity;
        } else {
            addLog('❌ ' + data.message);
        }
    })
    .catch(error => {
        addLog('❌ 启动训练失败：' + error);
    });
}

// 停止训练
function stopTraining() {
    addLog('⏸️ 正在停止训练...');
    
    fetch('/api/stop_training', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
    })
    .then(response => response.json())
    .then(data => {
        if (data.success) {
            addLog('✅ ' + data.message);
            isTraining = false;
            document.getElementById('trainBtn').disabled = false;
            document.getElementById('stopBtn').disabled = true;
            document.getElementById('initBtn').disabled = false;
        }
    })
    .catch(error => {
        addLog('❌ 停止训练失败：' + error);
    });
}

// 保存模型
function saveModel() {
    const fileName = prompt('请输入模型文件名：', 'model_web.pth');
    if (!fileName) return;

    fetch('/api/save_model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file_path: fileName })
    })
    .then(response => response.json())
    .then(data => {
        addLog(data.success ? '✅ ' + data.message : '❌ ' + data.message);
    })
    .catch(error => {
        addLog('❌ 保存模型失败：' + error);
    });
}

// 加载模型
function loadModel() {
    const fileName = prompt('请输入模型文件名：', 'model_web.pth');
    if (!fileName) return;

    fetch('/api/load_model', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ file_path: fileName })
    })
    .then(response => response.json())
    .then(data => {
        addLog(data.success ? '✅ ' + data.message : '❌ ' + data.message);
    })
    .catch(error => {
        addLog('❌ 加载模型失败：' + error);
    });
}

// 更新步骤数据
function updateStepData(data) {
    // 记录数据
    currentEpisodeData.steps.push(data.step);
    currentEpisodeData.prices.push(data.price);
    currentEpisodeData.values.push(data.total_value);
    currentEpisodeData.rewards.push(data.reward);
    currentEpisodeData.tradeCounts.push(data.total_trades);
    currentEpisodeData.losses.push(data.loss);

    // 记录交易信号
    if (data.executed) {
        if (data.trade_type === 'BUY') {
            currentEpisodeData.buySignals.push({ step: data.step, price: data.price });
        } else if (data.trade_type === 'SELL') {
            currentEpisodeData.sellSignals.push({ step: data.step, price: data.price });
        }
    }

    // 更新统计标签
    document.getElementById('currentEpisode').textContent = data.episode;
    document.getElementById('currentStep').textContent = data.step;
    document.getElementById('currentAction').textContent = data.action_name;
    document.getElementById('currentPrice').textContent = data.price.toFixed(4);
    document.getElementById('accountValue').textContent = data.total_value.toFixed(2);
    document.getElementById('profitRate').textContent = data.profit.toFixed(2) + '%';
    document.getElementById('epsilon').textContent = data.epsilon.toFixed(3);

    // 利润率颜色
    const profitElement = document.getElementById('profitRate');
    profitElement.parentElement.style.background = 
        data.profit >= 0.5 ? 'linear-gradient(135deg, #C8E6C9 0%, #A5D6A7 100%)' :
        data.profit < 0 ? 'linear-gradient(135deg, #FFCDD2 0%, #EF9A9A 100%)' : 'white';

    // 图表更新节流
    updateCounter++;
    if (updateCounter >= updateInterval || data.done) {
        updateTradingCharts();
        updateCounter = 0;
    }
}

// 更新Episode数据
function updateEpisodeData(data) {
    episodeData.episodes.push(data.episode);
    episodeData.rewards.push(data.total_reward);
    episodeData.profits.push(data.profit_rate);

    // 更新进度条
    const numEpisodes = parseInt(document.getElementById('numEpisodes').value);
    const progress = (data.episode / numEpisodes) * 100;
    const progressBar = document.getElementById('progressBar');
    progressBar.style.width = progress + '%';
    progressBar.textContent = progress.toFixed(1) + '%';

    // 更新最佳利润
    if (data.profit_rate > bestProfit) {
        bestProfit = data.profit_rate;
        document.getElementById('bestProfit').textContent = bestProfit.toFixed(2) + '%';
    }

    // 更新Episode汇总图表
    updateSummaryCharts();
}

// 更新实时交易图表
function updateTradingCharts() {
    // 价格图表（包含买卖信号）
    charts.price.data.labels = currentEpisodeData.steps;
    charts.price.data.datasets[0].data = currentEpisodeData.prices;
    
    // 更新买入信号
    const buyData = new Array(currentEpisodeData.steps.length).fill(null);
    currentEpisodeData.buySignals.forEach(signal => {
        const index = currentEpisodeData.steps.indexOf(signal.step);
        if (index !== -1) {
            buyData[index] = signal.price;
        }
    });
    charts.price.data.datasets[1].data = buyData;
    
    // 更新卖出信号
    const sellData = new Array(currentEpisodeData.steps.length).fill(null);
    currentEpisodeData.sellSignals.forEach(signal => {
        const index = currentEpisodeData.steps.indexOf(signal.step);
        if (index !== -1) {
            sellData[index] = signal.price;
        }
    });
    charts.price.data.datasets[2].data = sellData;
    
    charts.price.update('none');

    // 账户价值图表
    charts.value.data.labels = currentEpisodeData.steps;
    charts.value.data.datasets[0].data = currentEpisodeData.values;
    charts.value.update('none');

    // 奖励图表
    charts.reward.data.labels = currentEpisodeData.steps;
    charts.reward.data.datasets[0].data = currentEpisodeData.rewards;
    charts.reward.update('none');

    // 交易次数图表
    charts.tradeCount.data.labels = currentEpisodeData.steps;
    charts.tradeCount.data.datasets[0].data = currentEpisodeData.tradeCounts;
    charts.tradeCount.update('none');

    // Loss图表
    charts.loss.data.labels = currentEpisodeData.steps;
    charts.loss.data.datasets[0].data = currentEpisodeData.losses;
    charts.loss.update('none');
}

// 更新Episode汇总图表
function updateSummaryCharts() {
    // Episode奖励图表
    charts.episodeReward.data.labels = episodeData.episodes;
    charts.episodeReward.data.datasets[0].data = episodeData.rewards;
    charts.episodeReward.update('none');

    // Episode利润图表
    charts.episodeProfit.data.labels = episodeData.episodes;
    charts.episodeProfit.data.datasets[0].data = episodeData.profits;
    charts.episodeProfit.update('none');
}

// 清空当前Episode数据
function clearCurrentEpisodeData() {
    currentEpisodeData = {
        steps: [],
        prices: [],
        values: [],
        rewards: [],
        tradeCounts: [],
        losses: [],
        buySignals: [],
        sellSignals: []
    };
}

// 添加日志
function addLog(message) {
    const logContainer = document.getElementById('logContainer');
    const timestamp = new Date().toLocaleTimeString();
    const logEntry = document.createElement('div');
    logEntry.className = 'log-entry';
    logEntry.innerHTML = `<span class="log-timestamp">[${timestamp}]</span> ${message}`;
    logContainer.appendChild(logEntry);
    logContainer.scrollTop = logContainer.scrollHeight;
}
