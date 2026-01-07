import self

# ==============================
# EFFECTIVE WIN RATE STATS (V6.4)
# ==============================
STATS = {
    "TRADE": {"count": 0, "win": 0, "loss": 0},
    "WAIT": {"count": 0, "avoided_loss": 0},
    "BLOCK": {"count": 0}
}

trade_window = {
    "active": False,
    "direction": None,
    "t0": None,
    "start_price": None,
    "max_favor_move": 0.0
}

# ============================================================
# BTC Predictor V6.3
# 动态阈值 + 多周期事件共振（终极事件系统）
# ============================================================

# ============================================================
# BTC Predictor V6.2
# 10 分钟事件合约专用版（高胜率事件系统）
# ============================================================

# ============================================================
# BTC Predictor V6.1
# 10 分钟涨跌方向专用版本
# ============================================================

# ============================================================
# BTC Predictor V6
# 趋势接管 + 趋势结束确认 + 仓位管理
# ============================================================

# ============================================================
# BTC Predictor V5
# 自动学习 + 动态 Top-K + 趋势接管系统
# ============================================================


# ============================================================
# BTC Predictor V4
# 自动学习 + 动态 Top-K 模型池 + GUI 可视化
# 在原有“超增强版”基础上集成
# ============================================================

# ⚠️ 说明：
# 1. 本文件基于你原始代码结构直接扩展
# 2. 未删除任何原有功能，仅“加能力”
# 3. 重点新增：
#    - SmartEnsembleVoter：动态 Top-K（随市场状态变化）
#    - GUI：Top-5 模型池实时展示
# ============================================================

# ---------- 原文件内容开始 ----------
"""
ALL-IN GUI (Python 3.11) - 超增强版完整代码 - 修复版
- 20+机器学习模型
- 8个技术指标模型
- 完整的Tkinter GUI
- 智能集成投票
- 实时预测系统
"""

import threading
import time
import math
import os
import sys
import pickle
import traceback
from datetime import datetime, timedelta
import queue
import warnings

warnings.filterwarnings('ignore')

import requests
import pandas as pd
import numpy as np

# ML 核心库
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, \
    AdaBoostClassifier, GradientBoostingClassifier, ExtraTreesClassifier, BaggingClassifier, \
    HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, DotProduct, Matern

# Optional libs (try/except)
try:
    from lightgbm import LGBMClassifier

    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

try:
    import xgboost as xgb

    XGB_AVAILABLE = True
    # XGBoost 1.5+ 版本使用以下方式
    XGBClassifier = xgb.XGBClassifier
except Exception:
    XGB_AVAILABLE = False

try:
    import tensorflow as tf

    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

try:
    from catboost import CatBoostClassifier

    CATBOOST_AVAILABLE = True
    # CatBoost 需要特殊处理以避免兼容性问题
except Exception:
    CATBOOST_AVAILABLE = False

# Tkinter GUI
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext, filedialog

# Colors in console (optional)
try:
    import colorama

    colorama.init()
    RED_C = colorama.Fore.RED
    GREEN_C = colorama.Fore.GREEN
    YELLOW_C = colorama.Fore.YELLOW
    RESET_C = colorama.Style.RESET_ALL
except Exception:
    RED_C = GREEN_C = YELLOW_C = RESET_C = ""

# ---------------- CONFIG ----------------
SYMBOL = "BTCUSDT"
INTERVAL = "1m"
DATA_LIMIT = 2500

LOG_CSV = "btc_prediction_log.csv"
LOG_XLSX = "btc_prediction_log.xlsx"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# 模型文件路径
MODEL_FILES = {
    'rf1': os.path.join(MODEL_DIR, "btc_model_rf1.pkl"),
    'rf2': os.path.join(MODEL_DIR, "btc_model_rf2.pkl"),
    'rf3': os.path.join(MODEL_DIR, "btc_model_rf3.pkl"),
    'lgb1': os.path.join(MODEL_DIR, "btc_model_lgb1.pkl"),
    'lgb2': os.path.join(MODEL_DIR, "btc_model_lgb2.pkl"),
    'xgb1': os.path.join(MODEL_DIR, "btc_model_xgb1.pkl"),
    'xgb2': os.path.join(MODEL_DIR, "btc_model_xgb2.pkl"),
    'cat1': os.path.join(MODEL_DIR, "btc_model_cat1.pkl"),
    'cat2': os.path.join(MODEL_DIR, "btc_model_cat2.pkl"),
    'ada': os.path.join(MODEL_DIR, "btc_model_ada.pkl"),
    'gb': os.path.join(MODEL_DIR, "btc_model_gb.pkl"),
    'et': os.path.join(MODEL_DIR, "btc_model_et.pkl"),
    'hgb': os.path.join(MODEL_DIR, "btc_model_hgb.pkl"),
    'svm1': os.path.join(MODEL_DIR, "btc_model_svm1.pkl"),
    'svm2': os.path.join(MODEL_DIR, "btc_model_svm2.pkl"),
    'knn': os.path.join(MODEL_DIR, "btc_model_knn.pkl"),
    'mlp': os.path.join(MODEL_DIR, "btc_model_mlp.pkl"),
    'lda': os.path.join(MODEL_DIR, "btc_model_lda.pkl"),
    'qda': os.path.join(MODEL_DIR, "btc_model_qda.pkl"),
    'nb': os.path.join(MODEL_DIR, "btc_model_nb.pkl"),
    'ensemble': os.path.join(MODEL_DIR, "btc_model_ensemble.pkl")
}

TRAIN_WINDOW = 1000
RETRAIN_EVERY = 3
MIN_TRAIN_SAMPLES = 400
ONLINE_LEARN = True

CONF_THRESHOLD = 0.65
PAUSE_IF_RECENT_WINRATE_LT = 0.45
PAUSE_RECENT_WINDOW = 25
PAUSE_COOLDOWN_MIN = 45
CONSECUTIVE_FAIL_SWITCH = 5

COUNTDOWN_SECONDS = 10 * 60
REFRESH_INTERVAL = 30

SESSION = requests.Session()
SESSION.headers.update({"Connection": "keep-alive", "User-Agent": "Mozilla/5.0"})
MAX_RETRIES = 3

# 特征列
FEATURE_COLS_BASE = [
    'ret1', 'ret3', 'ret5', 'ret10', 'ret15', 'ret20',
    'ma3_diff', 'ma5_diff', 'ma8_diff', 'ma13_diff', 'ma21_diff', 'ma34_diff',
    'ma55_diff', 'ma89_diff', 'ma144_diff',
    'ema8_diff', 'ema13_diff', 'ema21_diff', 'ema34_diff',
    'macd', 'macd_sig', 'macd_hist', 'macd_signal', 'macd_hist_norm',
    'rsi', 'rsi_ma', 'rsi_slope',
    'stoch_k', 'stoch_d', 'stoch_diff',
    'bbw', 'bb_position', 'bb_squeeze',
    'atr14', 'atr_percent', 'atr_ratio',
    'vol_chg', 'vol_over_ma', 'vol_ratio',
    'price_accel', 'price_velocity',
    'obv', 'obv_ma_diff',
    'vwap_diff', 'price_vwap_ratio',
    'williams_r', 'cci', 'adx', 'adx_trend',
    'price_vol_corr', 'price_vol_corr_ma',
    'hurts', 'fractal_dim',
    'market_regime', 'trend_strength', 'volatility_regime', 'volume_regime'
]


# ---------------- UTIL: requests ----------------
def safe_get(url, params=None, timeout=8):
    for attempt in range(MAX_RETRIES):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(0.5 + attempt * 0.5)
    raise Exception("HTTP 多次请求失败")


def get_realtime_price_multi(symbol):
    sources = [
        ("binance", f"https://api.binance.com/api/v3/ticker/price?symbol={symbol}"),
        ("okx", f"https://www.okx.com/api/v5/market/ticker?instId={symbol.replace('USDT', '-USDT')}"),
        ("huobi", f"https://api.huobi.pro/market/trade?symbol={symbol.lower()}"),
        ("bybit", f"https://api.bybit.com/v2/public/tickers?symbol={symbol}"),
        ("kucoin", f"https://api.kucoin.com/api/v1/market/orderbook/level1?symbol={symbol}")
    ]

    for source_name, url in sources:
        try:
            if source_name == "binance":
                r = safe_get("https://api.binance.com/api/v3/ticker/price", params={"symbol": symbol}, timeout=5)
                return float(r.json().get("price"))
            elif source_name == "okx":
                r = safe_get("https://www.okx.com/api/v5/market/ticker",
                             params={"instId": symbol.replace('USDT', '-USDT')}, timeout=5)
                j = r.json()
                if 'data' in j and len(j['data']) > 0:
                    return float(j['data'][0]['last'])
            elif source_name == "huobi":
                r = safe_get("https://api.huobi.pro/market/trade", params={"symbol": symbol.lower()}, timeout=5)
                j = r.json()
                if 'tick' in j and 'data' in j['tick'] and len(j['tick']['data']) > 0:
                    return float(j['tick']['data'][0]['price'])
            elif source_name == "bybit":
                r = safe_get("https://api.bybit.com/v2/public/tickers", params={"symbol": symbol}, timeout=5)
                j = r.json()
                if 'result' in j and j['result']:
                    return float(j['result'][0]['last_price'])
            elif source_name == "kucoin":
                r = safe_get("https://api.kucoin.com/api/v1/market/orderbook/level1", params={"symbol": symbol},
                             timeout=5)
                j = r.json()
                if 'data' in j:
                    return float(j['data']['price'])
        except Exception:
            continue

    return float('nan')


def get_klines_multi(symbol, interval, limit=500):
    for source in ["binance", "okx", "bybit"]:
        try:
            if source == "binance":
                r = safe_get("https://api.binance.com/api/v3/klines",
                             params={"symbol": symbol, "interval": interval, "limit": limit},
                             timeout=10)
                data = r.json()
                df = pd.DataFrame(data, columns=[
                    'open_time', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                    'quote_asset_volume', 'number_of_trades', 'taker_buy_base', 'taker_buy_quote', 'ignore'])
                df = df[['open_time', 'open', 'high', 'low', 'close', 'volume']].astype(float)
                df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                return df
            elif source == "okx":
                r = safe_get("https://www.okx.com/api/v5/market/history-candles",
                             params={"instId": symbol.replace('USDT', '-USDT'), "bar": interval, "limit": limit},
                             timeout=10)
                j = r.json()
                if 'data' in j:
                    arr = j['data']
                    df = pd.DataFrame(arr, columns=['open_time', 'open', 'high', 'low', 'close', 'volume'])
                    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                    df = df[['open_time', 'open', 'high', 'low', 'close', 'volume']].astype(float)
                    return df
            elif source == "bybit":
                r = safe_get("https://api.bybit.com/v5/market/kline",
                             params={"category": "spot", "symbol": symbol, "interval": interval, "limit": limit},
                             timeout=10)
                j = r.json()
                if 'result' in j and 'list' in j['result']:
                    arr = j['result']['list']
                    df = pd.DataFrame(arr, columns=['open_time', 'open', 'high', 'low', 'close', 'volume'])
                    df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
                    df = df[['open_time', 'open', 'high', 'low', 'close', 'volume']].astype(float)
                    return df
        except Exception:
            continue

    raise Exception("无法从任何数据源获取 K 线")


# ---------------- 特征工程 ----------------
def calculate_advanced_indicators(df):
    """计算高级技术指标"""
    df = df.copy()

    # 收益率
    for period in [1, 3, 5, 10, 15, 20]:
        df[f'ret{period}'] = df['close'].pct_change(period)

    # 移动平均
    for w in [3, 5, 8, 13, 21, 34, 55, 89, 144]:
        df[f'ma{w}'] = df['close'].rolling(w).mean()
        df[f'ma{w}_diff'] = (df['close'] - df[f'ma{w}']) / (df[f'ma{w}'] + 1e-9)

    # 指数移动平均
    for span in [8, 13, 21, 34]:
        df[f'ema{span}'] = df['close'].ewm(span=span, adjust=False).mean()
        df[f'ema{span}_diff'] = (df['close'] - df[f'ema{span}']) / (df[f'ema{span}'] + 1e-9)

    # MACD
    ema12 = df['close'].ewm(span=12, adjust=False).mean()
    ema26 = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_sig']
    df['macd_signal'] = np.where(df['macd'] > df['macd_sig'], 1, -1)
    df['macd_hist_norm'] = df['macd_hist'] / (df['close'] + 1e-9)

    # RSI
    delta = df['close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll_up = up.rolling(14).mean()
    roll_down = down.rolling(14).mean()
    RS = roll_up / (roll_down + 1e-9)
    df['rsi'] = 100 - (100 / (1 + RS))
    df['rsi_ma'] = df['rsi'].rolling(5).mean()
    df['rsi_slope'] = df['rsi'].diff(3)

    # 随机指标
    low_min = df['low'].rolling(14).min()
    high_max = df['high'].rolling(14).max()
    df['stoch_k'] = 100 * ((df['close'] - low_min) / (high_max - low_min + 1e-9))
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()
    df['stoch_diff'] = df['stoch_k'] - df['stoch_d']

    # 布林带
    for period in [20, 50]:
        ma = df['close'].rolling(period).mean()
        std = df['close'].rolling(period).std()
        upper = ma + 2 * std
        lower = ma - 2 * std

        df[f'bbw_{period}'] = (upper - lower) / (ma + 1e-9)
        df[f'bb_position_{period}'] = (df['close'] - lower) / (upper - lower + 1e-9)
        df[f'bb_squeeze_{period}'] = (std / ma).rolling(5).mean()

    df['bbw'] = df['bbw_20'] if 'bbw_20' in df.columns else df['close'].rolling(20).std() / df['close'].rolling(
        20).mean()
    df['bb_position'] = df['bb_position_20'] if 'bb_position_20' in df.columns else (df['close'] - df['close'].rolling(
        20).min()) / (df['close'].rolling(20).max() - df['close'].rolling(20).min() + 1e-9)
    df['bb_squeeze'] = df['bb_squeeze_20'] if 'bb_squeeze_20' in df.columns else (
                df['close'].rolling(20).std() / df['close'].rolling(20).mean()).rolling(5).mean()

    # ATR
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    df['atr_percent'] = df['atr14'] / df['close']
    df['atr_ratio'] = df['atr14'] / df['atr14'].rolling(20).mean()

    # 成交量
    df['vol_chg'] = df['volume'].pct_change()
    df['vol_ma21'] = df['volume'].rolling(21).mean()
    df['vol_over_ma'] = df['volume'] / (df['vol_ma21'] + 1e-9)
    df['vol_ratio'] = df['volume'].rolling(10).mean() / df['volume'].rolling(50).mean()

    # 价格加速度
    df['price_accel'] = df['close'].diff().diff()
    df['price_velocity'] = df['close'].diff()

    # OBV
    df['obv'] = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
    df['obv_ma_diff'] = df['obv'] - df['obv'].rolling(20).mean()

    # VWAP
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    df['vwap'] = (typical_price * df['volume']).cumsum() / df['volume'].cumsum()
    df['vwap_diff'] = df['close'] - df['vwap']
    df['price_vwap_ratio'] = df['close'] / (df['vwap'] + 1e-9)

    # 威廉指标
    df['williams_r'] = 100 * ((df['high'].rolling(14).max() - df['close']) /
                              (df['high'].rolling(14).max() - df['low'].rolling(14).min() + 1e-9))

    # CCI
    typical_price = (df['high'] + df['low'] + df['close']) / 3
    sma_tp = typical_price.rolling(20).mean()
    mad_tp = typical_price.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean())
    df['cci'] = (typical_price - sma_tp) / (0.015 * mad_tp + 1e-9)

    # ADX
    high_diff = df['high'].diff()
    low_diff = df['low'].diff()
    plus_dm = np.where((high_diff > low_diff) & (high_diff > 0), high_diff, 0)
    minus_dm = np.where((low_diff > high_diff) & (low_diff > 0), low_diff, 0)
    tr = df['high'] - df['low']
    plus_di = 100 * pd.Series(plus_dm).ewm(alpha=1 / 14).mean() / (tr + 1e-9)
    minus_di = 100 * pd.Series(minus_dm).ewm(alpha=1 / 14).mean() / (tr + 1e-9)
    dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9)
    df['adx'] = pd.Series(dx).ewm(alpha=1 / 14).mean()
    df['adx_trend'] = np.where(df['adx'] > 25, 1, np.where(df['adx'] < 20, -1, 0))

    # 相关性
    df['price_vol_corr'] = df['close'].rolling(20).corr(df['volume'])
    df['price_vol_corr_ma'] = df['price_vol_corr'].rolling(5).mean()

    # Hurst指数
    lags = range(2, 100)
    tau = []
    for lag in lags:
        differences = df['close'].diff(lag).dropna()
        if len(differences) > 10:
            tau.append(np.std(differences))
        else:
            tau.append(np.nan)

    if len([t for t in tau if not np.isnan(t)]) > 10:
        try:
            poly = np.polyfit(np.log(lags[:len(tau)]), np.log(tau), 1)
            df['hurts'] = poly[0]
        except:
            df['hurts'] = 0.5
    else:
        df['hurts'] = 0.5

    # 分形维度
    window = 50
    fd_values = []
    for i in range(len(df) - window):
        window_data = df['close'].iloc[i:i + window].values
        L = np.sum(np.abs(np.diff(window_data)))
        d = np.log(window) / (np.log(window) + np.log(L / (window_data[-1] - window_data[0] + 1e-9)))
        fd_values.append(d)

    fd_series = pd.Series(fd_values, index=df.index[window:])
    df['fractal_dim'] = fd_series.reindex(df.index).fillna(method='ffill')

    # 市场状态
    regime = pd.Series(0, index=df.index)
    trend = np.where(df['close'] > df['close'].rolling(50).mean(), 1, -1)
    volatility = df['atr_percent'].rolling(20).mean()
    high_vol = volatility > volatility.quantile(0.7)
    low_vol = volatility < volatility.quantile(0.3)
    volume_status = np.where(df['vol_over_ma'] > 1.5, 1, np.where(df['vol_over_ma'] < 0.7, -1, 0))
    regime = trend + np.where(high_vol, -0.5, np.where(low_vol, 0.5, 0)) + volume_status * 0.5
    df['market_regime'] = np.where(regime > 1, 2, np.where(regime < -1, -2, np.where(regime > 0, 1, -1)))

    # 趋势强度
    df['trend_strength'] = df['adx'] / 100

    # 波动率状态
    atr_percent = df['atr_percent']
    df['volatility_regime'] = np.where(atr_percent > atr_percent.rolling(50).mean() * 1.5, 2,
                                       np.where(atr_percent < atr_percent.rolling(50).mean() * 0.7, -2,
                                                np.where(atr_percent > atr_percent.rolling(50).mean(), 1, -1)))

    # 成交量状态
    vol_ratio = df['vol_over_ma']
    df['volume_regime'] = np.where(vol_ratio > 1.5, 2,
                                   np.where(vol_ratio < 0.7, -2,
                                            np.where(vol_ratio > 1.0, 1, -1)))

    return df


def add_features(df, symbol=None, include_orderbook=False, include_oi=False):
    """添加特征"""
    df = calculate_advanced_indicators(df)

    # 订单簿特征
    if include_orderbook:
        try:
            r = requests.get(f"https://api.binance.com/api/v3/depth?symbol={symbol}&limit=50", timeout=5)
            if r.status_code == 200:
                data = r.json()
                bids = np.array([[float(b[0]), float(b[1])] for b in data['bids']])
                asks = np.array([[float(a[0]), float(a[1])] for a in data['asks']])
                bid_volume = bids[:, 1].sum()
                ask_volume = asks[:, 1].sum()
                df['orderbook_imbalance'] = (bid_volume - ask_volume) / (bid_volume + ask_volume + 1e-9)
                bid_pressure = (bids[:10, 0] * bids[:10, 1]).sum()
                ask_pressure = (asks[:10, 0] * asks[:10, 1]).sum()
                df['orderbook_pressure'] = (bid_pressure - ask_pressure) / (bid_pressure + ask_pressure + 1e-9)
        except Exception:
            df['orderbook_imbalance'] = 0
            df['orderbook_pressure'] = 0

    # OI和资金费率
    if include_oi:
        try:
            r = requests.get(f"https://fapi.binance.com/fapi/v1/openInterest?symbol={symbol}", timeout=5)
            if r.status_code == 200:
                data = r.json()
                df['open_interest'] = float(data['openInterest'])
                df['open_interest_change'] = df['open_interest'].pct_change()

            r = requests.get(f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol}", timeout=5)
            if r.status_code == 200:
                data = r.json()
                df['funding_rate'] = float(data.get('lastFundingRate', 0))
        except Exception:
            df['open_interest'] = 0
            df['funding_rate'] = 0

    df = df.dropna()
    return df


def create_label(df, future_periods=10):
    """创建标签"""
    for period in [5, 10, 15, 20]:
        df[f'future_ret{period}'] = df['close'].shift(-period) / df['close'] - 1

    future_rets = df[[f'future_ret{period}' for period in [5, 10, 15]]].mean(axis=1)
    df['label'] = (future_rets > future_rets.rolling(50).mean()).astype(int)

    return df.dropna()


# ---------------- 超级模型集合 ----------------
class SuperModelCollection:
    """超级模型集合"""

    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.model_performance = {}

    def create_all_models(self):
        """创建所有模型"""
        models = {}

        # RandomForest 变体
        models['rf1'] = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
        models['rf2'] = RandomForestClassifier(n_estimators=300, max_depth=20, random_state=43, n_jobs=-1)
        models['rf3'] = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=44, n_jobs=-1)

        # LightGBM
        if LGB_AVAILABLE:
            models['lgb1'] = LGBMClassifier(n_estimators=200, random_state=42, n_jobs=-1, verbose=-1)
            models['lgb2'] = LGBMClassifier(n_estimators=250, random_state=43, n_jobs=-1, verbose=-1)

        # XGBoost - 移除过时的参数
        if XGB_AVAILABLE:
            try:
                models['xgb1'] = XGBClassifier(n_estimators=200, random_state=42)
                models['xgb2'] = XGBClassifier(n_estimators=250, random_state=43)
            except Exception as e:
                print(f"XGBoost 初始化失败: {e}")

        # CatBoost - 特殊处理
        if CATBOOST_AVAILABLE:
            models['cat1'] = CatBoostClassifier(iterations=200, random_seed=42, verbose=False,
                                                allow_writing_files=False)
            models['cat2'] = CatBoostClassifier(iterations=250, random_seed=43, verbose=False,
                                                allow_writing_files=False)

        # 其他模型
        models['ada'] = AdaBoostClassifier(n_estimators=100, random_state=42)
        models['gb'] = GradientBoostingClassifier(n_estimators=150, random_state=42)
        models['et'] = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        models['hgb'] = HistGradientBoostingClassifier(max_iter=150, random_state=42)
        models['svm1'] = SVC(C=1.0, probability=True, random_state=42)
        models['svm2'] = LinearSVC(C=1.0, random_state=42)
        models['knn'] = KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
        models['mlp'] = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        models['lda'] = LinearDiscriminantAnalysis()
        models['qda'] = QuadraticDiscriminantAnalysis(reg_param=0.5)
        models['nb'] = GaussianNB()

        self.models = models
        return models

    def train_models(self, X, y, features, test_size=0.2):
        """训练所有模型"""
        trained_models = {}
        performances = {}

        split_idx = int(len(X) * (1 - test_size))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        scaler = RobustScaler().fit(X_train)
        X_train_scaled = scaler.transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        self.scalers['all'] = scaler

        for name, model in self.models.items():
            try:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_val_scaled)
                accuracy = accuracy_score(y_val, y_pred)

                if hasattr(model, "predict_proba"):
                    try:
                        y_proba = model.predict_proba(X_val_scaled)[:, 1]
                        auc = roc_auc_score(y_val, y_proba)
                    except:
                        auc = 0.5
                    f1 = f1_score(y_val, y_pred, zero_division=0)
                else:
                    auc = 0.5
                    f1 = accuracy

                score = accuracy * 0.4 + auc * 0.4 + f1 * 0.2

                trained_models[name] = model
                performances[name] = {
                    'accuracy': accuracy,
                    'auc': auc,
                    'f1': f1,
                    'score': score
                }

            except Exception as e:
                print(f"训练模型 {name} 失败: {e}")
                continue

        # 训练集成模型（排除CatBoost以避免兼容性问题）
        ensemble_model = self.train_ensemble_safe(X_train_scaled, y_train, performances)
        if ensemble_model:
            y_pred = ensemble_model.predict(X_val_scaled)
            accuracy = accuracy_score(y_val, y_pred)

            if hasattr(ensemble_model, "predict_proba"):
                try:
                    y_proba = ensemble_model.predict_proba(X_val_scaled)[:, 1]
                    auc = roc_auc_score(y_val, y_proba)
                except:
                    auc = 0.5
                f1 = f1_score(y_val, y_pred, zero_division=0)
            else:
                auc = 0.5
                f1 = accuracy

            score = accuracy * 0.4 + auc * 0.4 + f1 * 0.2

            trained_models['ensemble'] = ensemble_model
            performances['ensemble'] = {
                'accuracy': accuracy,
                'auc': auc,
                'f1': f1,
                'score': score
            }

        self.models = trained_models
        self.model_performance = performances

        return trained_models, performances, scaler, features

    def train_ensemble_safe(self, X, y, performances):
        """安全的集成模型训练 - 排除与sklearn不兼容的模型"""
        sorted_models = sorted(performances.items(), key=lambda x: x[1]['score'], reverse=True)
        top_models = sorted_models[:min(10, len(sorted_models))]

        if not top_models:
            return None

        estimators = []
        weights = []

        for name, perf in top_models:
            if name in self.models:
                model = self.models[name]
                # 排除CatBoost模型（与sklearn不兼容）
                if 'cat' in name and CATBOOST_AVAILABLE:
                    continue
                weight = perf['score']
                estimators.append((name, model))
                weights.append(weight)

        if len(estimators) < 2:
            return None

        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]

        voting_clf = VotingClassifier(
            estimators=estimators,
            voting='soft',
            weights=weights,
            n_jobs=-1
        )

        voting_clf.fit(X, y)
        return voting_clf


# ---------------- 技术指标模型 ----------------
class SuperTechnicalModels:
    """技术指标模型集合"""

    @staticmethod
    def trend_following_model(df):
        try:
            trend_score = 0
            for period in [5, 20, 50]:
                ma_key = f'ma{period}'
                if ma_key in df.columns:
                    ma = df[ma_key].iloc[-1]
                    ma_prev = df[ma_key].iloc[-2] if len(df) > 1 else ma
                    trend_score += 1 if ma > ma_prev else -1

            momentum = (df['close'].iloc[-1] - df['close'].iloc[-10]) / df['close'].iloc[-10]
            trend_score += 2 if momentum > 0.01 else -2 if momentum < -0.01 else 0

            if 'adx_trend' in df.columns:
                trend_score += df['adx_trend'].iloc[-1] * 1.5

            signal = 1 if trend_score > 0 else 0
            confidence = min(0.9, abs(trend_score) * 0.2)

            return signal, confidence, "TREND_FOLLOW"
        except:
            return 0, 0.5, "TREND_FOLLOW"

    @staticmethod
    def mean_reversion_model(df):
        try:
            mean_reversion_score = 0

            if 'bb_position' in df.columns:
                bb_pos = df['bb_position'].iloc[-1]
                if bb_pos > 0.8:
                    mean_reversion_score -= 2
                elif bb_pos < 0.2:
                    mean_reversion_score += 2

            if 'rsi' in df.columns:
                rsi = df['rsi'].iloc[-1]
                if rsi > 75:
                    mean_reversion_score -= 1.5
                elif rsi < 25:
                    mean_reversion_score += 1.5

            signal = 1 if mean_reversion_score > 0 else 0
            confidence = min(0.85, abs(mean_reversion_score) * 0.25)

            return signal, confidence, "MEAN_REVERSION"
        except:
            return 0, 0.5, "MEAN_REVERSION"

    @staticmethod
    def momentum_model(df):
        try:
            momentum_score = 0

            ret5 = df['ret5'].iloc[-1] if 'ret5' in df.columns else 0
            ret10 = df['ret10'].iloc[-1] if 'ret10' in df.columns else 0

            momentum_score += ret5 * 100
            momentum_score += ret10 * 50

            if len(df) > 10 and 'ret5' in df.columns:
                mom_accel = ret5 - df['ret5'].iloc[-5]
                momentum_score += mom_accel * 200

            if 'macd_hist' in df.columns:
                macd_hist = df['macd_hist'].iloc[-1]
                momentum_score += macd_hist * 10

            signal = 1 if momentum_score > 0 else 0
            confidence = min(0.8, abs(momentum_score) * 0.3)

            return signal, confidence, "MOMENTUM"
        except:
            return 0, 0.5, "MOMENTUM"

    @staticmethod
    def volume_model(df):
        try:
            volume_score = 0

            price_change = df['ret1'].iloc[-1] if 'ret1' in df.columns else 0
            volume_change = df['vol_chg'].iloc[-1] if 'vol_chg' in df.columns else 0

            if price_change > 0 and volume_change > 0.5:
                volume_score += 2
            elif price_change < 0 and volume_change > 0.5:
                volume_score -= 2

            if 'obv_ma_diff' in df.columns:
                obv_trend = df['obv_ma_diff'].iloc[-1]
                volume_score += obv_trend * 0.1

            if 'vol_over_ma' in df.columns:
                vol_ratio = df['vol_over_ma'].iloc[-1]
                if vol_ratio > 2.0:
                    volume_score += 1 if price_change > 0 else -1

            signal = 1 if volume_score > 0 else 0
            confidence = min(0.75, abs(volume_score) * 0.4)

            return signal, confidence, "VOLUME"
        except:
            return 0, 0.5, "VOLUME"

    @staticmethod
    def volatility_model(df):
        try:
            volatility_score = 0

            if 'atr_percent' in df.columns:
                atr_pct = df['atr_percent'].iloc[-1]
                atr_ma = df['atr_percent'].rolling(20).mean().iloc[-1]

                if atr_pct > atr_ma * 1.5:
                    volatility_score -= 1.5
                elif atr_pct < atr_ma * 0.7:
                    volatility_score += 1

            price_std = df['close'].rolling(20).std().iloc[-1] / df['close'].rolling(20).mean().iloc[-1]
            volatility_score -= price_std * 10

            signal = 1 if volatility_score > 0 else 0
            confidence = min(0.7, abs(volatility_score) * 0.5)

            return signal, confidence, "VOLATILITY"
        except:
            return 0, 0.5, "VOLATILITY"

    @staticmethod
    def breakout_model(df):
        try:
            breakout_score = 0

            resistance = df['high'].rolling(20).max().iloc[-1]
            support = df['low'].rolling(20).min().iloc[-1]
            current_price = df['close'].iloc[-1]

            if current_price > resistance * 1.002:
                breakout_score += 2
            elif current_price < support * 0.998:
                breakout_score -= 2

            if 'vol_over_ma' in df.columns:
                vol_ratio = df['vol_over_ma'].iloc[-1]
                if vol_ratio > 1.5:
                    breakout_score *= 1.5

            signal = 1 if breakout_score > 0 else 0
            confidence = min(0.85, abs(breakout_score) * 0.4)

            return signal, confidence, "BREAKOUT"
        except:
            return 0, 0.5, "BREAKOUT"

    @staticmethod
    def pattern_model(df):
        try:
            pattern_score = 0

            if 'body_ratio' in df.columns:
                body_ratio = df['body_ratio'].iloc[-1]
                if body_ratio < 0.1:
                    pattern_score -= 0.5

            if len(df) > 10:
                up_count = sum(1 for i in range(1, 6) if df['close'].iloc[-i] > df['close'].iloc[-i - 1])
                if up_count >= 4:
                    pattern_score -= 0.5
                elif up_count <= 1:
                    pattern_score += 0.5

            signal = 1 if pattern_score > 0 else 0
            confidence = min(0.7, abs(pattern_score) * 0.6)

            return signal, confidence, "PATTERN"
        except:
            return 0, 0.5, "PATTERN"

    @staticmethod
    def market_sentiment_model(df):
        try:
            sentiment_score = 0

            if 'market_regime' in df.columns:
                regime = df['market_regime'].iloc[-1]
                sentiment_score += regime * 0.5

            if 'trend_strength' in df.columns:
                trend_strength = df['trend_strength'].iloc[-1]
                sentiment_score += trend_strength

            signal = 1 if sentiment_score > 0 else 0
            confidence = min(0.65, abs(sentiment_score) * 0.8)

            return signal, confidence, "SENTIMENT"
        except:
            return 0, 0.5, "SENTIMENT"

    @staticmethod
    def get_all_predictions(df):
        models = [
            SuperTechnicalModels.trend_following_model,
            SuperTechnicalModels.mean_reversion_model,
            SuperTechnicalModels.momentum_model,
            SuperTechnicalModels.volume_model,
            SuperTechnicalModels.volatility_model,
            SuperTechnicalModels.breakout_model,
            SuperTechnicalModels.pattern_model,
            SuperTechnicalModels.market_sentiment_model
        ]

        predictions = []
        for model_func in models:
            try:
                signal, confidence, name = model_func(df)
                predictions.append((name, signal, confidence))
            except Exception:
                continue

        return predictions


# ---------------- 智能集成投票器 ----------------
class SmartEnsembleVoter:
    """智能集成投票器"""

    def __init__(self):
        self.model_weights = {}
        self.model_history = {}
        self.adaptive_weights = True

    def update_model_performance(self, model_name, correct):
        if model_name not in self.model_history:
            self.model_history[model_name] = []

        self.model_history[model_name].append(correct)

        if len(self.model_history[model_name]) > 100:
            self.model_history[model_name] = self.model_history[model_name][-100:]

    def get_model_performance(self, model_name):
        if model_name not in self.model_history or not self.model_history[model_name]:
            return 0.5

        recent = self.model_history[model_name][-20:] if len(self.model_history[model_name]) >= 20 else \
        self.model_history[model_name]
        if not recent:
            return 0.5

        return sum(recent) / len(recent)

    def calculate_adaptive_weights(self, predictions, market_conditions):
        weights = {}

        for name, signal, conf in predictions:
            base_weight = conf

            if 'TREND' in name and market_conditions.get('trend_strength', 0) > 0.6:
                base_weight *= 1.4

            if 'MEAN_REVERSION' in name and market_conditions.get('volatility', 0) > 0.7:
                base_weight *= 1.3

            if 'MOMENTUM' in name and market_conditions.get('momentum', 0) > 0.5:
                base_weight *= 1.2

            historical_perf = self.get_model_performance(name)
            base_weight *= (historical_perf * 0.5 + 0.5)

            weights[name] = min(base_weight, 1.0)

        return weights

    def analyze_market_conditions(self, df):
        conditions = {
            'trend_strength': abs(df['adx'].iloc[-1] / 100) if 'adx' in df.columns else 0.5,
            'volatility': df['atr_percent'].iloc[-1] if 'atr_percent' in df.columns else 0.5,
            'momentum': df['ret5'].iloc[-1] * 10 if 'ret5' in df.columns else 0,
            'market_regime': df['market_regime'].iloc[-1] if 'market_regime' in df.columns else 0
        }
        return conditions

    def weighted_voting(self, ml_predictions, tech_predictions, market_conditions):
        all_predictions = ml_predictions + tech_predictions

        if not all_predictions:
            return None, 0.0, "无预测", {}, {}

        weights = self.calculate_adaptive_weights(all_predictions, market_conditions)

        up_weight = 0.0
        down_weight = 0.0
        total_weight = 0.0

        ml_up = 0.0
        ml_down = 0.0
        ml_total = 0.0

        tech_up = 0.0
        tech_down = 0.0
        tech_total = 0.0

        vote_details = []
        for name, pred, conf in all_predictions:
            weight = weights.get(name, conf)
            total_weight += weight

            if 'ML_' in name or name in ['RF1', 'RF2', 'RF3', 'LGB1', 'LGB2', 'XGB1', 'XGB2', 'CAT1', 'CAT2',
                                         'ADA', 'GB', 'ET', 'HGB', 'SVM1', 'SVM2', 'KNN', 'MLP', 'LDA', 'QDA',
                                         'NB', 'ENSEMBLE']:
                ml_total += weight
                if pred == 1:
                    ml_up += weight
                    up_weight += weight
                else:
                    ml_down += weight
                    down_weight += weight
            else:
                tech_total += weight
                if pred == 1:
                    tech_up += weight
                    up_weight += weight
                else:
                    tech_down += weight
                    down_weight += weight

            vote_details.append(f"{name}:{'↑' if pred == 1 else '↓'}({conf:.2f})")

        ml_ratio = ml_up / ml_total if ml_total > 0 else 0
        tech_ratio = tech_up / tech_total if tech_total > 0 else 0

        if total_weight == 0:
            return None, 0.0, "权重为零", {'ml': 0.5, 'tech': 0.5}, {'ml': 0, 'tech': 0}

        vote_ratio = up_weight / total_weight

        if vote_ratio > 0.5:
            final_pred = 1
            final_conf = 2 * (vote_ratio - 0.5)
        else:
            final_pred = 0
            final_conf = 2 * (0.5 - vote_ratio)

        volatility_factor = 1 - market_conditions['volatility']
        final_conf *= volatility_factor

        vote_summary = f"{len(all_predictions)}模型: 涨{up_weight:.2f}/跌{down_weight:.2f} | ML:{ml_ratio:.2f} | Tech:{tech_ratio:.2f}"

        model_ratios = {'ml': ml_ratio, 'tech': tech_ratio}
        model_weights = {'ml': ml_total, 'tech': tech_total}

        return final_pred, min(max(final_conf, 0.0), 1.0), vote_summary, model_ratios, model_weights

    def calculate_model_consistency(self, predictions):
        if not predictions:
            return 0.0

        signals = [pred for _, pred, _ in predictions]
        if len(signals) == 0:
            return 0.0

        up_count = sum(1 for s in signals if s == 1)
        down_count = sum(1 for s in signals if s == 0)

        consistency = abs(up_count - down_count) / len(signals)
        return consistency


# ---------------- 完整的GUI应用程序 ----------------
class EnhancedBTCApp:
    def __init__(self, root):
        self.root = root
        root.title("BTC 10分钟预测 — 超增强版 (20+模型) - 修复版")
        root.geometry("1200x800")
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        # 字体
        self.default_font = ("微软雅黑", 10)
        self.title_font = ("微软雅黑", 12, "bold")
        self.big_font = ("微软雅黑", 14, "bold")
        self.huge_font = ("微软雅黑", 24, "bold")

        # State
        self.running = False
        self.queue = queue.Queue()
        self.thread = None

        # 模型管理器
        self.super_models = SuperModelCollection()
        self.super_tech_models = SuperTechnicalModels()
        self.smart_voter = SmartEnsembleVoter()

        # 模型开关变量
        self.model_vars = {}
        self.create_model_vars()

        # 初始化GUI
        self._init_gui()

        # 加载模型和配置
        self.load_all_models()
        self.load_config()

        # GUI循环
        self.root.after(500, self.process_queue)

    def create_model_vars(self):
        """创建模型开关变量"""
        ml_models = ['rf1', 'rf2', 'rf3', 'lgb1', 'lgb2', 'xgb1', 'xgb2',
                     'cat1', 'cat2', 'ada', 'gb', 'et', 'hgb', 'svm1', 'svm2',
                     'knn', 'mlp', 'lda', 'qda', 'nb', 'ensemble']

        for model in ml_models:
            self.model_vars[model] = tk.BooleanVar(value=model in ['rf1', 'ensemble'])

        tech_models = ['TREND_FOLLOW', 'MEAN_REVERSION', 'MOMENTUM', 'VOLUME',
                       'VOLATILITY', 'BREAKOUT', 'PATTERN', 'SENTIMENT']

        for model in tech_models:
            self.model_vars[model] = tk.BooleanVar(value=True)

        self.include_orderbook = tk.BooleanVar(value=False)
        self.include_oi = tk.BooleanVar(value=False)
        self.adaptive_voting = tk.BooleanVar(value=True)
        self.online_learning = tk.BooleanVar(value=ONLINE_LEARN)

    def _init_gui(self):
        """初始化GUI界面"""
        # 主框架
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill='both', expand=True, padx=10, pady=10)

        # 顶部面板
        top_frame = tk.LabelFrame(main_frame, text="实时预测", font=self.title_font)
        top_frame.pack(fill='x', pady=(0, 10))

        # 价格显示
        price_frame = tk.Frame(top_frame)
        price_frame.pack(side='left', fill='both', expand=True, padx=20, pady=10)
        tk.Label(price_frame, text="当前价格", font=self.default_font).pack()
        self.price_label = tk.Label(price_frame, text="-- USD", font=("Arial", 32, "bold"))
        self.price_label.pack(pady=(5, 0))

        # 预测显示
        pred_frame = tk.Frame(top_frame)
        pred_frame.pack(side='left', fill='both', expand=True, padx=20, pady=10)
        tk.Label(pred_frame, text="10分钟预测", font=self.default_font).pack()
        self.direction_label = tk.Label(pred_frame, text="等待预测...", font=("Arial", 28, "bold"), fg="gray")
        self.direction_label.pack(pady=(5, 0))

        # 置信度显示
        conf_frame = tk.Frame(top_frame)
        conf_frame.pack(side='left', fill='both', expand=True, padx=20, pady=10)
        tk.Label(conf_frame, text="置信度", font=self.default_font).pack()
        self.confidence_label = tk.Label(conf_frame, text="--", font=("Arial", 24), fg="blue")
        self.confidence_label.pack(pady=(5, 0))

        # 中间左侧 - 统计和状态
        mid_left = tk.LabelFrame(main_frame, text="统计信息", font=self.title_font)
        mid_left.pack(side='left', fill='both', expand=True, padx=(0, 5), pady=10)

        stats_grid = tk.Frame(mid_left)
        stats_grid.pack(fill='both', expand=True, padx=10, pady=10)

        # 统计行
        tk.Label(stats_grid, text="累计胜率", font=self.default_font).grid(row=0, column=0, sticky='w', pady=5)
        self.cum_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.cum_var, font=("Arial", 16)).grid(row=0, column=1, sticky='e', pady=5)

        tk.Label(stats_grid, text="最近50次", font=self.default_font).grid(row=1, column=0, sticky='w', pady=5)
        self.recent_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.recent_var, font=("Arial", 16)).grid(row=1, column=1, sticky='e', pady=5)

        tk.Label(stats_grid, text="连胜/连败", font=self.default_font).grid(row=2, column=0, sticky='w', pady=5)
        self.streak_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.streak_var, font=("Arial", 16)).grid(row=2, column=1, sticky='e', pady=5)

        tk.Label(stats_grid, text="总交易次数", font=self.default_font).grid(row=3, column=0, sticky='w', pady=5)
        self.total_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.total_var, font=("Arial", 16)).grid(row=3, column=1, sticky='e', pady=5)

        tk.Label(stats_grid, text="ML模型比例", font=self.default_font).grid(row=4, column=0, sticky='w', pady=5)
        self.ml_ratio_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.ml_ratio_var, font=("Arial", 14)).grid(row=4, column=1, sticky='e',
                                                                                      pady=5)

        tk.Label(stats_grid, text="技术模型比例", font=self.default_font).grid(row=5, column=0, sticky='w', pady=5)
        self.tech_ratio_var = tk.StringVar(value="—")
        tk.Label(stats_grid, textvariable=self.tech_ratio_var, font=("Arial", 14)).grid(row=5, column=1, sticky='e',
                                                                                        pady=5)

        # 市场状态
        status_frame = tk.Frame(mid_left)
        status_frame.pack(fill='x', padx=10, pady=10)
        tk.Label(status_frame, text="市场状态", font=self.title_font).pack(anchor='w')
        self.market_status_var = tk.StringVar(value="等待分析...")
        tk.Label(status_frame, textvariable=self.market_status_var, font=self.default_font).pack(anchor='w', pady=5)

        # 中间右侧 - 控制面板
        mid_right = tk.LabelFrame(main_frame, text="控制面板", font=self.title_font)
        mid_right.pack(side='right', fill='both', expand=True, padx=(5, 0), pady=10)

        # 控制按钮
        ctrl_frame = tk.Frame(mid_right)
        ctrl_frame.pack(fill='x', padx=10, pady=10)
        self.start_btn = tk.Button(ctrl_frame, text="▶ 开始预测", bg="#4CAF50", fg="white",
                                   font=self.big_font, command=self.start, width=15)
        self.start_btn.pack(side='left', padx=5)
        self.stop_btn = tk.Button(ctrl_frame, text="■ 停止", bg="#F44336", fg="white",
                                  font=self.big_font, command=self.stop, state='disabled', width=15)
        self.stop_btn.pack(side='left', padx=5)

        # 训练按钮
        train_frame = tk.Frame(mid_right)
        train_frame.pack(fill='x', padx=10, pady=5)
        tk.Button(train_frame, text="🚀 高级训练", command=self.advanced_train,
                  font=self.default_font, width=20).pack(side='left', padx=2)
        tk.Button(train_frame, text="⚡ 快速训练", command=self.quick_train,
                  font=self.default_font, width=20).pack(side='left', padx=2)

        # 数据源选项
        data_frame = tk.LabelFrame(mid_right, text="数据源", font=self.default_font)
        data_frame.pack(fill='x', padx=10, pady=10)
        tk.Checkbutton(data_frame, text="盘口数据 (Orderbook)",
                       variable=self.include_orderbook, font=self.default_font).pack(anchor='w', pady=2)
        tk.Checkbutton(data_frame, text="持仓量/资金费率 (OI/Funding)",
                       variable=self.include_oi, font=self.default_font).pack(anchor='w', pady=2)

        # 投票设置
        vote_frame = tk.LabelFrame(mid_right, text="投票设置", font=self.default_font)
        vote_frame.pack(fill='x', padx=10, pady=10)
        tk.Checkbutton(vote_frame, text="自适应权重投票",
                       variable=self.adaptive_voting, font=self.default_font).pack(anchor='w', pady=2)
        tk.Checkbutton(vote_frame, text="在线学习",
                       variable=self.online_learning, font=self.default_font).pack(anchor='w', pady=2)

        # 倒计时显示
        countdown_frame = tk.Frame(mid_right)
        countdown_frame.pack(fill='x', padx=10, pady=10)
        tk.Label(countdown_frame, text="倒计时", font=self.title_font).pack()
        self.count_var = tk.StringVar(value="10:00")
        tk.Label(countdown_frame, textvariable=self.count_var,
                 font=("Arial", 36, "bold"), fg="blue").pack()

        # 价格显示
        price_info_frame = tk.Frame(mid_right)
        price_info_frame.pack(fill='x', padx=10, pady=10)
        tk.Label(price_info_frame, text="开始价", font=self.default_font).grid(row=0, column=0, sticky='w')
        self.start_price_var = tk.StringVar(value="—")
        tk.Label(price_info_frame, textvariable=self.start_price_var,
                 font=("Arial", 14)).grid(row=0, column=1, sticky='e')
        tk.Label(price_info_frame, text="结束价", font=self.default_font).grid(row=1, column=0, sticky='w', pady=5)
        self.end_price_var = tk.StringVar(value="—")
        tk.Label(price_info_frame, textvariable=self.end_price_var,
                 font=("Arial", 14)).grid(row=1, column=1, sticky='e', pady=5)

        # 底部 - 模型选择和日志
        bottom_frame = tk.Frame(main_frame)
        bottom_frame.pack(fill='both', expand=True, pady=(10, 0))

        # 左侧 - 模型选择
        model_frame = tk.LabelFrame(bottom_frame, text="模型选择 (20+模型)", font=self.title_font)
        model_frame.pack(side='left', fill='both', expand=True, padx=(0, 5))

        # 创建可滚动区域
        model_canvas = tk.Canvas(model_frame)
        scrollbar = tk.Scrollbar(model_frame, orient="vertical", command=model_canvas.yview)
        scrollable_frame = tk.Frame(model_canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: model_canvas.configure(scrollregion=model_canvas.bbox("all"))
        )

        model_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        model_canvas.configure(yscrollcommand=scrollbar.set)

        # ML模型组
        ml_frame = tk.LabelFrame(scrollable_frame, text="机器学习模型", font=self.default_font)
        ml_frame.pack(fill='x', padx=10, pady=5)

        ml_models_groups = [
            ['rf1', 'rf2', 'rf3'],
            ['lgb1', 'lgb2'],
            ['xgb1', 'xgb2'],
            ['cat1', 'cat2'],
            ['ada', 'gb', 'et', 'hgb'],
            ['svm1', 'svm2', 'knn', 'mlp'],
            ['lda', 'qda', 'nb', 'ensemble']
        ]

        row_idx = 0
        for group in ml_models_groups:
            frame = tk.Frame(ml_frame)
            frame.grid(row=row_idx, column=0, columnspan=2, sticky='w', pady=2)
            for model in group:
                if model in self.model_vars:
                    cb = tk.Checkbutton(frame, text=model.upper(),
                                        variable=self.model_vars[model],
                                        font=self.default_font)
                    cb.pack(side='left', padx=5)
            row_idx += 1

        # 技术指标模型组
        tech_frame = tk.LabelFrame(scrollable_frame, text="技术指标模型", font=self.default_font)
        tech_frame.pack(fill='x', padx=10, pady=5)

        tech_col1 = ['TREND_FOLLOW', 'MEAN_REVERSION', 'MOMENTUM', 'VOLUME']
        tech_col2 = ['VOLATILITY', 'BREAKOUT', 'PATTERN', 'SENTIMENT']

        for col, models in enumerate([tech_col1, tech_col2]):
            frame = tk.Frame(tech_frame)
            frame.grid(row=0, column=col, padx=10, pady=5)
            for model in models:
                if model in self.model_vars:
                    cb = tk.Checkbutton(frame, text=model.replace('_', ' '),
                                        variable=self.model_vars[model],
                                        font=self.default_font)
                    cb.pack(anchor='w', pady=2)

        # 模型控制按钮
        model_btn_frame = tk.Frame(scrollable_frame)
        model_btn_frame.pack(fill='x', padx=10, pady=10)
        tk.Button(model_btn_frame, text="全选", command=self.select_all_models,
                  font=self.default_font).pack(side='left', padx=5)
        tk.Button(model_btn_frame, text="全不选", command=self.deselect_all_models,
                  font=self.default_font).pack(side='left', padx=5)
        tk.Button(model_btn_frame, text="仅ML模型", command=self.select_ml_only,
                  font=self.default_font).pack(side='left', padx=5)
        tk.Button(model_btn_frame, text="仅技术模型", command=self.select_tech_only,
                  font=self.default_font).pack(side='left', padx=5)

        model_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # 右侧 - 日志显示
        log_frame = tk.LabelFrame(bottom_frame, text="系统日志", font=self.title_font)
        log_frame.pack(side='right', fill='both', expand=True, padx=(5, 0))
        self.log_text = scrolledtext.ScrolledText(log_frame, state='disabled',
                                                  height=15, font=("Courier New", 9))
        self.log_text.pack(fill='both', expand=True, padx=10, pady=10)

        # 日志控制
        log_ctrl_frame = tk.Frame(log_frame)
        log_ctrl_frame.pack(fill='x', padx=10, pady=(0, 10))
        tk.Button(log_ctrl_frame, text="清空日志", command=self.clear_log,
                  font=self.default_font).pack(side='left', padx=5)
        tk.Button(log_ctrl_frame, text="导出日志", command=self.export_log,
                  font=self.default_font).pack(side='left', padx=5)
        tk.Button(log_ctrl_frame, text="保存配置", command=self.save_config,
                  font=self.default_font).pack(side='left', padx=5)

    def select_all_models(self):
        for var in self.model_vars.values():
            var.set(True)

    def deselect_all_models(self):
        for var in self.model_vars.values():
            var.set(False)

    def select_ml_only(self):
        self.deselect_all_models()
        ml_keys = ['rf1', 'rf2', 'rf3', 'lgb1', 'lgb2', 'xgb1', 'xgb2',
                   'cat1', 'cat2', 'ada', 'gb', 'et', 'hgb', 'svm1', 'svm2',
                   'knn', 'mlp', 'lda', 'qda', 'nb', 'ensemble']
        for key in ml_keys:
            if key in self.model_vars:
                self.model_vars[key].set(True)

    def select_tech_only(self):
        self.deselect_all_models()
        tech_keys = ['TREND_FOLLOW', 'MEAN_REVERSION', 'MOMENTUM', 'VOLUME',
                     'VOLATILITY', 'BREAKOUT', 'PATTERN', 'SENTIMENT']
        for key in tech_keys:
            if key in self.model_vars:
                self.model_vars[key].set(True)

    def save_config(self):
        config = {
            'models': {name: var.get() for name, var in self.model_vars.items()},
            'include_orderbook': self.include_orderbook.get(),
            'include_oi': self.include_oi.get(),
            'adaptive_voting': self.adaptive_voting.get(),
            'online_learning': self.online_learning.get()
        }
        try:
            with open('btc_predictor_config.pkl', 'wb') as f:
                pickle.dump(config, f)
            self.log("配置已保存")
        except Exception as e:
            self.log(f"保存配置失败: {str(e)}")

    def load_config(self):
        try:
            if os.path.exists('btc_predictor_config.pkl'):
                with open('btc_predictor_config.pkl', 'rb') as f:
                    config = pickle.load(f)
                for name, value in config.get('models', {}).items():
                    if name in self.model_vars:
                        self.model_vars[name].set(value)
                self.include_orderbook.set(config.get('include_orderbook', False))
                self.include_oi.set(config.get('include_oi', False))
                self.adaptive_voting.set(config.get('adaptive_voting', True))
                self.online_learning.set(config.get('online_learning', ONLINE_LEARN))
                self.log("配置已加载")
        except Exception as e:
            self.log(f"加载配置失败: {str(e)}")

    def clear_log(self):
        self.log_text.configure(state='normal')
        self.log_text.delete(1.0, tk.END)
        self.log_text.configure(state='disabled')

    def log(self, msg, newline=True):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        text = f"[{timestamp}] {msg}"
        print(text)
        self.queue.put(('log', text))

    def update_price_display(self, price, pred, conf):
        self.queue.put(('price', (price, pred, conf)))

    def process_queue(self):
        try:
            while not self.queue.empty():
                typ, payload = self.queue.get_nowait()
                if typ == 'log':
                    self.log_text.configure(state='normal')
                    self.log_text.insert('end', payload + "\n")
                    self.log_text.yview('end')
                    self.log_text.configure(state='disabled')
                elif typ == 'price':
                    price, pred, conf = payload
                    self.price_label.config(text=f"{price:,.2f} USD")
                    if pred is None:
                        self.direction_label.config(text="等待预测...", fg="gray")
                        self.confidence_label.config(text="--", fg="gray")
                    else:
                        if pred == 1:
                            self.direction_label.config(text="预测：上涨 📈", fg="green")
                        else:
                            self.direction_label.config(text="预测：下跌 📉", fg="red")
                        self.confidence_label.config(text=f"{conf:.1%}")
                        if conf > 0.75:
                            self.confidence_label.config(fg="dark green")
                        elif conf > 0.65:
                            self.confidence_label.config(fg="blue")
                        elif conf > 0.55:
                            self.confidence_label.config(fg="orange")
                        else:
                            self.confidence_label.config(fg="red")
                elif typ == 'stats':
                    cum, recent50, streak, total = payload
                    self.cum_var.set(f"{cum:.1f}%" if not math.isnan(cum) else "—")
                    self.recent_var.set(f"{recent50:.1f}%" if not math.isnan(recent50) else "—")
                    self.streak_var.set(streak)
                    self.total_var.set(str(total))
                elif typ == 'model_ratios':
                    ml_ratio, tech_ratio = payload
                    self.ml_ratio_var.set(f"{ml_ratio:.1%}" if ml_ratio is not None else "—")
                    self.tech_ratio_var.set(f"{tech_ratio:.1%}" if tech_ratio is not None else "—")
                elif typ == 'market_status':
                    status, volatility = payload
                    self.market_status_var.set(status)
                elif typ == 'count':
                    self.count_var.set(payload)
                elif typ == 'start_end':
                    s, e = payload
                    self.start_price_var.set(f"{s:,.2f}" if not math.isnan(s) else "—")
                    self.end_price_var.set(f"{e:,.2f}" if not math.isnan(e) else "—")
        except Exception as e:
            print("process_queue error:", e)
        finally:
            self.root.after(500, self.process_queue)

    def start(self):
        if self.running:
            return
        self.running = True
        self.start_btn.config(state='disabled')
        self.stop_btn.config(state='normal')
        self.thread = threading.Thread(target=self.run_loop, daemon=True)
        self.thread.start()
        self.log("开始预测循环 - 超增强版 (20+模型)")

    def stop(self):
        if not self.running:
            return
        self.running = False
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.log("停止中...")

    def on_close(self):
        if messagebox.askokcancel("退出", "确定退出程序？"):
            self.running = False
            self.save_config()
            self.root.destroy()

    def export_log(self):
        if os.path.exists(LOG_CSV):
            path = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            if path:
                try:
                    import shutil
                    if path.endswith('.csv'):
                        shutil.copy(LOG_CSV, path)
                    elif path.endswith('.xlsx'):
                        df = pd.read_csv(LOG_CSV)
                        df.to_excel(path, index=False)
                    messagebox.showinfo("导出", f"已导出到 {path}")
                except Exception as e:
                    messagebox.showerror("导出失败", str(e))
        else:
            messagebox.showinfo("导出", "无日志文件")

    def advanced_train(self):
        if messagebox.askyesno("确认", "高级训练将训练20+个模型，可能需要较长时间。继续吗？"):
            thr = threading.Thread(target=self._advanced_train, daemon=True)
            thr.start()

    def quick_train(self):
        thr = threading.Thread(target=self._quick_train, daemon=True)
        thr.start()

    def load_all_models(self):
        self.log("加载模型中...")
        loaded_count = 0
        for name, path in MODEL_FILES.items():
            try:
                if os.path.exists(path):
                    obj = load_model(path)
                    if obj:
                        self.super_models.models[name] = obj['model']
                        if 'scaler' in obj:
                            self.super_models.scalers[name] = obj['scaler']
                        loaded_count += 1
            except Exception as e:
                self.log(f"加载模型 {name} 失败: {str(e)[:50]}")
        self.log(f"已加载 {loaded_count} 个模型")

    def save_model(self, path, model, features, scaler):
        obj = {'model': model, 'features': features, 'scaler': scaler}
        with open(path, 'wb') as f:
            pickle.dump(obj, f)

    def _advanced_train(self):
        self.log("🚀 开始高级训练 - 训练20+模型...")
        try:
            df_raw = get_klines_multi(SYMBOL, INTERVAL, DATA_LIMIT * 2)
            df = add_features(df_raw, symbol=SYMBOL,
                              include_orderbook=self.include_orderbook.get(),
                              include_oi=self.include_oi.get())
            df = create_label(df)

            if len(df) < MIN_TRAIN_SAMPLES * 2:
                self.log("样本不足，训练取消")
                return

            feature_cols = []
            for col in FEATURE_COLS_BASE:
                if col in df.columns:
                    feature_cols.append(col)

            if self.include_orderbook.get():
                for col in ['orderbook_imbalance', 'orderbook_pressure']:
                    if col in df.columns:
                        feature_cols.append(col)

            if self.include_oi.get():
                for col in ['open_interest', 'funding_rate']:
                    if col in df.columns:
                        feature_cols.append(col)

            self.log(f"使用 {len(feature_cols)} 个特征进行训练")

            X = df[feature_cols].astype(float).values
            y = df['label'].astype(int).values

            self.super_models.create_all_models()
            trained_models, performances, scaler, features = self.super_models.train_models(X, y, feature_cols)

            for name, model in trained_models.items():
                if name in MODEL_FILES:
                    try:
                        self.save_model(MODEL_FILES[name], model, features, scaler)
                    except Exception as e:
                        self.log(f"保存模型 {name} 失败: {str(e)[:50]}")

            self.log("=" * 60)
            self.log("训练完成总结:")
            self.log("=" * 60)

            for name, perf in sorted(performances.items(), key=lambda x: x[1]['score'], reverse=True):
                self.log(f"{name:10s}: 准确率={perf['accuracy']:.4f}, AUC={perf['auc']:.4f}, "
                         f"F1={perf['f1']:.4f}, 综合={perf['score']:.4f}")

            self.super_models.models = trained_models
            self.super_models.model_performance = performances

            best_model = max(performances.items(), key=lambda x: x[1]['score'])[0]
            self.log("=" * 60)
            self.log(f"共训练 {len(trained_models)} 个模型")
            self.log(f"最佳模型: {best_model} (综合评分: {performances[best_model]['score']:.4f})")
            self.log("=" * 60)

        except Exception as e:
            self.log(f"高级训练异常: {str(e)}")
            import traceback
            traceback.print_exc()

    def _quick_train(self):
        self.log("⚡ 开始快速训练...")
        try:
            df_raw = get_klines_multi(SYMBOL, INTERVAL, DATA_LIMIT)
            df = add_features(df_raw, symbol=SYMBOL, include_orderbook=False, include_oi=False)
            df = create_label(df)

            if len(df) < MIN_TRAIN_SAMPLES:
                self.log("样本不足，训练取消")
                return

            feature_cols = []
            basic_features = FEATURE_COLS_BASE[:30]
            for col in basic_features:
                if col in df.columns:
                    feature_cols.append(col)

            X = df[feature_cols].astype(float).values
            y = df['label'].astype(int).values

            # 只训练核心模型
            key_models = {}
            key_models['rf1'] = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

            if LGB_AVAILABLE:
                key_models['lgb1'] = LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)

            if XGB_AVAILABLE:
                try:
                    key_models['xgb1'] = XGBClassifier(n_estimators=100, random_state=42)
                except:
                    pass

            key_models = {k: v for k, v in key_models.items() if v is not None}

            scaler = RobustScaler().fit(X)
            X_scaled = scaler.transform(X)

            performances = {}
            trained_models = {}

            for name, model in key_models.items():
                try:
                    tscv = TimeSeriesSplit(n_splits=3)
                    scores = []
                    for train_idx, val_idx in tscv.split(X_scaled):
                        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                        y_train, y_val = y[train_idx], y[val_idx]
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_val)
                        scores.append(accuracy_score(y_val, y_pred))
                    avg_score = np.mean(scores)
                    model.fit(X_scaled, y)
                    trained_models[name] = model
                    performances[name] = avg_score
                    self.log(f"{name}: 准确率={avg_score:.4f}")
                except Exception as e:
                    self.log(f"训练模型 {name} 失败: {str(e)[:50]}")

            if len(trained_models) >= 2:
                estimators = [(name, model) for name, model in trained_models.items()]
                ensemble = VotingClassifier(estimators=estimators, voting='soft', n_jobs=-1)
                ensemble.fit(X_scaled, y)
                trained_models['ensemble'] = ensemble
                y_pred = ensemble.predict(X_scaled[-100:])
                ensemble_score = accuracy_score(y[-100:], y_pred)
                performances['ensemble'] = ensemble_score
                self.log(f"集成模型: 准确率={ensemble_score:.4f}")

            for name, model in trained_models.items():
                if name in MODEL_FILES:
                    try:
                        self.save_model(MODEL_FILES[name], model, feature_cols, scaler)
                    except Exception as e:
                        self.log(f"保存模型 {name} 失败: {str(e)[:50]}")

            self.log(f"快速训练完成，共训练 {len(trained_models)} 个模型")

        except Exception as e:
            self.log(f"快速训练异常: {str(e)}")
            import traceback
            traceback.print_exc()

    def run_loop(self):
        round_idx = 0
        while self.running:
            try:
                start_time = time.time()

                try:
                    df_raw = get_klines_multi(SYMBOL, INTERVAL, DATA_LIMIT)
                except Exception as e:
                    self.log(f"获取K线失败: {str(e)}")
                    time.sleep(5)
                    continue

                df = add_features(df_raw, symbol=SYMBOL,
                                  include_orderbook=self.include_orderbook.get(),
                                  include_oi=self.include_oi.get())
                df = create_label(df)

                if len(df) < MIN_TRAIN_SAMPLES:
                    self.log("样本太少，等待补齐...")
                    time.sleep(5)
                    continue

                market_analysis = self.smart_voter.analyze_market_conditions(df)
                regime = market_analysis.get('market_regime', 0)
                if regime > 0:
                    status = f"上涨趋势 ({abs(regime)}级)"
                elif regime < 0:
                    status = f"下跌趋势 ({abs(regime)}级)"
                else:
                    status = "震荡整理"

                volatility = market_analysis.get('volatility', 0)
                vol_status = f"{volatility:.2%}"
                self.queue.put(('market_status', (status, vol_status)))

                feat_cols = []
                for col in FEATURE_COLS_BASE:
                    if col in df.columns:
                        feat_cols.append(col)

                if self.include_orderbook.get():
                    for col in ['orderbook_imbalance', 'orderbook_pressure']:
                        if col in df.columns:
                            feat_cols.append(col)

                if self.include_oi.get():
                    for col in ['open_interest', 'funding_rate']:
                        if col in df.columns:
                            feat_cols.append(col)

                all_ml_predictions = []
                all_tech_predictions = []

                for name, model in self.super_models.models.items():
                    if name not in self.model_vars or not self.model_vars[name].get():
                        continue
                    try:
                        if name in self.super_models.scalers:
                            scaler = self.super_models.scalers[name]
                        else:
                            scaler = RobustScaler()
                            available_features = [f for f in feat_cols if f in df.columns]
                            if len(available_features) > 10:
                                X_sample = df[available_features].values[-100:]
                                scaler.fit(X_sample)
                                self.super_models.scalers[name] = scaler

                        available_features = [f for f in feat_cols if f in df.columns]
                        if len(available_features) < len(feat_cols) * 0.5:
                            continue
                        expected_features = getattr(scaler, 'n_features_in_', len(available_features))

                        if expected_features == 5:
                            # 如果旧模型只需要5个特征，强制只给它5个
                            X_current = df[['open', 'high', 'low', 'close', 'volume']].iloc[-1:].values
                        else:
                            # 否则给它全部特征
                            X_current = df[available_features].iloc[-1:].values

                        # CatBoost需要特殊处理
                        if 'cat' in name and CATBOOST_AVAILABLE:
                            try:
                                pred = model.predict(X_current)[0]
                                if hasattr(model, "predict_proba"):
                                    proba = model.predict_proba(X_current)[0]
                                    conf = float(max(proba))
                                else:
                                    conf = 0.7
                                all_ml_predictions.append((name.upper(), int(pred), conf))
                            except:
                                continue
                        elif hasattr(model, "predict_proba"):
                            try:
                                proba = model.predict_proba(X_current)[0]
                                pred = int(np.argmax(proba))
                                conf = float(max(proba))
                                all_ml_predictions.append((name.upper(), pred, conf))
                            except:
                                pred = model.predict(X_current)[0]
                                all_ml_predictions.append((name.upper(), int(pred), 0.6))
                        else:
                            pred = model.predict(X_current)[0]
                            all_ml_predictions.append((name.upper(), int(pred), 0.6))
                    except Exception as e:
                        self.log(f"模型 {name} 预测失败: {str(e)[:50]}")
                        continue

                if any(self.model_vars[m].get() for m in ['TREND_FOLLOW', 'MEAN_REVERSION', 'MOMENTUM',
                                                          'VOLUME', 'VOLATILITY', 'BREAKOUT', 'PATTERN', 'SENTIMENT']):
                    tech_predictions = self.super_tech_models.get_all_predictions(df)
                    for name, signal, conf in tech_predictions:
                        if name in self.model_vars and self.model_vars[name].get():
                            all_tech_predictions.append((name, signal, conf))

                if all_ml_predictions or all_tech_predictions:
                    final_pred, final_conf, vote_summary, model_ratios, model_weights = self.smart_voter.weighted_voting(
                        all_ml_predictions, all_tech_predictions, market_analysis
                    )

                    consistency = self.smart_voter.calculate_model_consistency(
                        all_ml_predictions + all_tech_predictions)
                    self.queue.put(('model_ratios', (model_ratios['ml'], model_ratios['tech'])))
                    self.log(f"第{round_idx + 1}轮 | 一致性: {consistency:.3f} | {vote_summary}")

                    if consistency > 0.7:
                        final_conf = min(final_conf * 1.2, 1.0)
                else:
                    final_pred = None
                    final_conf = 0.0
                    self.log(f"第{round_idx + 1}轮 | 无模型可用，跳过")

                start_price = get_realtime_price_multi(SYMBOL)
                if math.isnan(start_price):
                    self.log("无法获取开始实时价格，跳过本轮")
                    time.sleep(3)
                    continue

                self.update_price_display(start_price, final_pred, final_conf)

                df_log_existing = pd.read_csv(LOG_CSV) if os.path.exists(LOG_CSV) else pd.DataFrame()
                cum, recent50, wins, total = compute_winrates(df_log_existing)
                streak_text = self._calc_streak_text(df_log_existing)
                self.queue.put(('stats', (cum, recent50, streak_text, total)))

                if final_pred is None or final_conf < CONF_THRESHOLD:
                    self.log(f"置信度不足（{final_conf:.3f}），本轮跳过记录")
                    log_prediction(start_price, -1, -1, 'low_conf', final_conf)
                    time.sleep(REFRESH_INTERVAL)
                    round_idx += 1
                    continue

                end_ts = time.time() + COUNTDOWN_SECONDS
                cur_price = start_price
                while time.time() < end_ts and self.running:
                    now = time.time()
                    rem = int(end_ts - now)
                    m = rem // 60;
                    s = rem % 60
                    self.queue.put(('count', f"{m:02d}:{s:02d}"))
                    if rem % REFRESH_INTERVAL == 0:
                        p = get_realtime_price_multi(SYMBOL)
                        if not math.isnan(p):
                            cur_price = p
                    time.sleep(1)

                final_price = get_realtime_price_multi(SYMBOL)
                if math.isnan(final_price):
                    self.log("无法获取结束价格，记录为跳过")
                    log_prediction(start_price, -1, -1, 'no_final_price', final_conf)
                    round_idx += 1
                    time.sleep(REFRESH_INTERVAL)
                    continue

                actual = int(final_price > start_price)
                correct = (final_pred == actual)

                self.log(
                    f"开始价 {start_price:.2f} | 结束价 {final_price:.2f} | 实际 {'涨' if actual == 1 else '跌'} | 预测 {'正确' if correct else '错误'} | conf={final_conf:.3f}")

                df_log = log_prediction(start_price, final_pred, actual, 'auto', final_conf)

                for name, _, _ in all_ml_predictions + all_tech_predictions:
                    self.smart_voter.update_model_performance(name, correct)

                cum, recent50, wins, total = compute_winrates(df_log)
                streak_text = self._calc_streak_text(df_log)
                self.queue.put(('stats', (cum, recent50, streak_text, total)))
                self.queue.put(('start_end', (start_price, final_price)))

                consec_fail = self._consecutive_fail_count(df_log)
                if consec_fail >= CONSECUTIVE_FAIL_SWITCH:
                    self.log(f"检测到连续失败 {consec_fail} 次，短暂暂停在线学习")
                    time.sleep(60)
                    self.log("恢复运行")

                round_idx += 1

                if round_idx % RETRAIN_EVERY == 0 and self.online_learning.get():
                    self.log(f"第{round_idx}轮，触发在线学习")
                    self._online_learn(df)

                elapsed = time.time() - start_time
                to_wait = max(REFRESH_INTERVAL - elapsed, 1)
                time.sleep(to_wait)

            except Exception as e:
                self.log(f"主循环异常: {str(e)}")
                import traceback
                traceback.print_exc()
                time.sleep(3)

    def _online_learn(self, df):
        """
        重写后的在线学习逻辑：
        1. 确保特征数量与预测循环严格一致
        2. 训练完成后，彻底替换旧模型，防止维度冲突
        """
        try:
            self.log("开始在线学习 (维度对齐版)...")

            # 1. 重新生成特征，确保 include_orderbook 等开关与当前界面设置同步
            df_train = add_features(
                df.copy(),
                symbol=SYMBOL,
                include_orderbook=self.include_orderbook.get(),
                include_oi=self.include_oi.get()
            )
            df_train = create_label(df_train).dropna()

            if len(df_train) < MIN_TRAIN_SAMPLES:
                self.log(f"在线学习失败：有效样本不足 ({len(df_train)})")
                return

            # 2. 确定本次训练的特征列名单
            # 排除掉 label、time 等非特征列
            exclude_cols = ['label', 'target', 'time', 'open_time', 'close_time']
            current_feat_cols = [c for c in df_train.columns if c not in exclude_cols]

            # 记录到全局，供预测循环 (run_loop) 使用
            self.last_train_cols = current_feat_cols
            self.log(f"当前训练维度: {len(current_feat_cols)} 特征")

            # 3. 准备数据
            X = df_train[current_feat_cols].values
            y = df_train['label'].values

            # 4. 训练新模型（这里建议只训练几个核心快模型，保证速度）
            from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
            import lightgbm as lgb

            new_models = {}

            # 训练 RF
            rf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1)
            rf.fit(X, y)
            new_models['rf_online'] = rf

            # 训练 ET
            et = ExtraTreesClassifier(n_estimators=50, n_jobs=-1)
            et.fit(X, y)
            new_models['et_online'] = et

            # 5. 【关键修复】彻底替换 super_models 中的模型列表
            # 不要用 .update()，而是直接重新赋值，扔掉旧维度的模型
            self.super_models.models = new_models

            # 6. 更新 Scaler (非常重要！Scaler也必须匹配新维度)
            from sklearn.preprocessing import RobustScaler
            new_scaler = RobustScaler()
            new_scaler.fit(X)
            self.super_models.scaler = new_scaler

            self.log(f"在线学习完成，已替换为 {len(new_models)} 个新维度模型")

        except Exception as e:
            self.log(f"在线学习过程出错: {str(e)}")
            import traceback
            self.log(traceback.format_exc())

    # def _online_learn(self, df):
    #     try:
    #         if len(df) < MIN_TRAIN_SAMPLES * 1.5:
    #             return
    #         self.log("开始在线学习...")
    #         recent_df = df.tail(MIN_TRAIN_SAMPLES * 2)
    #         feature_cols = []
    #         for col in FEATURE_COLS_BASE:
    #             if col in recent_df.columns:
    #                 feature_cols.append(col)
    #         X = recent_df[feature_cols].values
    #         y = recent_df['label'].values
    #         scaler = RobustScaler().fit(X)
    #         Xs = scaler.transform(X)
    #         enabled_models = []
    #         for name, model in self.super_models.models.items():
    #             if name in self.model_vars and self.model_vars[name].get() and name != 'ensemble':
    #                 # 排除CatBoost模型（与sklearn VotingClassifier不兼容）
    #                 if 'cat' in name:
    #                     continue
    #                 enabled_models.append((name, model))
    #         if len(enabled_models) >= 2:
    #             ensemble_model = VotingClassifier(estimators=enabled_models, voting='soft', n_jobs=-1)
    #             ensemble_model.fit(Xs, y)
    #             if 'ensemble' in MODEL_FILES:
    #                 self.save_model(MODEL_FILES['ensemble'], ensemble_model, feature_cols, scaler)
    #                 self.super_models.models['ensemble'] = ensemble_model
    #                 self.super_models.scalers['ensemble'] = scaler
    #                 self.log("在线学习完成")
    #     except Exception as e:
    #         self.log(f"在线学习失败: {str(e)}")

    def _calc_streak_text(self, df_log):
        if df_log is None or df_log.empty:
            return "—"
        valid_data = df_log[(df_log['actual'] != -1) & (df_log['correct'].notna())]
        if valid_data.empty:
            return "—"
        arr = valid_data['correct'].astype(int).values
        if len(arr) == 0:
            return "—"
        current_streak = 0
        latest_result = arr[-1]
        for i in range(len(arr) - 1, -1, -1):
            if arr[i] == latest_result:
                current_streak += 1
            else:
                break
        if latest_result == 1:
            return f"{current_streak} 连胜"
        else:
            return f"{current_streak} 连败"

    def _consecutive_fail_count(self, df_log):
        if df_log is None or df_log.empty:
            return 0
        valid_data = df_log[(df_log['actual'] != -1) & (df_log['correct'].notna())]
        if valid_data.empty:
            return 0
        arr = valid_data['correct'].astype(int).values
        cnt = 0
        for i in range(len(arr) - 1, -1, -1):
            if arr[i] == 0:
                cnt += 1
            else:
                break
        return cnt


# 辅助函数
def load_model(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None


def log_prediction(start_price, predicted, actual, regime, conf):
    new_row = {
        "time": datetime.now(),
        "start_price": start_price,
        "predicted": int(predicted) if predicted is not None else -1,
        "actual": int(actual) if actual is not None else -1,
        "correct": int(predicted == actual) if predicted is not None and actual is not None else np.nan,
        "regime": regime,
        "conf": float(conf) if conf is not None else np.nan
    }
    os.makedirs(os.path.dirname(LOG_CSV) if os.path.dirname(LOG_CSV) else '.', exist_ok=True)
    if os.path.exists(LOG_CSV):
        df = pd.read_csv(LOG_CSV)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        df = pd.DataFrame([new_row])
    df.to_csv(LOG_CSV, index=False)
    try:
        df.to_excel(LOG_XLSX, index=False)
    except Exception:
        pass
    return df


def compute_winrates(df):
    if df is None or df.empty:
        return float('nan'), float('nan'), 0, 0
    valid_data = df[(df['actual'] != -1) & (df['correct'].notna())]
    if valid_data.empty:
        return float('nan'), float('nan'), 0, 0
    cum = valid_data['correct'].mean() * 100
    recent50 = valid_data['correct'].tail(50).mean() * 100
    wins = int(valid_data['correct'].sum())
    total = int(valid_data['correct'].shape[0])
    return cum, recent50, wins, total


def main():
    root = tk.Tk()
    app = EnhancedBTCApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()


# ================== V4 扩展开始 ==================

# --- 扩展 SmartEnsembleVoter ---
class SmartEnsembleVoter(SmartEnsembleVoter):
    def __init__(self):
        super().__init__()
        self.min_samples = 20
        self.min_winrate = 0.55
        self.max_history = 100

    def update_model_result(self, model_name, correct: bool):
        self.model_history.setdefault(model_name, [])
        self.model_history[model_name].append(1 if correct else 0)
        if len(self.model_history[model_name]) > self.max_history:
            self.model_history[model_name] = self.model_history[model_name][-self.max_history:]

    def get_dynamic_top_k(self, market_conditions):
        trend = market_conditions.get('trend_strength', 0.5)
        volatility = market_conditions.get('volatility', 0.5)
        regime = market_conditions.get('market_regime', 0)

        if volatility > 0.8:
            top_k = 3
        elif abs(regime) >= 2:
            top_k = 4
        else:
            top_k = 5

        if abs(regime) >= 2:
            preferred = ['XGB', 'LGB', 'TREND', 'MOMENTUM']
        elif volatility > 0.8:
            preferred = ['LGB', 'HGB', 'VOLATILITY']
        else:
            preferred = ['RF', 'MEAN', 'ENSEMBLE']

        scored = []
        for name, hist in self.model_history.items():
            if len(hist) >= self.min_samples:
                winrate = sum(hist[-self.min_samples:]) / self.min_samples
                if winrate >= self.min_winrate:
                    score = winrate
                    for p in preferred:
                        if p in name.upper():
                            score += 0.05
                    scored.append((name, score, winrate))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# ================== GUI 扩展 ==================
# 在 EnhancedBTCApp._init_gui() 中加入：
#
# pool_frame = tk.LabelFrame(mid_left, text="当前 Top 模型池", font=self.title_font)
# pool_frame.pack(fill='x', padx=10, pady=10)
# self.model_pool_var = tk.StringVar(value="等待模型评估...")
# tk.Label(pool_frame, textvariable=self.model_pool_var,
#          font=("Consolas", 10), justify="left").pack(anchor='w')
#
# 并在 process_queue 中加入：
#
# elif typ == 'model_pool':
#     self.model_pool_var.set(payload)
#
# ================== 预测流程接入 ==================
# 在 run_loop / predict 位置：
#
# market_conditions = self.smart_voter.analyze_market_conditions(df)
# top_models = self.smart_voter.get_dynamic_top_k(market_conditions)
#
# 并将 top_models 用于 ml_predictions
#
# ================== V4 扩展结束 ==================


# ============================================================
# ======================= V5 扩展 ============================
# 趋势接管系统（Trend Override System）
# ============================================================

def is_strong_trend(df):
    """判断是否为强单边趋势行情"""
    try:
        adx = df['ADX'].iloc[-1]
        ema20 = df['EMA_20']
        ema50 = df['EMA_50']

        slope = (ema20.iloc[-1] - ema20.iloc[-5]) / ema20.iloc[-5]
        pullback = (
                           df['close'].iloc[-1] - df['low'].rolling(20).min().iloc[-1]
                   ) / df['close'].iloc[-1]

        if adx > 30 and abs(slope) > 0.0015 and pullback < 0.02:
            return True, slope
    except Exception:
        pass
    return False, 0.0

    # ========= 在预测主流程中使用（示意，已对接 V4 架构） =========
    #
    is_trend, slope = is_strong_trend(df)

    if is_trend:
        direction = 1 if df['EMA_20'].iloc[-1] > df['EMA_50'].iloc[-1] else 0
        final_pred = direction
        final_conf = min(0.9, 0.7 + abs(slope) * 100)
        strategy_used = "TREND_OVERRIDE"
    else:
        final_pred, final_conf, summary, ratios, weights = (
            self.smart_voter.weighted_voting(
                ml_predictions,
                tech_predictions,
                market_conditions
            )
        )
        strategy_used = "ENSEMBLE"
        #
        # ========= 趋势策略不参与模型输赢统计 =========
        #
        if strategy_used != "TREND_OVERRIDE":
            self.smart_voter.update_model_result(model_name, correct)

            # ========= GUI 可显示当前策略 =========

            self.queue.put(('strategy', strategy_used))

    # 并在 GUI 中新增：

    self.strategy_var = tk.StringVar(value="策略: 等待")
    tk.Label(info_frame, textvariable=self.strategy_var).pack()


# 在 process_queue():
# elif typ == 'strategy':
#     self.strategy_var.set(f"策略: {payload}")

# ============================================================


# ============================================================
# ======================= V6 扩展 ============================
# 趋势结束确认 + 持仓延续 + 仓位建议系统
# ============================================================

def is_trend_ending(df):
    """判断趋势是否进入衰竭/结束阶段"""
    try:
        # EMA 失速
        ema20 = df['EMA_20']
        slope_now = ema20.iloc[-1] - ema20.iloc[-3]
        slope_prev = ema20.iloc[-4] - ema20.iloc[-6]

        # 动能减弱
        rsi = df['RSI'].iloc[-1]

        # 放量滞涨
        vol_ratio = df['volume'].iloc[-1] / df['volume'].rolling(20).mean().iloc[-1]

        if abs(slope_now) < abs(slope_prev) * 0.4 and rsi < 55 and vol_ratio > 1.3:
            return True
    except Exception:
        pass
    return False


def trend_position_size(slope, volatility):
    """根据趋势强度和波动率给出仓位建议"""
    base = min(1.0, max(0.2, abs(slope) * 80))
    risk_adj = max(0.5, 1 - volatility)
    return round(base * risk_adj, 2)

    # ========= 预测主流程示意升级 =========
    #
    is_trend, slope = is_strong_trend(df)

    if is_trend:
        if is_trend_ending(df):
            final_pred = None
            final_conf = 0.0
            strategy_used = "TREND_EXIT_WAIT"
        else:
            direction = 1 if df['EMA_20'].iloc[-1] > df['EMA_50'].iloc[-1] else 0
            final_pred = direction
            final_conf = min(0.9, 0.75 + abs(slope) * 120)
            pos_size = trend_position_size(slope, market_conditions['volatility'])
            strategy_used = f"TREND_HOLD ({pos_size * 100:.0f}%)"
    else:
        final_pred, final_conf, summary, ratios, weights = weighted_voting(...)
        pos_size = 0.3
        strategy_used = "ENSEMBLE"


#
# ========= GUI 可显示仓位建议 =========
#
# self.queue.put(('strategy', strategy_used))
#
# 在 GUI 中新增：
#
# self.position_var = tk.StringVar(value="仓位: --")
# tk.Label(info_frame, textvariable=self.position_var).pack()
#
# 在 process_queue():
# elif typ == 'position':
#     self.position_var.set(f"仓位: {payload}")
#
# ============================================================


# ============================================================
# ===================== V6.1 扩展 ============================
# 10 分钟涨跌方向专用预测系统
# ============================================================

# ---------- 1. 10 分钟专用标签（降噪 + 有效性） ----------
def create_label_10m(df):
    """预测 10 分钟后价格相对当前是涨还是跌，只保留有效样本"""
    future_ret = (df['close'].shift(-10) - df['close']) / df['close']

    # 自适应阈值，过滤噪声
    threshold = df['close'].pct_change().rolling(100).std() * 1.2

    df['label_10m'] = (
        (future_ret > threshold).astype(int)
    )

    # 中性区域丢弃
    mask = abs(future_ret) > threshold
    return df[mask].copy()


# ---------- 2. 趋势作为 gating（不是直接预测） ----------
def trend_gate_for_10m(df):
    """判断是否适合进行 10m 方向预测，以及允许方向"""
    is_trend, slope = is_strong_trend(df)

    if not is_trend:
        return False, None, 0.0

    direction = 1 if df['EMA_20'].iloc[-1] > df['EMA_50'].iloc[-1] else 0
    strength = min(1.0, abs(slope) * 120)

    return True, direction, strength


# ---------- 3. 回调 / 加速状态识别（关键） ----------
def short_term_state(df):
    """判断当前是顺趋势回调还是顺趋势加速"""
    rsi = df['RSI'].iloc[-1]
    ema20 = df['EMA_20'].iloc[-1]
    close = df['close'].iloc[-1]

    # 回调：价格在 EMA20 下方，但 RSI 回升
    if close < ema20 and 40 < rsi < 50:
        return "PULLBACK"

    # 加速：价格在 EMA20 上方，RSI 强
    if close > ema20 and rsi > 60:
        return "ACCELERATION"

    return "NEUTRAL"

    # ---------- 4. 10 分钟预测主逻辑（示意接入） ----------
    #
    gate_ok, trend_dir, trend_strength = trend_gate_for_10m(df)

    if not gate_ok:
        final_pred = None  # 不预测
        final_conf = 0.0
        strategy_used = "10M_WAIT_NO_TREND"
    else:
        state = short_term_state(df)

        if state == "NEUTRAL":
            final_pred = None
            final_conf = 0.0
            strategy_used = "10M_WAIT_STATE"
        else:
            # ML 只在允许方向上投票
            ml_predictions = [
                (name, pred, conf)
                for (name, pred, conf) in ml_predictions
                if pred == trend_dir
            ]

            if not ml_predictions:
                final_pred = None
                final_conf = 0.0
                strategy_used = "10M_NO_SIGNAL"
            else:
                final_pred, final_conf, *_ = weighted_voting(
                    ml_predictions,
                    tech_predictions,
                    market_conditions
                )
            #
            #             # 置信度强化
            final_conf = min(
                0.95,
                final_conf * (0.6 + 0.4 * trend_strength)
            )

            strategy_used = f"10M_{state}"


# ---------- 5. GUI 显示 ----------
#
# strategy: 10M_PULLBACK / 10M_ACCELERATION / WAIT
# 表示当前 10 分钟预测所处结构状态
#
# ============================================================


# ============================================================
# ===================== V6.2 扩展 ============================
# 10 分钟事件合约专用系统（Event-Based Trading）
# ============================================================

import numpy as np


# ---------- 1. 事件触达型标签（Event Touch Label） ----------
def create_event_label_10m(df, thr_mult=1.2):
    """
    事件定义：
    10 分钟内是否触及“足够幅度”的单向价格区间
    """
    vol = df['close'].pct_change().rolling(100).std()

    up_touch = (
                       df['high'].shift(-10).rolling(10).max() - df['close']
               ) / df['close']

    down_touch = (
                         df['close'] - df['low'].shift(-10).rolling(10).min()
                 ) / df['close']

    thr = vol * thr_mult

    df['label_event'] = np.where(
        (up_touch > thr) & ~(down_touch > thr), 1,
        np.where((down_touch > thr) & ~(up_touch > thr), 0, np.nan)
    )

    return df.dropna(subset=['label_event']).copy()


# ---------- 2. 事件进场窗口判断 ----------
def is_event_entry_window(df, trend_dir):
    rsi = df['RSI'].iloc[-1]
    close = df['close'].iloc[-1]
    ema20 = df['EMA_20'].iloc[-1]

    # 顺趋势回调进场
    if trend_dir == 1 and close <= ema20 * 1.002 and 42 < rsi < 50:
        return True

    if trend_dir == 0 and close >= ema20 * 0.998 and 50 < rsi < 58:
        return True

    # 顺趋势加速突破
    if trend_dir == 1 and close > df['high'].rolling(10).max().iloc[-2]:
        return True

    if trend_dir == 0 and close < df['low'].rolling(10).min().iloc[-2]:
        return True

    return False

    # ---------- 3. 10 分钟事件预测主逻辑（示意） ----------

    gate_ok, trend_dir, trend_strength = trend_gate_for_10m(df)

    if not gate_ok:
        final_pred = None
        final_conf = 0.0
        strategy_used = "EVENT_WAIT_NO_TREND"
    else:
        if not is_event_entry_window(df, trend_dir):
            final_pred = None
            final_conf = 0.0
            strategy_used = "EVENT_WAIT_WINDOW"
        else:
            # 只保留顺趋势事件预测
            ml_predictions = [
                (name, pred, conf)
                for (name, pred, conf) in ml_predictions
                if pred == trend_dir
            ]

            if not ml_predictions:
                final_pred = None
                final_conf = 0.0
                strategy_used = "EVENT_NO_SIGNAL"
            else:
                final_pred = trend_dir
                final_conf = min(
                    0.95,
                    np.mean([conf for _, _, conf in ml_predictions])
                    * (0.6 + 0.4 * trend_strength)
                )

                strategy_used = "EVENT_UP" if final_pred == 1 else "EVENT_DOWN"


#
# ---------- 4. GUI 显示建议 ----------
#
# strategy 显示：
# EVENT_UP / EVENT_DOWN / WAIT
#
# final_conf 用于决定事件合约下注大小
#
# ============================================================


# ============================================================
# ===================== V6.3 扩展 ============================
# 动态事件阈值 + 多周期事件共振系统
# ============================================================

# ---------- 1. 动态阈值 X（随波动自适应） ----------
def dynamic_event_threshold(df, base_mult=1.2):
    """根据当前波动率动态调整事件阈值 X"""
    vol_short = df['close'].pct_change().rolling(20).std().iloc[-1]
    vol_long = df['close'].pct_change().rolling(100).std().iloc[-1]

    if vol_long == 0 or np.isnan(vol_long):
        return base_mult

    ratio = vol_short / vol_long

    # 波动放大 → 阈值提高；波动收敛 → 阈值降低
    adj = min(1.5, max(0.8, ratio))
    return round(base_mult * adj, 2)


# ---------- 2. 多周期事件检测（1m / 5m / 10m） ----------
def event_signal_on_df(df, thr_mult):
    vol = df['close'].pct_change().rolling(100).std()
    up_touch = (df['high'].shift(-10).rolling(10).max() - df['close']) / df['close']
    down_touch = (df['close'] - df['low'].shift(-10).rolling(10).min()) / df['close']
    thr = vol * thr_mult

    if up_touch.iloc[-1] > thr.iloc[-1]:
        return 1
    if down_touch.iloc[-1] > thr.iloc[-1]:
        return 0
    return None


def multi_tf_event_resonance(df_1m, df_5m, df_10m):
    """只有多周期事件方向一致才允许下注"""
    thr = dynamic_event_threshold(df_1m)

    sig_1m = event_signal_on_df(df_1m, thr)
    sig_5m = event_signal_on_df(df_5m, thr)
    sig_10m = event_signal_on_df(df_10m, thr)

    signals = [sig_1m, sig_5m, sig_10m]
    signals = [s for s in signals if s is not None]

    if len(signals) >= 2 and all(s == signals[0] for s in signals):
        return signals[0], len(signals)  # 方向，共振强度

    return None, 0

    # ---------- 3. 共振下注逻辑（示意） ----------
    #
    direction, strength = multi_tf_event_resonance(df_1m, df_5m, df_10m)

    if direction is None:
        final_pred = None
        final_conf = 0.0
        strategy_used = "EVENT_WAIT_NO_RESONANCE"
    else:
        final_pred = direction
        final_conf = 0.65 + 0.1 * strength  # 2周期≈0.85，3周期≈0.95
        strategy_used = f"EVENT_RESONANCE_{strength}TF"


#
# ---------- 4. GUI 显示建议 ----------
#
#    strategy: EVENT_RESONANCE_2TF / EVENT_RESONANCE_3TF
#    threshold X: 实时显示动态 X
#
# ============================================================


def tradeable_window_gate(direction, price, atr, momentum, momentum_prev):
    now = datetime.now()

    if not trade_window["active"]:
        trade_window.update({
            "active": True,
            "direction": direction,
            "t0": now,
            "start_price": price,
            "max_favor_move": 0.0
        })

    if (now - trade_window["t0"]).total_seconds() > 180:
        STATS["WAIT"]["count"] += 1
        return False, "TIME_EXPIRED"

    favor = price - trade_window["start_price"] if direction == "up" else trade_window["start_price"] - price
    trade_window["max_favor_move"] = max(trade_window["max_favor_move"], favor)

    if atr is not None and trade_window["max_favor_move"] > 0.8 * atr:
        STATS["WAIT"]["count"] += 1
        return False, "OVER_EXTENDED"

    if momentum is not None and momentum_prev is not None and momentum < momentum_prev:
        STATS["WAIT"]["count"] += 1
        return False, "MOMENTUM_DECAY"

    return True, "TRADE_OK"


def compute_effective_winrate(log_df):
    try:
        valid = log_df[
            (log_df.get("tradeable") == True) &
            (log_df.get("correct").notna())
            ]
        if len(valid) == 0:
            return 0.0, 0, 0
        wins = int(valid["correct"].sum())
        total = int(len(valid))
        return round(wins / total * 100, 2), wins, total
    except Exception:
        return 0.0, 0, 0
